# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Opt-in wiring for the Wan2.2 FFN megakernel (``VLLM_OMNI_TPU_WAN_MK_FFN=1``).

Off by default and math-exact (BF16 inputs/weights, FP32 accumulation, exact
FP32 tanh-GELU). Routes ``WanTransformerBlock``'s
``norm3 -> ffn -> * gate + hidden`` through one ``pallas.jax_op`` via deferring
``norm3``/``ffn`` stand-ins (composes with ``wan_block_boundary`` and existing
norm patches). Modes via ``VLLM_OMNI_TPU_WAN_MK_FFN_MODE``:

- ``nouter_hybrid`` (default): single-pass Pallas ``wan_layer_norm_adaln`` +
  XLA ``(K, N)`` ``W_up`` + exact FP32 ``lax.tanh`` GELU + flat 2D-grid
  N-outer Pallas ``wan_ffn_dn_v2``.
- ``mouter_up``: M-outer Pallas fused ``LN3 + AdaLN3 -> W_up -> exact GELU``
  (single ``x`` HBM read, no normalized activation round-trip) + N-outer Pallas
  ``wan_ffn_dn_v2``.

Set ``VLLM_OMNI_TPU_WAN_MK_FFN_REPLACE_WEIGHTS=1`` (default) to release the
original ``(N, K)`` HBM weight after one-time packing (zero static HBM bloat).
"""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_MK_FFN_ENV = "VLLM_OMNI_TPU_WAN_MK_FFN"
_PATCHED = "_tpu_wan_mk_ffn_patched"
_INSTALLED = "_tpu_wan_mk_ffn_installed"
# Flags the norm3 wrappers in patches/__init__.py check before wrapping
# norm3.forward; setting them keeps this stand-in outermost.
_FOREIGN_NORM3_FLAGS = (
    "_tpu_wan_fused_norm_adaln_wrapped",
    "_tpu_wan_norm3_dminor_fenced",
)


def _env_int(prefix: str, suffix: str, default: int) -> int:
    return int(os.environ.get(f"{prefix}_{suffix}", default))


def _nouter_cfg(hybrid_xla_up: bool, *, fuse_norm: bool = False) -> Any:
    from vllm_omni_torchtpu.kernels.megakernels.ffn_nouter_v2 import FfnNOuterV2Config

    bn_up = _env_int(WAN_MK_FFN_ENV, "BN_UP", 1536)
    bm_dn = _env_int(WAN_MK_FFN_ENV, "BM_DN", 512)
    bn_dn = _env_int(WAN_MK_FFN_ENV, "BN_DN", 1024)
    default_sub_n_up = 512 if (fuse_norm and bn_up % 512 == 0) else 256
    default_sub_m = 512 if bm_dn % 512 == 0 else 256
    default_sub_n = 512 if bn_dn % 512 == 0 else 256
    sub_m_dn = _env_int(WAN_MK_FFN_ENV, "SUB_M_DN", default_sub_m)
    sub_n_dn = _env_int(WAN_MK_FFN_ENV, "SUB_N_DN", default_sub_n)
    default_pf = (
        1
        if (bm_dn == 512 and bn_dn == 1024 and sub_m_dn == 512 and sub_n_dn == 512)
        else 0
    )
    default_gelu = "logistic" if fuse_norm else "tanh"
    return FfnNOuterV2Config(
        bm_up=_env_int(WAN_MK_FFN_ENV, "BM_UP", 512),
        bn_up=bn_up,
        bk_up=_env_int(WAN_MK_FFN_ENV, "BK_UP", 1024),
        w_buf_up=_env_int(WAN_MK_FFN_ENV, "WBUF_UP", 2),
        bm_dn=bm_dn,
        bn_dn=bn_dn,
        bk_dn=_env_int(WAN_MK_FFN_ENV, "BK_DN", 1536),
        w_buf_dn=_env_int(WAN_MK_FFN_ENV, "WBUF_DN", 1),
        ep_rows_up=_env_int(WAN_MK_FFN_ENV, "EP_UP", 64 if fuse_norm else 32),
        ep_rows_dn=_env_int(WAN_MK_FFN_ENV, "EP_DN", 64),
        sub_m_dn=sub_m_dn,
        sub_n_dn=sub_n_dn,
        prefetch_w_dn=_env_int(WAN_MK_FFN_ENV, "PREFETCH_W_DN", default_pf) == 1,
        vmem_limit_bytes=_env_int(WAN_MK_FFN_ENV, "VMEM_MIB", 59) * 1024 * 1024,
        lp_scheduler=_env_int(WAN_MK_FFN_ENV, "LP", 0) == 1,
        gelu_impl=os.environ.get(f"{WAN_MK_FFN_ENV}_GELU", default_gelu).strip(),
        fuse_norm=fuse_norm,
        sub_n_up=_env_int(WAN_MK_FFN_ENV, "SUB_N_UP", default_sub_n_up),
        norm_rows=_env_int(WAN_MK_FFN_ENV, "NORM_ROWS", 16),
        snake_up=_env_int(WAN_MK_FFN_ENV, "SNAKE_UP", 1) == 1,
        f32_bias_up=_env_int(WAN_MK_FFN_ENV, "F32_BIAS_UP", 1 if fuse_norm else 0) == 1,
        one_pass_norm=_env_int(WAN_MK_FFN_ENV, "NORM_1PASS", 0) == 1,
        hybrid_xla_up=hybrid_xla_up,
    )


class _PendingFfn:
    """``ffn(norm3(x))`` not yet computed; resolved by ``x + pending * gate``."""

    def __init__(self, run: Any, x: torch.Tensor) -> None:
        self._run = run
        self._x = x
        self._gate: torch.Tensor | None = None

    def __mul__(self, gate: torch.Tensor) -> _PendingFfn:
        if self._gate is not None:
            raise RuntimeError(f"{WAN_MK_FFN_ENV}: FFN output was gated twice.")
        self._gate = gate
        return self

    def __radd__(self, x: torch.Tensor) -> torch.Tensor:
        if x is not self._x or self._gate is None:
            raise RuntimeError(
                f"{WAN_MK_FFN_ENV}: the block forward is not "
                "`hidden + ffn(norm3(hidden, scale, shift)) * gate`; unset "
                f"{WAN_MK_FFN_ENV} for this model."
            )
        return self._run(x, self._gate)


def _install_ffn(
    block: Any,
    *,
    mode: str,
    cfg: Any,
    replace_weights: bool,
) -> None:
    """Replaces ``block.norm3`` / ``block.ffn`` forwards with deferring ones."""
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

    norm3, ffn = block.norm3, block.ffn
    up, dn = ffn.net_0.proj, ffn.net_2
    orig_norm3, orig_ffn = norm3.forward, ffn.forward
    eps = float(norm3.eps)
    pending: dict[str, Any] = {}
    req_bm = cfg.bm_dn if mode == "nouter_hybrid" else max(cfg.bm_up, cfg.bm_dn)

    def _supported(x: Any) -> bool:
        return (
            isinstance(x, torch.Tensor)
            and x.device.type == "tpu"
            and x.ndim == 3
            and x.dtype == torch.bfloat16
            and x.shape[1] % req_bm == 0
            and up.bias is not None
            and dn.bias is not None
            and getattr(up, "tp_size", 1) == 1
            and getattr(dn, "tp_size", 1) == 1
            and not torch.compiler.is_compiling()
        )

    def _run(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        scale, shift = pending.pop("mod")
        from vllm_omni_torchtpu.kernels.megakernels.ffn_nouter_v2 import (
            wan_ffn_nouter_v2_op,
        )

        if mode == "nouter_hybrid":
            w_up = wan_kn_tile_pack.packed_kn_2d(up, replace=replace_weights)
        else:
            w_up = wan_kn_tile_pack.packed_weight(
                up, cfg.bn_up, chunk_axis="n", replace=replace_weights
            )
        if cfg.prefetch_w_dn:
            w_dn = wan_kn_tile_pack.packed_weight_subchunks(
                dn, cfg.bn_dn, cfg.sub_n_dn, replace=replace_weights
            )
        else:
            w_dn = wan_kn_tile_pack.packed_weight(
                dn, cfg.bn_dn, chunk_axis="n", replace=replace_weights
            )
        op = wan_ffn_nouter_v2_op(cfg, chunk_packed=True)
        return op(x, scale, shift, gate, w_up, up.bias, w_dn, dn.bias, eps)

    def _norm3_forward(
        x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> Any:
        if not _supported(x):
            pending.pop("mod", None)
            return orig_norm3(x, scale, shift)
        pending["mod"] = (scale, shift)
        pending["x"] = x
        return x

    def _ffn_forward(x: torch.Tensor) -> Any:
        if "mod" not in pending or x is not pending.pop("x", None):
            return orig_ffn(x)
        return _PendingFfn(_run, x)

    for flag in _FOREIGN_NORM3_FLAGS:
        setattr(_norm3_forward, flag, True)
    norm3.forward = _norm3_forward
    ffn.forward = _ffn_forward
    setattr(block, _INSTALLED, True)


def patch_wan_ffn_megakernel() -> None:
    """Applies the opt-in Wan2.2 FFN megakernel patch."""
    if not env_bool(WAN_MK_FFN_ENV, False)():
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _PATCHED, False):
        return

    mode = os.environ.get(f"{WAN_MK_FFN_ENV}_MODE", "nouter_hybrid").strip().lower()
    if mode not in ("nouter_hybrid", "mouter_up"):
        raise ValueError(
            f"Unknown {WAN_MK_FFN_ENV}_MODE={mode!r}; expected "
            "'nouter_hybrid' or 'mouter_up'."
        )
    cfg = _nouter_cfg(
        hybrid_xla_up=(mode == "nouter_hybrid"),
        fuse_norm=(mode == "mouter_up"),
    )
    replace_weights = _env_int(WAN_MK_FFN_ENV, "REPLACE_WEIGHTS", 1) == 1
    orig_forward = WanTransformerBlock.forward

    def _mk_ffn_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, _INSTALLED, False):
            _install_ffn(
                self,
                mode=mode,
                cfg=cfg,
                replace_weights=replace_weights,
            )
        return orig_forward(self, *args, **kwargs)

    setattr(_mk_ffn_block_forward, _PATCHED, True)
    WanTransformerBlock.forward = _mk_ffn_block_forward
    logger.info(
        "Applied TPU patch: %s (mode=%s, replace=%s, %s).",
        WAN_MK_FFN_ENV,
        mode,
        replace_weights,
        cfg,
    )
