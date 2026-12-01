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
"""Math-exact TPU v7x Pallas megakernels for Wan2.2 T2V diffusion inference."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # cross_attn_subblock
    "WAN_MK_CROSS_ATTN_ENV": (
        "vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock",
        "WAN_MK_CROSS_ATTN_ENV",
    ),
    "WAN_MK_CROSS_ATTN_LN2_MODE_ENV": (
        "vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock",
        "WAN_MK_CROSS_ATTN_LN2_MODE_ENV",
    ),
    "WAN_MK_CROSS_ATTN_PACK_KN_ENV": (
        "vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock",
        "WAN_MK_CROSS_ATTN_PACK_KN_ENV",
    ),
    "cross_attn_subblock_bshd": (
        "vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock",
        "cross_attn_subblock_bshd",
    ),
    "maybe_run_wan_cross_attn_subblock": (
        "vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock",
        "maybe_run_wan_cross_attn_subblock",
    ),
    "patch_wan_cross_attn_subblock": (
        "vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock",
        "patch_wan_cross_attn_subblock",
    ),
    "wan_mk_cross_attn_enabled": (
        "vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock",
        "wan_mk_cross_attn_enabled",
    ),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value
