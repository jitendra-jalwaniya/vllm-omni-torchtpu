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
"""Zero-TPU unit tests for the Wan2.2 compile-mode and batched text-encode opt-ins."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from vllm_omni_torchtpu.patches.wan_batch_text_encode import (
    wan_batch_text_encode_enabled,
)
from vllm_omni_torchtpu.wan_compile import get_wan_compile_mode


def test_compile_and_text_encode_flags_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "VLLM_OMNI_TPU_WAN_COMPILE_MODE",
        "VLLM_OMNI_TPU_WAN_SHARED_BLOCK_COMPILE",
        "VLLM_OMNI_TPU_WAN_BATCH_TEXT_ENCODE",
    ):
        monkeypatch.delenv(var, raising=False)
    assert get_wan_compile_mode() == "off"
    assert not wan_batch_text_encode_enabled()


def test_wan_batch_text_encode_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    from vllm_omni_torchtpu.patches.wan_batch_text_encode import (
        patch_wan_batch_text_encode,
    )

    class _DummyTokenizer:
        def __call__(self, texts, max_length=16, **_kw):
            ids = []
            masks = []
            for idx, txt in enumerate(texts):
                toks = [10 + (ord(c) % 30) for c in txt[: max_length - 1]] or [1]
                n_tok = min(max_length, len(toks))
                row = toks[:n_tok] + [0] * (max_length - n_tok)
                m = [1] * n_tok + [0] * (max_length - n_tok)
                ids.append(row)
                masks.append(m)
            return SimpleNamespace(
                input_ids=torch.tensor(ids, dtype=torch.long),
                attention_mask=torch.tensor(masks, dtype=torch.long),
            )

    class _DummyEncoder(nn.Module):
        def __init__(self, vocab: int = 64, dim: int = 32) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, dim)
            self.dtype = torch.float32

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            h = self.emb(input_ids)
            q = self.proj(h)
            logits = torch.matmul(q, h.transpose(-1, -2)) / math.sqrt(h.shape[-1])
            mask = (attention_mask[:, None, :] == 0).to(logits.dtype) * -1e9
            attn = torch.softmax(logits + mask, dim=-1)
            return SimpleNamespace(last_hidden_state=torch.matmul(attn, h))

    class _DummyPipe:
        device = torch.device("cpu")
        tokenizer = _DummyTokenizer()
        text_encoder = _DummyEncoder()
        _prompt_clean = staticmethod(Wan22Pipeline._prompt_clean)

    pipe = _DummyPipe()
    orig_encode = Wan22Pipeline.encode_prompt
    pos_ref, neg_ref = orig_encode(
        pipe, "hello world", negative_prompt="bad noise", max_sequence_length=16
    )

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_BATCH_TEXT_ENCODE", "1")
    patch_wan_batch_text_encode()
    try:
        pos_cand, neg_cand = Wan22Pipeline.encode_prompt(
            pipe, "hello world", negative_prompt="bad noise", max_sequence_length=16
        )
        assert torch.allclose(pos_ref, pos_cand, atol=1e-5, rtol=1e-5)
        assert torch.allclose(neg_ref, neg_cand, atol=1e-5, rtol=1e-5)
    finally:
        orig_saved = getattr(Wan22Pipeline, "_tpu_orig_encode_prompt", None)
        if orig_saved is not None:
            Wan22Pipeline.encode_prompt = orig_saved  # type: ignore[method-assign]
