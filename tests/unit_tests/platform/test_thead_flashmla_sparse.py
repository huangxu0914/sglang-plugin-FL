# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and PPU numerical tests for the thead flashmla_sparse kpool patch."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("sglang")

from sglang_fl.dispatch.backends.vendor.thead.patches import flashmla_sparse as patch
from sglang_fl.dispatch.backends.vendor.thead.patches.sgl_kernel_compat import (
    patch_sgl_kernel_compat,
)

_HAS_PPU_FLASH_MLA = False
try:
    import flash_mla

    _HAS_PPU_FLASH_MLA = torch.cuda.is_available() and hasattr(
        flash_mla, "flash_mla_sparse_fwd"
    )
except ImportError:
    pass


def test_kpool_tail_check_allows_flashmla_sparse() -> None:
    patch_sgl_kernel_compat()
    patch.patch_flashmla_sparse()

    from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
        DeepseekSparseAttnBackendKPoolMixin,
    )

    dummy = SimpleNamespace(dsa_index_kpool=4, dsa_kv_cache_store_fp8=False)
    # Should not raise for flashmla_sparse even when index_kpool > 1.
    DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend(
        dummy, torch.zeros((1, 2051), dtype=torch.int32), "flashmla_sparse", "prefill"
    )


def test_forward_flashmla_sparse_pads_page_table_to_128(monkeypatch) -> None:
    patch_sgl_kernel_compat()
    patch.patch_flashmla_sparse()

    from sglang.kernels.ops.attention import flash_mla_interface as fmi
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    seen = {}

    def fake_fwd(*, q, kv, indices, sm_scale, d_v, attn_sink=None, topk_length=None):
        seen["indices"] = indices
        return torch.zeros((q.shape[0], q.shape[1], d_v), dtype=q.dtype), None, None

    monkeypatch.setattr(fmi, "flash_mla_sparse_fwd", fake_fwd)
    backend = SimpleNamespace(device_sm_major=8, _sink_pad_cache={})
    q = torch.zeros((2, 8, 512), dtype=torch.bfloat16)
    kv = torch.zeros((16, 1, 512), dtype=torch.bfloat16)
    # 2051 = 2048 + 3 (not a multiple of 128) -> must pad to 2176 with -1.
    pt = torch.zeros((2, 2051), dtype=torch.int32)

    out = DeepseekSparseAttnBackend._forward_flashmla_sparse(
        backend, q, kv, 512, pt, 0.125
    )
    assert out.shape == (2, 8, 512)
    assert seen["indices"].shape == (2, 1, 2176)
    assert (seen["indices"][:, :, 2051:] == -1).all()


@pytest.mark.skipif(not _HAS_PPU_FLASH_MLA, reason="requires PPU flash_mla")
def test_flash_mla_sparse_fwd_matches_reference_on_ppu() -> None:
    patch_sgl_kernel_compat()
    patch.patch_flashmla_sparse()

    from sglang.kernels.ops.attention.flash_mla_interface import flash_mla_sparse_fwd

    torch.manual_seed(0)
    device = "cuda:0"
    num_q, num_heads, d_v, num_kv, topk = 4, 64, 512, 128, 2176
    q = torch.randn(num_q, num_heads, d_v, dtype=torch.bfloat16, device=device) * 0.2
    kv = torch.randn(num_kv, 1, d_v, dtype=torch.bfloat16, device=device) * 0.2
    indices = torch.full((num_q, 1, topk), -1, dtype=torch.int32, device=device)
    for i in range(num_q):
        valid = 10 + i * 5
        indices[i, 0, :valid] = torch.arange(valid, dtype=torch.int32, device=device)

    sm_scale = 1.0 / math.sqrt(256)
    out, _, _ = flash_mla_sparse_fwd(
        q=q, kv=kv, indices=indices, sm_scale=sm_scale, d_v=d_v
    )

    out_ref = torch.zeros(num_q, num_heads, d_v, dtype=torch.float32, device=device)
    for i in range(num_q):
        idx = indices[i, 0]
        valid_idx = idx[idx >= 0].long()
        k_i = kv[valid_idx, 0].float()
        probs = torch.softmax((q[i].float() @ k_i.T) * sm_scale, dim=-1)
        out_ref[i] = probs @ k_i

    max_diff = (out.float() - out_ref).abs().max().item()
    assert max_diff < 1e-2, f"flash_mla_sparse_fwd mismatch: max_diff={max_diff}"
