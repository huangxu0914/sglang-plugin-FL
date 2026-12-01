# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit & GPU numerical tests for the PPU INT8 DSA KPool indexer patch."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("sglang")

from sglang_fl.dispatch.backends.vendor.thead.patches import dsa_indexer_bypass as bypass
from sglang_fl.dispatch.backends.vendor.thead.patches import dsa_indexer_int8 as int8_idx

_HAS_DEEP_GEMM_INT8_MQA = False
try:
    import deep_gemm

    _HAS_DEEP_GEMM_INT8_MQA = (
        torch.cuda.is_available()
        and hasattr(deep_gemm, "int8_mqa_logits")
        and hasattr(deep_gemm, "int8_paged_mqa_logits")
    )
except ImportError:
    pass


def test_disabled_when_bypass_is_on(monkeypatch) -> None:
    monkeypatch.setenv(bypass.ENV, "1")
    monkeypatch.setenv(int8_idx.ENV, "1")
    assert int8_idx._enabled() is False


def test_enabled_by_default_when_bypass_is_off(monkeypatch) -> None:
    monkeypatch.delenv(bypass.ENV, raising=False)
    monkeypatch.delenv(int8_idx.ENV, raising=False)
    assert int8_idx._enabled() is True


def test_opt_out_env_var(monkeypatch) -> None:
    monkeypatch.delenv(bypass.ENV, raising=False)
    monkeypatch.setenv(int8_idx.ENV, "0")
    assert int8_idx._enabled() is False


def test_proxy_routes_fp8_mqa_calls_to_int8_and_reinterprets_dtype() -> None:
    dg = SimpleNamespace(
        int8_mqa_logits=Mock(return_value="ragged_out"),
        int8_paged_mqa_logits=Mock(return_value="paged_out"),
        get_num_sms=Mock(return_value=108),
    )
    proxy = int8_idx._Int8DeepGemmProxy(dg)

    q = torch.zeros((4, 32, 128), dtype=torch.int8)
    k_fp8_view = torch.zeros((8, 128), dtype=torch.uint8).view(torch.float8_e4m3fn)
    k_scale = torch.ones((8,), dtype=torch.float32)
    weights = torch.ones((4, 32), dtype=torch.float32)
    starts = torch.zeros((4,), dtype=torch.int32)
    ends = torch.full((4,), 8, dtype=torch.int32)

    out = proxy.fp8_mqa_logits(q, (k_fp8_view, k_scale), weights, starts, ends, clean_logits=True)
    assert out == "ragged_out"
    called_q, (called_k, called_s) = dg.int8_mqa_logits.call_args.args[:2]
    assert called_q.dtype == torch.int8
    assert called_k.dtype == torch.int8
    assert called_s is k_scale

    out_p = proxy.fp8_paged_mqa_logits(
        q.unsqueeze(1), "kv_buf", weights, "ctx", "bt", "sched", 64, clean_logits=False
    )
    assert out_p == "paged_out"
    dg.int8_paged_mqa_logits.assert_called_once()
    assert proxy.get_num_sms() == 108


@pytest.mark.skipif(not _HAS_DEEP_GEMM_INT8_MQA, reason="requires PPU deep_gemm int8 MQA")
def test_kpool_int8_write_and_mqa_logits_on_ppu() -> None:
    """End-to-end numerical check: INT8 kpool write + int8_mqa_logits + int8_paged_mqa_logits."""
    import deep_gemm
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    torch.manual_seed(42)
    device = "cuda:0"
    pool_size = 4
    head_dim = 128
    page_size = 64
    num_pools = 16
    num_pages = 2
    n_heads = 32
    num_q = 8

    # Pool buffer layout: [num_pages, page_size * (head_dim + 4)] uint8
    buf = torch.zeros((num_pages, page_size * (head_dim + 4)), dtype=torch.uint8, device=device)
    pool = SimpleNamespace(index_page_size=page_size, index_head_dim=head_dim, index_kpool=pool_size, page_size=page_size)

    slot_k = torch.randn((num_pools, pool_size, head_dim), dtype=torch.bfloat16, device=device) * 0.5
    slot_score = torch.randn((num_pools, pool_size, head_dim), dtype=torch.float32, device=device) * 0.2
    ape = torch.randn((pool_size, head_dim), dtype=torch.float32, device=device) * 0.1
    loc = torch.arange(num_pools, dtype=torch.int64, device=device)

    comp_k, comp_scale = int8_idx.kpool_softmax_rotate_write_cache_int8(
        pool=pool,
        buf=buf,
        slot_k=slot_k,
        slot_score=slot_score,
        ape=ape,
        loc=loc,
        round_scale=False,
        return_compressed=True,
        write_cache=True,
    )
    assert comp_k.dtype == torch.int8
    assert comp_scale.dtype == torch.float32
    assert not torch.isnan(comp_scale).any()
    assert (comp_scale > 0).all()

    # Quantize Q to int8 and compute ragged MQA logits
    q_bf16 = torch.randn((num_q, n_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.3
    q_i8, q_scale = per_token_quant_int8(q_bf16)
    weights = torch.randn((num_q, n_heads), dtype=torch.float32, device=device).abs() * q_scale.squeeze(-1)
    starts = torch.zeros((num_q,), dtype=torch.int32, device=device)
    ends = torch.full((num_q,), num_pools, dtype=torch.int32, device=device)

    logits_ragged = deep_gemm.int8_mqa_logits(
        q_i8, (comp_k.contiguous(), comp_scale.contiguous()), weights, starts, ends, clean_logits=True
    )
    assert logits_ragged.shape == (num_q, num_pools)
    assert not torch.isnan(logits_ragged).any() and not torch.isinf(logits_ragged).any()

    # Reference MQA logits: sum_h weights[q, h] * relu(q_i8[q, h] @ (comp_k[k] * comp_scale[k]))
    k_deq = comp_k.float() * comp_scale.unsqueeze(-1)  # [num_pools, 128]
    q_f = q_i8.float()  # [num_q, H, 128]
    dots = torch.einsum("qhd,kd->qhk", q_f, k_deq)
    ref = (torch.relu(dots) * weights.unsqueeze(-1)).sum(dim=1)  # [num_q, num_pools]

    max_diff = (logits_ragged - ref).abs().max().item()
    rel_err = max_diff / (ref.abs().max().item() + 1e-6)
    assert rel_err < 1e-2, f"ragged MQA mismatch: max_diff={max_diff}, rel_err={rel_err}"

    # Verify paged MQA logits matches ragged on the exact same written cache
    kv_cache_4d = buf.view(num_pages, page_size, 1, head_dim + 4)
    context_lens = torch.full((num_q, 1), num_pools, dtype=torch.int32, device=device)
    block_table = torch.zeros((num_q, 1), dtype=torch.int32, device=device)
    sched = deep_gemm.get_paged_mqa_logits_metadata(context_lens, page_size, deep_gemm.get_num_sms())
    logits_paged = deep_gemm.int8_paged_mqa_logits(
        q_i8.unsqueeze(1),
        kv_cache_4d,
        weights,
        context_lens,
        block_table,
        sched,
        page_size,
        clean_logits=False,
    )[:, :num_pools]
    paged_diff = (logits_paged - logits_ragged).abs().max().item()
    assert paged_diff < 1e-2, f"paged vs ragged mismatch: {paged_diff}"
