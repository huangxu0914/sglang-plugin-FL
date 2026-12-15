# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and PPU numerical tests for the thead deep_gemm W8A8 INT8 MoE patch."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("sglang")

from sglang_fl.dispatch.backends.vendor.thead.patches import w8a8_int8_moe as patch

_HAS_DEEP_GEMM_MOE = False
try:
    import deep_gemm

    _HAS_DEEP_GEMM_MOE = torch.cuda.is_available() and hasattr(
        deep_gemm, "m_grouped_int8_gemm_nt_nopad"
    )
except ImportError:
    pass


def test_opt_out_env_var(monkeypatch) -> None:
    monkeypatch.setenv(patch.ENV, "0")
    assert patch._enabled() is False
    monkeypatch.setenv(patch.ENV, "1")
    assert patch._enabled() is True
    monkeypatch.delenv(patch.ENV, raising=False)
    assert patch._enabled() is True


def test_falls_back_to_original_for_unsupported_configs() -> None:
    original = Mock(return_value="stock")
    method = SimpleNamespace(
        moe_runner_config=SimpleNamespace(
            activation="gelu",
            apply_router_weight_on_input=False,
            routed_scaling_factor=1.0,
            swiglu_limit=None,
            inplace=False,
        )
    )
    layer = SimpleNamespace()
    dispatch_out = SimpleNamespace(
        hidden_states=torch.zeros((2, 16), dtype=torch.bfloat16),
        topk_output=(None, None, None),
    )
    assert patch._w8a8_int8_moe_apply(original, method, layer, dispatch_out) == "stock"
    original.assert_called_once()


@pytest.mark.skipif(not _HAS_DEEP_GEMM_MOE, reason="requires PPU deep_gemm MoE")
@pytest.mark.parametrize("M", [1, 16, 128])
def test_run_deepgemm_int8_moe_matches_torch_reference(M: int) -> None:
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    torch.manual_seed(0)
    device = "cuda:0"
    E, H, I, top_k = 16, 512, 256, 4
    x = torch.randn(M, H, dtype=torch.bfloat16, device=device) * 0.3
    w1 = torch.randint(-60, 60, (E, 2 * I, H), dtype=torch.int8, device=device)
    w2 = torch.randint(-60, 60, (E, H, I), dtype=torch.int8, device=device)
    w1_scale = torch.rand(E, 2 * I, dtype=torch.float32, device=device) * 0.01 + 0.002
    w2_scale = torch.rand(E, H, dtype=torch.float32, device=device) * 0.01 + 0.002
    logits = torch.randn(M, E, device=device)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, dim=-1), k=top_k, dim=-1)
    topk_w = topk_w.to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)

    out = patch.run_deepgemm_int8_moe(
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_w,
        topk_ids,
        routed_scaling_factor=2.5,
        swiglu_limit=10.0,
        inplace=False,
    )

    xq, xs = per_token_quant_int8(x)
    x_deq = xq.float() * xs.float()
    ref = torch.zeros_like(x, dtype=torch.float32)
    for t in range(M):
        for k in range(top_k):
            e = topk_ids[t, k].item()
            w = topk_w[t, k].item()
            h1 = (
                (x_deq[t] @ (w1[e].float() * w1_scale[e].unsqueeze(-1)).T)
                .to(torch.bfloat16)
                .float()
            )
            g, u = h1[:I], h1[I:]
            g = F.silu(g.clamp(max=10.0))
            u = u.clamp(min=-10.0, max=10.0)
            h2 = (g * u).to(torch.bfloat16)
            h2q, h2s = per_token_quant_int8(h2.unsqueeze(0))
            h2_deq = (h2q.float() * h2s.float()).squeeze(0)
            h3 = (
                (h2_deq @ (w2[e].float() * w2_scale[e].unsqueeze(-1)).T)
                .to(torch.bfloat16)
                .float()
            )
            ref[t] += h3 * w
    ref = (ref * 2.5).to(torch.bfloat16)
    rel = (out.float() - ref.float()).abs().max().item() / (
        ref.float().abs().max().item() + 1e-6
    )
    assert rel < 0.05, f"M={M} mismatch: rel={rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/PPU device")
def test_compute_expert_start_and_ids_no_oob_with_dirty_start_loc() -> None:
    """Regression test: dirty expert_start_loc must never cause OOB writes."""
    device = "cuda:0"
    num_experts = 256
    m_sum = 8088 * 8
    sentinel = 0x55555555
    big = torch.full((m_sum + 20000,), sentinel, device=device, dtype=torch.int32)
    expert_ids = big[10000 : 10000 + m_sum]

    torch.manual_seed(0)
    for _ in range(100):
        topk_ids = torch.randint(0, num_experts, (m_sum,), device=device, dtype=torch.int32)
        counts = torch.bincount(topk_ids, minlength=num_experts).to(torch.int32)
        expert_start_loc = torch.full(
            (num_experts,), m_sum + 5000, device=device, dtype=torch.int32
        )
        patch._compute_expert_start_and_ids_kernel[(num_experts,)](
            counts,
            expert_start_loc,
            expert_ids,
            num_experts=num_experts,
            BLOCK_E=64,
            BLOCK_EXPERT_NUM=256,
            num_warps=4,
        )
        torch.cuda.synchronize()
        assert int((big[:10000] != sentinel).sum().item()) == 0
        assert int((big[10000 + m_sum :] != sentinel).sum().item()) == 0
        ref_start = torch.cumsum(counts, dim=0) - counts
        ref_ids = torch.repeat_interleave(
            torch.arange(num_experts, device=device, dtype=torch.int32), counts
        )
        assert torch.equal(expert_start_loc, ref_start)
        assert torch.equal(expert_ids, ref_ids)

