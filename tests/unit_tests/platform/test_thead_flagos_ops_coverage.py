# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and PPU numerical tests for the thead FlagOS ops coverage patch."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("sglang")

from sglang_fl.dispatch.backends.vendor.thead.patches import (
    flagos_ops_coverage as cov,
)

_HAS_CUDA = torch.cuda.is_available()


def test_opt_out_env_var(monkeypatch) -> None:
    monkeypatch.setenv(cov.ENV, "0")
    assert cov._enabled() is False
    monkeypatch.delenv(cov.ENV, raising=False)
    assert cov._enabled() is True


@pytest.mark.skipif(not _HAS_CUDA, reason="requires PPU/CUDA")
def test_silu_and_mul_clamp_matches_reference() -> None:
    torch.manual_seed(0)
    device = "cuda:0"
    x = torch.randn(32, 512, dtype=torch.bfloat16, device=device) * 4.0
    out = torch.empty(32, 256, dtype=torch.bfloat16, device=device)
    cov._flaggems_silu_and_mul_clamp(x, out, 10.0)
    g, u = x[:, :256].float(), x[:, 256:].float()
    ref = (F.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0)).to(torch.bfloat16)
    assert (out.float() - ref.float()).abs().max().item() < 0.05


@pytest.mark.skipif(not _HAS_CUDA, reason="requires PPU/CUDA")
def test_fused_eh_norm_matches_reference() -> None:
    torch.manual_seed(0)
    device = "cuda:0"
    e = torch.randn(8, 4096, dtype=torch.bfloat16, device=device)
    h = torch.randn(8, 4096, dtype=torch.bfloat16, device=device)
    ew = torch.randn(4096, dtype=torch.bfloat16, device=device)
    hw = torch.randn(4096, dtype=torch.bfloat16, device=device)
    out = cov._flaggems_fused_eh_norm(e, h, ew, hw, 1e-5)

    def _rms(t, w):
        tf = t.float()
        return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()).to(t.dtype)

    ref = torch.cat([_rms(e, ew), _rms(h, hw)], dim=-1)
    assert out.shape == ref.shape
    assert (out.float() - ref.float()).abs().mean().item() < 1e-2


@pytest.mark.skipif(not _HAS_CUDA, reason="requires PPU/CUDA")
def test_hadamard_128_triton_is_orthogonal() -> None:
    torch.manual_seed(0)
    device = "cuda:0"
    x = torch.randn(16, 32, 128, dtype=torch.bfloat16, device=device) * 0.5
    scale = 128 ** -0.5
    y = cov.hadamard_transform_128_triton(x, scale=scale)
    # Normalized Hadamard is its own inverse: H(H(x)) == x
    x_rec = cov.hadamard_transform_128_triton(y, scale=scale)
    assert (x_rec.float() - x.float()).abs().max().item() < 0.05


@pytest.mark.skipif(not _HAS_CUDA, reason="requires PPU/CUDA")
def test_linear_bf16_fp32_matches_mm() -> None:
    torch.manual_seed(0)
    device = "cuda:0"
    x = torch.randn(32, 4096, dtype=torch.bfloat16, device=device) * 0.2
    w = torch.randn(288, 4096, dtype=torch.bfloat16, device=device) * 0.05
    out = cov._flaggems_linear_bf16_fp32(x, w)
    ref = torch.mm(x, w.t(), out_dtype=torch.float32)
    assert out.dtype == torch.float32
    assert (out - ref).abs().max().item() < 0.05
