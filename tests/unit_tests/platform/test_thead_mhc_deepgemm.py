# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and PPU numerical tests for the thead mHC deep_gemm patch."""

import pytest
import torch

pytest.importorskip("sglang")

from sglang_fl.dispatch.backends.vendor.thead.patches import mhc_deepgemm as patch

_HAS_DEEP_GEMM_MHC = False
try:
    import deep_gemm

    _HAS_DEEP_GEMM_MHC = torch.cuda.is_available() and callable(
        getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)
    )
except ImportError:
    pass


def test_opt_out_env_var(monkeypatch) -> None:
    monkeypatch.setenv(patch.ENV, "0")
    assert patch._enabled() is False
    monkeypatch.delenv(patch.ENV, raising=False)
    assert patch._enabled() is True


@pytest.mark.skipif(not _HAS_DEEP_GEMM_MHC, reason="requires PPU deep_gemm mHC")
def test_mhc_deepgemm_enables_prenorm_and_matches_reference() -> None:
    import deep_gemm
    from sglang.kernels.ops.layernorm import mhc

    patch.patch_mhc_deepgemm()
    assert mhc._use_deep_gemm_hc_prenorm() is True
    assert mhc._compute_num_split_for_mhc_pre(1024, 16384) == 1

    torch.manual_seed(0)
    device = "cuda:0"
    num_tokens, hc_mult, hidden = 128, 4, 4096
    hc_hidden = hc_mult * hidden
    hc_mult3 = hc_mult * (hc_mult + 2)

    x = torch.randn(num_tokens, hc_hidden, dtype=torch.bfloat16, device=device) * 0.2
    fn = torch.randn(hc_mult3, hc_hidden, dtype=torch.float32, device=device) * 0.05
    # Fill outputs with NaNs/junk to confirm the wrapper zero-initializes them.
    d = torch.full((1, num_tokens, hc_mult3), float("nan"), dtype=torch.float32, device=device)
    sq = torch.full((1, num_tokens), float("nan"), dtype=torch.float32, device=device)

    deep_gemm.tf32_hc_prenorm_gemm(x, fn, d, sq, num_splits=1)

    ref_d = x.float() @ fn.T
    ref_sq = (x.float() ** 2).sum(dim=-1)
    d_rel = (d[0] - ref_d).abs().max().item() / (ref_d.abs().max().item() + 1e-6)
    sq_rel = (sq[0] - ref_sq).abs().max().item() / (ref_sq.abs().max().item() + 1e-6)
    assert d_rel < 5e-3 and sq_rel < 5e-3
