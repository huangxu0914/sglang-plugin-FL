# Copyright 2026 FlagOS Contributors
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

"""Enable PPU ``deep_gemm.tf32_hc_prenorm_gemm`` for mHC pre-norm GEMM.

Upstream ``sglang.kernels.ops.layernorm.mhc._use_deep_gemm_hc_prenorm()`` gates
on ``ENABLE_JIT_DEEPGEMM``, which is ``False`` on SM80 PPUs (upstream requires
SM >= 90). Without it, mHC falls back to ``mhc_pre_gemm_sqrsum_tilelang_kernel``
(~525 ms in a 1024-token prefill vs ~152 ms with ``tf32_hc_prenorm_gemm``,
a 3.5x slowdown).

On PPU SM80, ``deep_gemm.tf32_hc_prenorm_gemm``:
- only supports ``num_splits=1`` (no split-k), so we force
  ``_compute_num_split_for_mhc_pre`` to return ``1``;
- expects zero-initialized output buffers (``gemm_out_mul`` and
  ``gemm_out_sqrsum``) to avoid uninitialized-memory precision artifacts on SM80,
  so we zero-fill them inside the ``tf32_hc_prenorm_gemm`` wrapper.

Opt-out via ``SGLANG_FL_THEAD_DEEPGEMM_MHC=0``.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

ENV = "SGLANG_FL_THEAD_DEEPGEMM_MHC"


def _enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() in ("1", "true", "yes", "on")


def patch_mhc_deepgemm() -> None:
    """Route mHC pre-norm GEMM to PPU ``deep_gemm.tf32_hc_prenorm_gemm``."""
    if not _enabled():
        return
    try:
        import deep_gemm
    except ImportError:
        return
    if not callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
        return

    try:
        from sglang.kernels.ops.layernorm import mhc
        from sglang.srt.environ import envs
        from sglang.srt.layers.deep_gemm_wrapper import entrypoint as dg_ep
    except ImportError:
        return

    if getattr(mhc, "_thead_deepgemm_mhc_patched", False):
        return

    orig_dg_fn = deep_gemm.tf32_hc_prenorm_gemm

    def _ppu_tf32_hc_prenorm_gemm(a, b, d, sqr_sum, num_splits=1, *args, **kwargs):
        # PPU SM80 requires zero-initialized output buffers and num_splits=1.
        d.zero_()
        sqr_sum.zero_()
        return orig_dg_fn(a, b, d, sqr_sum, num_splits=1, *args, **kwargs)

    # Wrap deep_gemm.tf32_hc_prenorm_gemm and deep_gemm_wrapper.entrypoint.tf32_hc_prenorm_gemm.
    deep_gemm.tf32_hc_prenorm_gemm = _ppu_tf32_hc_prenorm_gemm

    def _ep_tf32_hc_prenorm_gemm(x, fn, out, sqrsum, num_splits=1):
        _ppu_tf32_hc_prenorm_gemm(x, fn, out, sqrsum, num_splits=1)

    dg_ep.tf32_hc_prenorm_gemm = _ep_tf32_hc_prenorm_gemm

    # Force n_splits=1 for PPU (no split-k support in PPU tf32_hc_prenorm_gemm).
    mhc._compute_num_split_for_mhc_pre = lambda num_tokens, hc_hidden_size: 1

    # Enable _use_deep_gemm_hc_prenorm() when SGLANG_OPT_DEEPGEMM_HC_PRENORM is on.
    mhc._use_deep_gemm_hc_prenorm = lambda: bool(envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get())
    mhc._thead_deepgemm_mhc_patched = True

    logger.info("thead: mHC pre-norm GEMM via deep_gemm.tf32_hc_prenorm_gemm")
