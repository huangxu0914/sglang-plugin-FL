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

"""Enable ``flashmla_sparse`` DSA prefill/decode on SM80 T-Head PPUs.

Upstream SGLang 0.5.23 has three small mismatches against the PPU vendor
``flash_mla`` wheel when running GLM-5.3 (``index_kpool=4``) with
``--dsa-prefill-backend flashmla_sparse --dsa-decode-backend flashmla_sparse``:

1. ``flash_mla_interface.flash_mla_sparse_fwd`` passes newer kwargs
   (``use_legacy``, ``return_log2_lse``) that the PPU ``flash_mla`` wheel does
   not accept.
2. ``DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend`` rejects
   ``flashmla_sparse`` when ``index_kpool > 1`` (upstream only allows
   ``fa3``, ``tilelang``, ``trtllm``).
3. PPU's ``flash_mla_sparse_fwd`` asserts ``topk % 128 == 0``; kpool appends
   ``index_kpool - 1`` tail columns (e.g. 2048 + 3 = 2051), so ``page_table_1``
   must be ``-1``-padded up to a multiple of 128 before the call.
"""

from __future__ import annotations

import inspect
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def _patch_flash_mla_interface() -> bool:
    """Drop kwargs not accepted by PPU's ``flash_mla.flash_mla_sparse_fwd``."""
    try:
        import flash_mla
        from sglang.kernels.ops.attention import flash_mla_interface as fmi
    except ImportError:
        return False

    if not hasattr(flash_mla, "flash_mla_sparse_fwd"):
        return False

    try:
        sig = inspect.signature(flash_mla.flash_mla_sparse_fwd)
        accepts_legacy = "use_legacy" in sig.parameters
    except (TypeError, ValueError):
        accepts_legacy = False

    if accepts_legacy:
        return True

    if getattr(fmi.flash_mla_sparse_fwd, "_thead_compat_wrapped", False):
        return True

    def _flash_mla_sparse_fwd_compat(
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        sm_scale: float,
        d_v: int = 512,
        attn_sink: Optional[torch.Tensor] = None,
        topk_length: Optional[torch.Tensor] = None,
        *,
        use_legacy: bool = True,
    ):
        return flash_mla.flash_mla_sparse_fwd(
            q,
            kv,
            indices,
            sm_scale,
            d_v,
            attn_sink,
            topk_length,
        )

    _flash_mla_sparse_fwd_compat._thead_compat_wrapped = True
    fmi.flash_mla_sparse_fwd = _flash_mla_sparse_fwd_compat
    return True


def _patch_dsa_kpool_flashmla_sparse() -> None:
    """Allow ``flashmla_sparse`` for kpool>1 and pad topk width to 128."""
    from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
        DeepseekSparseAttnBackendKPoolMixin,
    )
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    orig_check = DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend
    if not getattr(orig_check, "_thead_flashmla_patched", False):

        def _check_kpool_tail_backend(self, topk_indices, dsa_impl, phase):
            if dsa_impl == "flashmla_sparse":
                return
            return orig_check(self, topk_indices, dsa_impl, phase)

        _check_kpool_tail_backend._thead_flashmla_patched = True
        DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend = (
            _check_kpool_tail_backend
        )

    orig_fwd = DeepseekSparseAttnBackend._forward_flashmla_sparse
    if not getattr(orig_fwd, "_thead_flashmla_patched", False):

        def _forward_flashmla_sparse_padded(
            self,
            q_all: torch.Tensor,
            kv_cache: torch.Tensor,
            v_head_dim: int,
            page_table_1: torch.Tensor,
            sm_scale: float,
            topk_length: Optional[torch.Tensor] = None,
            attn_sink: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if page_table_1.shape[-1] % 128 != 0:
                pad_size = (-page_table_1.shape[-1]) % 128
                padding = torch.full(
                    (page_table_1.shape[0], pad_size),
                    -1,
                    dtype=page_table_1.dtype,
                    device=page_table_1.device,
                )
                page_table_1 = torch.cat([page_table_1, padding], dim=-1)
            return orig_fwd(
                self,
                q_all=q_all,
                kv_cache=kv_cache,
                v_head_dim=v_head_dim,
                page_table_1=page_table_1,
                sm_scale=sm_scale,
                topk_length=topk_length,
                attn_sink=attn_sink,
            )

        _forward_flashmla_sparse_padded._thead_flashmla_patched = True
        DeepseekSparseAttnBackend._forward_flashmla_sparse = (
            _forward_flashmla_sparse_padded
        )


def patch_flashmla_sparse() -> None:
    """Register PPU ``flashmla_sparse`` compatibility patches."""
    if not _patch_flash_mla_interface():
        return
    try:
        _patch_dsa_kpool_flashmla_sparse()
    except ImportError:
        return
    logger.info("thead: flashmla_sparse DSA kpool compatibility enabled")
