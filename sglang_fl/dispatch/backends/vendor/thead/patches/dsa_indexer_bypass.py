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

"""Bring-up only: skip the DSA kpool indexer and attend over every token.

GLM-5.3's kpool indexer is FP8 (FP8 K cache, ``deep_gemm.fp8_*_mqa_logits``), which
SM80 PPUs cannot run, and the PPU build of SGLang replaces it with an INT8 variant
that this plugin does not carry yet. To exercise the rest of the model (KDA, W8A8
MoE, MTP, communication) meanwhile, this hook makes the indexer return SGLang's own
trivial top-k for short sequences (``_full_topk_for_short_sequence``): every row
selects its first ``min(seq_len, index_topk)`` positions.

The hook wraps ``IndexerKPool.forward_native``, not ``forward_cuda``: thead's dispatch
key is ``"oot"``, IndexerKPool has no ``forward_oot`` and no FL bridge, so
``BaseFusedOp`` resolves it to ``forward_native`` (which ``MultiPlatformOp`` defines
as ``raise NotImplementedError``). ``forward_cuda`` is never called on thead.

That is exactly dense attention while every sequence has at most ``index_topk`` KV
tokens, and it is WRONG beyond that (it would keep the first ``index_topk`` tokens,
not the most relevant ones). The hook therefore refuses to run on a longer batch
instead of returning a quietly different attention pattern.

Nothing is written to the indexer K cache, so this must never be left on once the
real indexer is available. Off by default; enable with ``SGLANG_FL_THEAD_DSA_INDEXER_BYPASS=1``.
"""

import logging
import os

logger = logging.getLogger(__name__)

ENV = "SGLANG_FL_THEAD_DSA_INDEXER_BYPASS"
_TARGET = "sglang.srt.layers.attention.dsa.dsa_indexer_kpool.IndexerKPool.forward_native"


def _enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _max_kv_len(forward_batch) -> int | None:
    """Longest KV length in the batch, or None when it cannot be read cheaply."""
    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    if seq_lens_cpu is None or seq_lens_cpu.numel() == 0:
        return None
    return int(seq_lens_cpu.max().item())


def _indexer_bypass(
    original_fn,
    self,
    x,
    q_lora,
    positions,
    forward_batch,
    layer_id,
    return_indices=True,
    use_cuda_graph=True,
):
    import torch
    from sglang.srt.model_executor.forward_context import get_attn_backend

    if not return_indices:
        return None

    mode = forward_batch.forward_mode
    if mode.is_idle() or forward_batch.seq_lens.shape[0] == 0:
        return torch.full(
            (x.shape[0], self.topk_output_width),
            -1,
            dtype=torch.int,
            device=x.device,
        )

    max_kv_len = _max_kv_len(forward_batch)
    if max_kv_len is not None and max_kv_len > self.index_topk:
        raise RuntimeError(
            f"{ENV}=1 attends over every token and is only exact while each "
            f"sequence has at most index_topk={self.index_topk} KV tokens; this "
            f"batch has {max_kv_len}. Use inputs below the limit, or port the INT8 "
            "kpool indexer."
        )

    metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
    if metadata is None:
        return None
    return self._full_topk_for_short_sequence(metadata, x.device)


def patch_dsa_indexer_bypass() -> None:
    """Register and apply the bypass when ``SGLANG_FL_THEAD_DSA_INDEXER_BYPASS`` is set."""
    if not _enabled():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if _TARGET not in HookRegistry._patched:
        HookRegistry.register(_TARGET, _indexer_bypass, HookType.AROUND)
        HookRegistry.apply_hooks()
    logger.warning(
        "thead: %s=1. The DSA kpool indexer is BYPASSED (dense attention over "
        "sequences up to index_topk tokens); outputs for longer inputs are refused. "
        "For bring-up only.",
        ENV,
    )
