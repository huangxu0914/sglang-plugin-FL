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

"""Dense W8A8 INT8 GEMM on PPU through the vendor ``deep_gemm`` package.

Upstream ``W8A8Int8LinearMethod.apply`` calls ``sgl_kernel.int8_scaled_mm``, which
the PPU ``sgl_kernel`` does not register, so every INT8 linear layer (attention
projections, dense MLPs, shared experts, the vision tower) fails on the first
forward. ``deep_gemm.int8_gemm_nt`` computes the same product: per-token
activation scale, per-channel weight scale, bf16/fp16 output.

Layout: the checkpoint stores ``[N, K]``; ``process_weights_after_loading`` leaves
``layer.weight`` as its ``[K, N]`` transpose view, so ``layer.weight.t()`` is the
original contiguous ``[N, K]`` block that ``deep_gemm`` requires as ``rhs``.
Checked against a torch reference for M from 1 to 4096 (exact match).

Also patches ``W8A8Int8Config.apply_weight_name_mapper`` when upstream omits it:
multimodal checkpoints (e.g. GLM-5.3) list unquantized layers in
``quantization_config.ignore`` under their HF prefix (``model.language_model.*``),
which SGLang rewrites via ``hf_to_sglang_mapper`` (to ``model.*``). Without
mapping ``self.ignore``, ``should_ignore_layer`` misses all 675 unquantized KDA
and router layers and loads bf16 weights into ``int8`` tensors (truncating them to
garbage).
"""

import logging

import torch

logger = logging.getLogger(__name__)

_TARGET = (
    "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8LinearMethod.apply"
)


def _int8_linear_apply(original_fn, self, layer, x, bias=None):
    """AROUND hook: use deep_gemm for plain CUDA-class INT8 linears."""
    import deep_gemm
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    weight_t = layer.weight.t()
    # Anything unusual (CPU/AMX path, non-contiguous weight) keeps the stock path.
    if x.device.type != "cuda" or not weight_t.is_contiguous():
        return original_fn(self, layer, x, bias)

    x_q, x_scale = per_token_quant_int8(x)
    x_q_2d = x_q.view(-1, x_q.shape[-1])
    x_scale_2d = x_scale.view(-1, x_scale.shape[-1])
    n = weight_t.shape[0]
    # deep_gemm only writes bf16 (an fp16/fp32 buffer trips its dtype assertion).
    out = torch.empty((x_q_2d.shape[0], n), dtype=torch.bfloat16, device=x.device)
    deep_gemm.int8_gemm_nt(
        (x_q_2d, x_scale_2d), (weight_t, layer.weight_scale), out
    )
    if out.dtype != x.dtype:
        out = out.to(x.dtype)
    if bias is not None:
        out = out + bias
    return out.view(*x_q.shape[:-1], n)


def patch_w8a8_int8_ignore_mapper() -> None:
    """Ensure ``W8A8Int8Config.apply_weight_name_mapper`` rewrites ``self.ignore``."""
    from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config

    if "apply_weight_name_mapper" in W8A8Int8Config.__dict__:
        return

    def _apply_weight_name_mapper(self, hf_to_sglang_mapper):
        if self.ignore:
            self.ignore = list(
                dict.fromkeys(hf_to_sglang_mapper.apply_list(self.ignore))
            )
            self.quant_description["ignore"] = self.ignore

    W8A8Int8Config.apply_weight_name_mapper = _apply_weight_name_mapper
    logger.info("thead: patched W8A8Int8Config.apply_weight_name_mapper")


_patch_w8a8_int8_ignore_mapper = patch_w8a8_int8_ignore_mapper


def patch_w8a8_int8_gemm() -> None:
    """Register and apply the dense W8A8 INT8 GEMM hook."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    patch_w8a8_int8_ignore_mapper()
    if _TARGET not in HookRegistry._patched:
        HookRegistry.register(_TARGET, _int8_linear_apply, HookType.AROUND)
        HookRegistry.apply_hooks()
    logger.info("thead: dense W8A8 INT8 GEMM via deep_gemm.int8_gemm_nt")
