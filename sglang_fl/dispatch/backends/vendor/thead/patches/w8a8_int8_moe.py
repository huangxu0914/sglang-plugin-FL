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

"""W8A8 INT8 MoE on T-Head PPU via ``deep_gemm.m_grouped_int8_gemm_nt_nopad``.

Upstream SGLang 0.5.23's ``W8A8Int8MoEMethod`` runs Triton ``fused_moe`` using
untuned default block configs on PPU, which is ~2.3-2.7x slower than PPU's
vendor ``deep_gemm`` grouped INT8 GEMM (``m_grouped_int8_gemm_nt_nopad``).

This patch hooks ``W8A8Int8MoEMethod.apply`` when
``deep_gemm.m_grouped_int8_gemm_nt_nopad`` is available (opt-out via
``SGLANG_FL_THEAD_DEEPGEMM_MOE=0``) and runs:
  1. ``per_token_quant_int8(x)``
  2. Token count + scatter permute into contiguous per-expert layout (``block_align=1``)
  3. ``deep_gemm.m_grouped_int8_gemm_nt_nopad`` for gate/up (w13)
  4. ``silu_and_mul_clamp`` (when ``swiglu_limit`` is set, e.g. GLM-5.3) or ``silu_and_mul``
  5. ``per_token_quant_int8`` + ``deep_gemm.m_grouped_int8_gemm_nt_nopad`` for down (w2)
  6. Weighted gather + ``routed_scaling_factor`` into output tensor.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

ENV = "SGLANG_FL_THEAD_DEEPGEMM_MOE"
_TARGET = "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8MoEMethod.apply"


def _enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() in ("1", "true", "yes", "on")


@triton.jit
def _count_expert_num_tokens_kernel(
    topk_ids_ptr,
    expert_num_tokens_ptr,
    num_experts,
    topk_numel,
    BLOCK_SIZE: tl.constexpr,
):
    curr_expert = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    topk_ids_ptrs = topk_ids_ptr + offsets

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for x in range(tl.cdiv(topk_numel, BLOCK_SIZE)):
        mask = offsets < (topk_numel - x * BLOCK_SIZE)
        expert_ids = tl.load(topk_ids_ptrs, mask=mask, other=-1)
        acc += tl.where(expert_ids == curr_expert, 1, 0)
        topk_ids_ptrs += BLOCK_SIZE

    if curr_expert < num_experts:
        tl.store(expert_num_tokens_ptr + curr_expert, tl.sum(acc))


@triton.jit
def _compute_expert_start_and_ids_kernel(
    expert_num_tokens_ptr,
    expert_start_loc_ptr,
    expert_ids_ptr,
    num_experts: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_EXPERT_NUM: tl.constexpr,
):
    """Compute exclusive prefix-sum start offsets and fill per-token expert_ids.

    Unlike upstream ``_fwd_kernel_ep_scatter_1`` — which writes ``cumsum`` to
    global ``expert_start_loc`` and immediately reads ``expert_start_loc[cur_expert]``
    back without an intra-CTA barrier (a RAW race on PPU where a thread can read
    uninitialized garbage from ``torch.empty`` and scatter ``cur_expert`` out of
    bounds into adjacent GPU buffers) — this kernel derives ``cur_expert_start``
    directly in registers and only writes ``expert_start_loc[cur_expert]`` once
    per expert.
    """
    cur_expert = tl.program_id(0)

    offset_cumsum = tl.arange(0, BLOCK_EXPERT_NUM)
    tokens_per_expert = tl.load(
        expert_num_tokens_ptr + offset_cumsum,
        mask=offset_cumsum < num_experts,
        other=0,
    )
    cumsum = tl.cumsum(tokens_per_expert) - tokens_per_expert
    cur_expert_start = tl.sum(tl.where(offset_cumsum == cur_expert, cumsum, 0))
    cur_expert_token_num = tl.sum(
        tl.where(offset_cumsum == cur_expert, tokens_per_expert, 0)
    )
    if cur_expert < num_experts:
        tl.store(expert_start_loc_ptr + cur_expert, cur_expert_start)

    expert_ids_start_ptr = expert_ids_ptr + cur_expert_start
    off_expert = tl.arange(0, BLOCK_E)
    for start_m in tl.range(0, cur_expert_token_num, BLOCK_E):
        offsets = start_m + off_expert
        tl.store(
            expert_ids_start_ptr + offsets,
            cur_expert,
            mask=offsets < cur_expert_token_num,
        )


@triton.jit
def _scatter_tokens_int8_kernel(
    expert_start_loc,
    recv_x,
    recv_x_stride0,
    recv_x_scale,
    recv_x_scale_stride0,
    recv_topk,
    recv_topk_stride0,
    output_tensor,
    output_tensor_stride0,
    output_tensor_scale,
    output_tensor_scale_stride0,
    output_index,
    output_index_stride0,
    topk_num: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    COPY_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    expert_offsets = tl.arange(0, BLOCK_SIZE)
    expert_mask = expert_offsets < topk_num
    expert_loc = tl.load(
        recv_topk + token_id * recv_topk_stride0 + expert_offsets,
        mask=expert_mask,
        other=-1,
    )

    tt_mask = expert_mask & (expert_loc >= 0)
    if tl.sum(tt_mask.to(tl.int32)) == 0:
        return

    dest_token_index_i32 = tl.atomic_add(
        expert_start_loc + expert_loc, 1, mask=tt_mask
    )
    tl.store(
        output_index + token_id * output_index_stride0 + expert_offsets,
        dest_token_index_i32,
        mask=tt_mask,
        eviction_policy="evict_last",
    )
    tl.debug_barrier()
    dest_token_index = tl.load(
        output_index + token_id * output_index_stride0 + expert_offsets, mask=tt_mask
    ).to(tl.int64)

    value_offsets = tl.arange(0, COPY_SIZE)
    for _ in tl.range(0, triton.cdiv(HIDDEN_SIZE, COPY_SIZE), num_stages=num_stages):
        copy_mask = value_offsets < HIDDEN_SIZE
        to_copy = tl.load(
            recv_x + token_id * recv_x_stride0 + value_offsets, mask=copy_mask
        )
        output_offsets = (
            dest_token_index[:, None] * output_tensor_stride0 + value_offsets[None, :]
        )
        to_copy_bc = to_copy[None, :].broadcast_to(BLOCK_SIZE, COPY_SIZE)
        tl.store(
            output_tensor + output_offsets,
            to_copy_bc,
            mask=(copy_mask[None, :] & tt_mask[:, None]),
        )
        value_offsets += COPY_SIZE

    to_copy_scale = tl.load(recv_x_scale + token_id * recv_x_scale_stride0)
    tl.store(
        output_tensor_scale + dest_token_index * output_tensor_scale_stride0,
        to_copy_scale,
        mask=tt_mask,
    )


@triton.jit
def _gather_tokens_scaled_kernel(
    total_token_num,
    input_tensor,
    input_stride0,
    recv_topk_ids,
    topk_ids_stride0,
    recv_topk_weight,
    topk_weight_stride0,
    input_index,
    input_index_stride0,
    output_tensor,
    output_stride0,
    routed_scaling_factor,
    topk_num: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    cur_block = tl.program_id(0).to(tl.int64)
    start_tok = tl.program_id(1)
    grid_num = tl.num_programs(1)
    off_d = tl.arange(0, BLOCK_D)

    for cur_token_i32 in range(start_tok, total_token_num, grid_num):
        cur_token = cur_token_i32.to(tl.int64)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k in range(0, topk_num):
            expert_id = tl.load(recv_topk_ids + cur_token * topk_ids_stride0 + k)
            if expert_id >= 0:
                src_idx = tl.load(
                    input_index + cur_token * input_index_stride0 + k
                ).to(tl.int64)
                w = tl.load(recv_topk_weight + cur_token * topk_weight_stride0 + k)
                val = tl.load(
                    input_tensor + src_idx * input_stride0 + cur_block * BLOCK_D + off_d
                )
                acc += val.to(tl.float32) * w
        tl.store(
            output_tensor + cur_token * output_stride0 + cur_block * BLOCK_D + off_d,
            (acc * routed_scaling_factor).to(output_tensor.dtype.element_ty),
        )


def _permute_int8_tokens(
    aq: torch.Tensor,
    aq_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
):
    num_tokens, hidden_size = aq.shape
    top_k = topk_ids.shape[1]
    device = aq.device
    m_sum = num_tokens * top_k

    expert_num_tokens = torch.empty((num_experts,), device=device, dtype=torch.int32)
    block_size = triton.next_power_of_2(max(1, min(topk_ids.numel(), 1024)))
    _count_expert_num_tokens_kernel[(num_experts,)](
        topk_ids,
        expert_num_tokens,
        num_experts,
        topk_ids.numel(),
        BLOCK_SIZE=block_size,
    )

    expert_start_loc = torch.empty((num_experts,), device=device, dtype=torch.int32)
    expert_ids = torch.empty((m_sum,), device=device, dtype=torch.int32)
    _compute_expert_start_and_ids_kernel[(num_experts,)](
        expert_num_tokens,
        expert_start_loc,
        expert_ids,
        num_experts=num_experts,
        BLOCK_E=64,
        BLOCK_EXPERT_NUM=triton.next_power_of_2(num_experts),
        num_warps=4,
    )

    aq_out = torch.empty((m_sum, hidden_size), device=device, dtype=aq.dtype)
    aq_scale_out = torch.empty((m_sum, 1), device=device, dtype=torch.float32)
    inv_perm = torch.empty((num_tokens, top_k), device=device, dtype=torch.int32)

    if num_tokens > 0:
        _scatter_tokens_int8_kernel[(num_tokens,)](
            expert_start_loc,
            aq,
            aq.stride(0),
            aq_scale,
            aq_scale.stride(0),
            topk_ids,
            topk_ids.stride(0),
            aq_out,
            aq_out.stride(0),
            aq_scale_out,
            aq_scale_out.stride(0),
            inv_perm,
            inv_perm.stride(0),
            topk_num=top_k,
            HIDDEN_SIZE=hidden_size,
            COPY_SIZE=512,
            BLOCK_SIZE=triton.next_power_of_2(top_k),
            num_stages=3,
            num_warps=8,
        )

    return aq_out, aq_scale_out, expert_ids, inv_perm, expert_num_tokens


def _gather_tokens_scaled(
    input_tensor: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_perm: torch.Tensor,
    output_tensor: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> None:
    num_tokens, hidden_size = output_tensor.shape
    if num_tokens == 0:
        return
    block_d = 128 if hidden_size % 1024 != 0 else 1024
    while hidden_size % block_d != 0:
        block_d //= 2
    grid = (triton.cdiv(hidden_size, block_d), min(num_tokens, 1024))
    _gather_tokens_scaled_kernel[grid](
        num_tokens,
        input_tensor,
        input_tensor.stride(0),
        topk_ids,
        topk_ids.stride(0),
        topk_weights,
        topk_weights.stride(0),
        inv_perm,
        inv_perm.stride(0),
        output_tensor,
        output_tensor.stride(0),
        float(routed_scaling_factor),
        topk_num=topk_ids.shape[1],
        num_warps=2,
        BLOCK_D=block_d,
    )


def run_deepgemm_int8_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    routed_scaling_factor: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    inplace: bool = True,
) -> torch.Tensor:
    """Execute W8A8 per-channel INT8 MoE via ``deep_gemm.m_grouped_int8_gemm_nt_nopad``."""
    import deep_gemm
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    num_tokens, hidden_size = hidden_states.shape
    num_experts, n_w13, _ = w1.shape
    top_k = topk_ids.shape[1]
    out_hidden = hidden_states if inplace else torch.empty_like(hidden_states)
    if num_tokens == 0:
        return out_hidden

    if w1_scale.ndim != w1.ndim:
        w1_scale = w1_scale.unsqueeze(-1)
    if w2_scale.ndim != w2.ndim:
        w2_scale = w2_scale.unsqueeze(-1)

    topk_ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    aq, aq_scale = per_token_quant_int8(hidden_states)
    a, a_scale, expert_ids, inv_perm, expert_num_tokens = _permute_int8_tokens(
        aq, aq_scale, topk_ids_i32, num_experts
    )

    m_sum = num_tokens * top_k
    out1 = torch.empty((m_sum, n_w13), device=hidden_states.device, dtype=torch.bfloat16)
    deep_gemm.m_grouped_int8_gemm_nt_nopad(
        (a, a_scale), (w1, w1_scale), out1, expert_ids, expert_num_tokens
    )

    out2 = torch.empty(
        (m_sum, n_w13 // 2), device=hidden_states.device, dtype=torch.bfloat16
    )
    if swiglu_limit is not None:
        from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

        silu_and_mul_clamp(out1, out2, float(swiglu_limit))
    else:
        from sgl_kernel import silu_and_mul

        silu_and_mul(out1, out2)

    a2, a2_scale = per_token_quant_int8(out2)
    out3 = torch.empty(
        (m_sum, hidden_size), device=hidden_states.device, dtype=torch.bfloat16
    )
    deep_gemm.m_grouped_int8_gemm_nt_nopad(
        (a2, a2_scale), (w2, w2_scale), out3, expert_ids, expert_num_tokens
    )

    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    _gather_tokens_scaled(
        out3, topk_ids_i32, topk_weights, inv_perm, out_hidden, routed_scaling_factor=scale
    )
    return out_hidden


def _w8a8_int8_moe_apply(original_fn, self, layer, dispatch_output):
    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

    x = dispatch_output.hidden_states
    cfg = self.moe_runner_config

    # Keep stock path for CPU/AMX, unsupported activations, biases, or router-on-input.
    if (
        x.device.type != "cuda"
        or x.dtype != torch.bfloat16
        or cfg.activation != "silu"
        or cfg.apply_router_weight_on_input
        or getattr(cfg, "gemm1_alpha", None) is not None
        or getattr(cfg, "gemm1_limit", None) is not None
        or getattr(cfg, "gemm1_clamp_limit", None) is not None
        or getattr(layer, "w13_input_scale", None) is not None
        or getattr(layer, "w2_input_scale", None) is not None
        or getattr(layer, "w13_weight_bias", None) is not None
        or getattr(layer, "w2_weight_bias", None) is not None
    ):
        return original_fn(self, layer, dispatch_output)

    topk_weights, topk_ids, _ = dispatch_output.topk_output
    out = run_deepgemm_int8_moe(
        x,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale,
        layer.w2_weight_scale,
        topk_weights,
        topk_ids,
        routed_scaling_factor=cfg.routed_scaling_factor,
        swiglu_limit=getattr(cfg, "swiglu_limit", None),
        inplace=cfg.inplace,
    )
    return StandardCombineInput(hidden_states=out)


def patch_w8a8_int8_moe() -> None:
    """Register and apply PPU ``deep_gemm`` W8A8 INT8 MoE hook."""
    if not _enabled():
        return
    try:
        import deep_gemm
    except ImportError:
        return
    if not hasattr(deep_gemm, "m_grouped_int8_gemm_nt_nopad"):
        return

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if _TARGET not in HookRegistry._patched:
        HookRegistry.register(_TARGET, _w8a8_int8_moe_apply, HookType.AROUND)
        HookRegistry.apply_hooks()
    logger.info("thead: W8A8 INT8 MoE via deep_gemm.m_grouped_int8_gemm_nt_nopad")
