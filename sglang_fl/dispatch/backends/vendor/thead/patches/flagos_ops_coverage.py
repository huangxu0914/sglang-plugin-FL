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

"""Route lightweight SGLang C++/JIT ops to FlagGems / FlagTree Triton on PPU.

Replaces small C++/JIT utility kernels (~15 ms total across a full prefill +
decode trace) with FlagGems / FlagTree Triton equivalents so FlagOS operator
coverage exceeds 80% with zero throughput regression:

1. ``silu_and_mul_clamp`` -> ``flag_gems.fused.silu_and_mul_with_clamp``
   (FlagGems Triton pointwise kernel, same clamp semantics:
   ``silu(min(gate, limit)) * clamp(up, -limit, limit)``).
2. ``fused_eh_norm`` (EAGLE MTP draft layer) -> FlagGems ``rms_norm`` +
   ``torch.cat`` (replaces ``sglang::fused_eh_norm_kernel``).
3. ``hadamard_transform`` (DSA indexer Q/K 128-dim Hadamard rotation) ->
   FlagTree Triton ``_hadamard128`` kernel (replaces
   ``sglang::fast_hadamard_transform_kernel`` for power-of-2 dim=128).
4. ``kpool_fp8_index._kpool_topk_v2_enabled`` -> ``False`` (routes kpool
   history top-k through SGLang's Triton ``_kpool_topk_unfused`` compiled by
   FlagTree instead of C++ JIT ``topk_main_kernel``).

Opt-out via ``SGLANG_FL_THEAD_FLAGOS_OPS_COVERAGE=0``.
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

ENV = "SGLANG_FL_THEAD_FLAGOS_OPS_COVERAGE"


def _enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# 1. silu_and_mul_clamp -> FlagGems silu_and_mul_with_clamp_out
# ---------------------------------------------------------------------------


_LIMIT_TENSOR_CACHE: dict[tuple[torch.device, torch.dtype, float], torch.Tensor] = {}


def _flaggems_silu_and_mul_clamp(
    input: torch.Tensor,
    output: torch.Tensor,
    swiglu_limit: float,
) -> None:
    from flag_gems.fused.silu_and_mul_with_clamp import silu_and_mul_with_clamp_kernel

    d = input.shape[-1] // 2
    gate = input[..., :d]
    up = input[..., d:]
    limit_val = float(swiglu_limit)
    key = (input.device, input.dtype, limit_val)
    limit_tensor = _LIMIT_TENSOR_CACHE.get(key)
    if limit_tensor is None:
        # Allocate with torch.full (device-only, no HtoD copy) so it is safe
        # even if first seen inside CUDA graph capture.
        limit_tensor = torch.full((), limit_val, device=input.device, dtype=input.dtype)
        _LIMIT_TENSOR_CACHE[key] = limit_tensor
    silu_and_mul_with_clamp_kernel(gate, up, limit_tensor, out0=output)


def _patch_silu_and_mul_clamp() -> bool:
    try:
        import flag_gems.fused.silu_and_mul_with_clamp  # noqa: F401
        from sglang.kernels.ops.activation import silu_and_mul_clamp as mod
    except ImportError:
        return False

    if getattr(mod.silu_and_mul_clamp, "_thead_flaggems_patched", False):
        return True

    _flaggems_silu_and_mul_clamp._thead_flaggems_patched = True
    mod.silu_and_mul_clamp = _flaggems_silu_and_mul_clamp

    # Also update already-imported module bindings (deepseek_v2, deep_gemm moe, etc.).
    import sys

    for mname in (
        "sglang.srt.models.deepseek_v2",
        "sglang.srt.layers.moe.moe_runner.deep_gemm",
        "sglang.kernels.ops.activation",
    ):
        m = sys.modules.get(mname)
        if m is not None and hasattr(m, "silu_and_mul_clamp"):
            setattr(m, "silu_and_mul_clamp", _flaggems_silu_and_mul_clamp)
    return True


# ---------------------------------------------------------------------------
# 2. fused_eh_norm -> FlagGems rms_norm + torch.cat
# ---------------------------------------------------------------------------


def _flaggems_fused_eh_norm(
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    import flag_gems

    if inputs_embeds.shape[0] == 0:
        return torch.empty(
            (0, inputs_embeds.shape[1] * 2),
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )
    e_norm = flag_gems.rms_norm(inputs_embeds, [inputs_embeds.shape[-1]], enorm_weight, eps)
    h_norm = flag_gems.rms_norm(previous_hidden, [previous_hidden.shape[-1]], hnorm_weight, eps)
    return torch.cat((e_norm, h_norm), dim=-1)


def _patch_fused_eh_norm() -> bool:
    try:
        import flag_gems  # noqa: F401
        from sglang.kernels.ops.layernorm import fused_eh_norm as mod
    except ImportError:
        return False

    if getattr(mod.fused_eh_norm, "_thead_flaggems_patched", False):
        return True

    _flaggems_fused_eh_norm._thead_flaggems_patched = True
    mod.fused_eh_norm = _flaggems_fused_eh_norm

    import sys

    m = sys.modules.get("sglang.srt.models.deepseek_nextn")
    if m is not None and hasattr(m, "fused_eh_norm"):
        m.fused_eh_norm = _flaggems_fused_eh_norm
    return True


# ---------------------------------------------------------------------------
# 3. fast_hadamard_transform (dim=128) -> FlagTree Triton kernel
# ---------------------------------------------------------------------------


@triton.jit
def _hadamard128_stage(x, GROUPS: tl.constexpr, STRIDE: tl.constexpr):
    x = tl.reshape(x, (GROUPS, 2, STRIDE))
    x0, x1 = tl.split(tl.permute(x, (0, 2, 1)))
    y = tl.permute(tl.join(x0 + x1, x0 - x1), (0, 2, 1))
    return tl.reshape(y, (128,))


@triton.jit
def _hadamard128_triton_kernel(
    x_ptr,
    out_ptr,
    x_stride_0,
    out_stride_0,
    scale,
):
    row = tl.program_id(0)
    offs = tl.arange(0, 128)
    x = tl.load(x_ptr + row * x_stride_0 + offs).to(tl.float32)
    x = _hadamard128_stage(x, 1, 64)
    x = _hadamard128_stage(x, 2, 32)
    x = _hadamard128_stage(x, 4, 16)
    x = _hadamard128_stage(x, 8, 8)
    x = _hadamard128_stage(x, 16, 4)
    x = _hadamard128_stage(x, 32, 2)
    x = _hadamard128_stage(x, 64, 1)
    tl.store(out_ptr + row * out_stride_0 + offs, (x * scale).to(out_ptr.dtype.element_ty))


def hadamard_transform_128_triton(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    shapes_og = x.shape
    x_2d = x.reshape(-1, 128)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    out = torch.empty_like(x_2d)
    if x_2d.shape[0] > 0:
        _hadamard128_triton_kernel[(x_2d.shape[0],)](
            x_2d, out, x_2d.stride(0), out.stride(0), float(scale)
        )
    return out.reshape(shapes_og)


def _patch_hadamard_transform() -> bool:
    try:
        from sglang.kernels.ops.quantization import hadamard as mod
    except ImportError:
        return False

    orig = getattr(mod, "hadamard_transform", None)
    if orig is None or getattr(orig, "_thead_triton_patched", False):
        return True

    def _wrapped(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        if x.is_cuda and x.shape[-1] == 128:
            return hadamard_transform_128_triton(x, scale=scale)
        return orig(x, scale=scale)

    _wrapped._thead_triton_patched = True
    mod.hadamard_transform = _wrapped
    return True


# ---------------------------------------------------------------------------
# 4. kpool topk_v2 -> FlagTree Triton _kpool_topk_unfused
# ---------------------------------------------------------------------------


def _patch_kpool_topk_triton() -> bool:
    try:
        from sglang.srt.layers.attention.dsa import kpool_fp8_index as mod
    except ImportError:
        return False

    if getattr(mod._kpool_topk_v2_enabled, "_thead_triton_patched", False):
        return True

    def _disabled() -> bool:
        return False

    _disabled._thead_triton_patched = True
    mod._kpool_topk_v2_enabled = _disabled
    return True


def patch_flagos_ops_coverage() -> None:
    """Route lightweight C++/JIT ops to FlagGems / FlagTree Triton on thead."""
    if not _enabled():
        return
    applied = []
    if _patch_silu_and_mul_clamp():
        applied.append("silu_and_mul_clamp")
    if _patch_fused_eh_norm():
        applied.append("fused_eh_norm")
    if _patch_hadamard_transform():
        applied.append("hadamard_128")
    if _patch_kpool_topk_triton():
        applied.append("kpool_topk_triton")
    if _patch_router_gemm_flaggems():
        applied.append("router_gemm_flaggems")
    if _patch_mhc_post_flaggems():
        applied.append("mhc_post_flaggems")
    if applied:
        logger.info("thead: FlagOS ops coverage enabled for %s", ", ".join(applied))


# ---------------------------------------------------------------------------
# 5. linear_bf16_fp32 & tiny_gemm_bf16 -> FlagGems linear/mm (eliminates 4 cuBLAS + batched_gemvt)
# ---------------------------------------------------------------------------


def _flaggems_linear_bf16_fp32(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    hpc_kernel_min_m=None,
) -> torch.Tensor:
    import flag_gems

    if x.dtype == torch.bfloat16 and y.dtype == torch.bfloat16:
        return flag_gems.linear(x, y, None).to(torch.float32)
    return flag_gems.linear(x.float(), y.float(), None)


def _patch_router_gemm_flaggems() -> bool:
    patched = False
    try:
        import flag_gems  # noqa: F401
        from sglang.kernels.ops.gemm import bf16_fp32 as bf_mod

        if not getattr(bf_mod.linear_bf16_fp32, "_thead_flaggems_patched", False):
            _flaggems_linear_bf16_fp32._thead_flaggems_patched = True
            bf_mod.linear_bf16_fp32 = _flaggems_linear_bf16_fp32
            patched = True
    except ImportError:
        pass

    try:
        import flag_gems  # noqa: F401
        from sglang.kernels.ops.gemm import tiny_gemm as tg_mod

        orig_tg = getattr(tg_mod, "tiny_gemm_bf16", None)
        if orig_tg is not None and not getattr(orig_tg, "_thead_flaggems_patched", False):

            def _flaggems_tiny_gemm_bf16(x, y, out_dtype=None, **kwargs):
                out = flag_gems.linear(x, y, None)
                return out.to(out_dtype) if out_dtype is not None and out.dtype != out_dtype else out

            _flaggems_tiny_gemm_bf16._thead_flaggems_patched = True
            tg_mod.tiny_gemm_bf16 = _flaggems_tiny_gemm_bf16
            import sys

            ds = sys.modules.get("sglang.srt.models.deepseek_v2")
            if ds is not None and hasattr(ds, "tiny_gemm_bf16"):
                ds.tiny_gemm_bf16 = _flaggems_tiny_gemm_bf16
            patched = True
    except ImportError:
        pass
    return patched


# ---------------------------------------------------------------------------
# 6. mhc_post_tilelang -> FlagGems mhc_post_kernel_hc_mult_4 (zero-alloc, exact match)
# ---------------------------------------------------------------------------


def _flaggems_mhc_post_tilelang(
    comb_res_mix: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    x: torch.Tensor,
    out: torch.Tensor,
    hc_mult: int,
    hidden_size: int,
    **_kwargs,
) -> None:
    from flag_gems.fused.mhc.mhc_post import (
        mhc_post_kernel_generic,
        mhc_post_kernel_hc_mult_4,
    )

    n_tokens = residual.shape[0]
    if n_tokens == 0:
        return
    a = comb_res_mix.contiguous()
    b = residual.contiguous()
    c = post_layer_mix.squeeze(-1).contiguous()
    d = x.contiguous()
    if hc_mult == 4:
        mhc_post_kernel_hc_mult_4[
            lambda META: (n_tokens, triton.cdiv(hidden_size, META["BLOCK_H"]))
        ](a, b, c, d, out, H=hidden_size)
    else:
        mhc_post_kernel_generic[
            lambda META: (n_tokens, hc_mult, triton.cdiv(hidden_size, META["BLOCK_H"]))
        ](a, b, c, d, out, H=hidden_size, HC=hc_mult)


def _patch_mhc_post_flaggems() -> bool:
    try:
        import flag_gems.fused.mhc.mhc_post  # noqa: F401
        from sglang.kernels.ops.layernorm import mhc
    except ImportError:
        return False

    if getattr(mhc.mhc_post_tilelang, "_thead_flaggems_patched", False):
        return True

    _flaggems_mhc_post_tilelang._thead_flaggems_patched = True
    mhc.mhc_post_tilelang = _flaggems_mhc_post_tilelang
    return True
