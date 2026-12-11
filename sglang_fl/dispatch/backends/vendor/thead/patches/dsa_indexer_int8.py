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

"""INT8 DSA KPool Indexer for SM80 T-Head PPUs.

Upstream SGLang's ``IndexerKPool`` quantizes Q/K to FP8 (``float8_e4m3fn``,
range ±448) and computes MQA logits via ``deep_gemm.fp8_*_mqa_logits``. SM80
PPUs lack FP8 tensor cores; instead, PPU's vendor ``deep_gemm`` ships
``int8_mqa_logits`` and ``int8_paged_mqa_logits`` with identical call
signatures and the same 1-byte-per-element + FP32-scale KV cache layout.

This patch enables the INT8 path cleanly from the plugin (no upstream edits):
1. Routes ``IndexerKPool.forward_native`` -> ``forward_cuda`` on ``thead``
   (when ``SGLANG_FL_THEAD_DSA_INDEXER_BYPASS`` is off), since ``thead`` uses
   the ``"oot"`` dispatch key.
2. Replaces ``act_quant_triton.act_quant`` (used exclusively by DSA indexers)
   with ``per_token_quant_int8`` for INT8 Q quantization.
3. Replaces the 4 Triton K-pool compression/write functions in
   ``kpool_fp8_index`` with INT8 variants (range ±127 + round-to-nearest,
   stored as ``int8`` in the same ``uint8`` cache buffer).
4. Routes ``deep_gemm.fp8_mqa_logits`` / ``deep_gemm.fp8_paged_mqa_logits``
   (as seen by ``dsa_indexer_kpool``) to ``int8_mqa_logits`` /
   ``int8_paged_mqa_logits``, and views gathered ``uint8`` K buffers as
   ``torch.int8`` instead of ``torch.float8_e4m3fn``.

Disabled when ``SGLANG_FL_THEAD_DSA_INDEXER_BYPASS=1`` or
``SGLANG_FL_THEAD_DSA_INDEXER_INT8=0``.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import dsa_indexer_bypass

logger = logging.getLogger(__name__)

ENV = "SGLANG_FL_THEAD_DSA_INDEXER_INT8"
_BLOCK_SIZE_K = 64
_INDEX_HEAD_DIM = 128
_KPOOL_SCORE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _enabled() -> bool:
    if dsa_indexer_bypass._enabled():
        return False
    return os.environ.get(ENV, "1").strip().lower() in ("1", "true", "yes", "on")


def _is_sm80_ppu() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor < 89


# ---------------------------------------------------------------------------
# INT8 KPool Triton kernels (mirrors upstream kpool_fp8_index with q_max=127)
# ---------------------------------------------------------------------------


@triton.jit
def _hadamard128_stage(x, GROUPS: tl.constexpr, STRIDE: tl.constexpr):
    x = tl.reshape(x, (GROUPS, 2, STRIDE))
    x0, x1 = tl.split(tl.permute(x, (0, 2, 1)))
    y = tl.permute(tl.join(x0 + x1, x0 - x1), (0, 2, 1))
    return tl.reshape(y, (128,))


@triton.jit
def _hadamard128(x):
    x = _hadamard128_stage(x, 1, 64)
    x = _hadamard128_stage(x, 2, 32)
    x = _hadamard128_stage(x, 4, 16)
    x = _hadamard128_stage(x, 8, 8)
    x = _hadamard128_stage(x, 16, 4)
    x = _hadamard128_stage(x, 32, 2)
    x = _hadamard128_stage(x, 64, 1)
    return x * 0.08838834764831845


@triton.jit
def _kpool_cache_k_offsets(
    page_index,
    token_offset,
    d_offs,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PRESHUFFLE_TILE: tl.constexpr,
):
    if PRESHUFFLE_TILE > 0:
        tile_elems: tl.constexpr = PRESHUFFLE_TILE * HEAD_DIM
        tile_id = token_offset // PRESHUFFLE_TILE
        row_in_tile = token_offset % PRESHUFFLE_TILE
        d_hi = d_offs // PRESHUFFLE_TILE
        d_lo = d_offs % PRESHUFFLE_TILE
        return (
            page_index * BUF_NUMEL_PER_PAGE
            + tile_id * tile_elems
            + d_hi * (PRESHUFFLE_TILE * PRESHUFFLE_TILE)
            + row_in_tile * PRESHUFFLE_TILE
            + d_lo
        )
    return page_index * BUF_NUMEL_PER_PAGE + token_offset * HEAD_DIM + d_offs


@triton.jit
def _hadamard_quantize_int8(acc, denom, ROUND_SCALE: tl.constexpr):
    x = (acc / denom).to(tl.bfloat16).to(tl.float32)
    x = _hadamard128(x).to(tl.bfloat16).to(tl.float32)

    q_max = 127.0
    q_max_inv = 1.0 / q_max
    absmax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(absmax * q_max_inv)))
    else:
        scale = absmax * q_max_inv

    quantized = tl.minimum(tl.maximum(x / scale, -q_max), q_max)
    quantized = libdevice.round(quantized).to(tl.int8)
    return quantized, scale


@triton.jit
def _kpool_softmax_rotate_write_cache_int8_kernel(
    buf_i8_ptr,
    buf_fp32_ptr,
    slot_k_ptr,
    slot_score_ptr,
    ape_ptr,
    loc_ptr,
    write_mask_ptr,
    compressed_k_ptr,
    compressed_scale_ptr,
    slot_k_stride_0,
    slot_k_stride_1,
    slot_score_stride_0,
    slot_score_stride_1,
    ape_stride_0,
    PAGE_SIZE: tl.constexpr,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
    PRESHUFFLE_TILE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    HAS_WRITE_MASK: tl.constexpr,
    RETURN_COMPRESSED: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    do_write = True
    if HAS_WRITE_MASK:
        do_write = tl.load(write_mask_ptr + row)

    offs = tl.arange(0, BLOCK_D)
    mask = (offs < HEAD_DIM) & do_write

    max_score = tl.full((BLOCK_D,), -float("inf"), tl.float32)
    for slot in tl.static_range(0, POOL_SIZE):
        score = tl.load(
            slot_score_ptr
            + row * slot_score_stride_0
            + slot * slot_score_stride_1
            + offs,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        score += tl.load(ape_ptr + slot * ape_stride_0 + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        max_score = tl.maximum(max_score, score)

    acc = tl.full((BLOCK_D,), 0.0, tl.float32)
    denom = tl.full((BLOCK_D,), 0.0, tl.float32)
    for slot in tl.static_range(0, POOL_SIZE):
        score = tl.load(
            slot_score_ptr
            + row * slot_score_stride_0
            + slot * slot_score_stride_1
            + offs,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        score += tl.load(ape_ptr + slot * ape_stride_0 + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        prob = tl.exp(score - max_score)
        denom += prob
        k = tl.load(
            slot_k_ptr + row * slot_k_stride_0 + slot * slot_k_stride_1 + offs,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc += k * prob

    x = acc / denom
    x = tl.where(do_write, x, 0.0).to(tl.bfloat16).to(tl.float32)
    x = _hadamard128(x).to(tl.bfloat16).to(tl.float32)

    q_min = -127.0
    q_max = 127.0
    q_max_inv = 1.0 / q_max
    absmax = tl.max(tl.abs(x), axis=0)
    absmax = tl.maximum(absmax, 1e-4)

    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(absmax * q_max_inv)))
    else:
        scale = absmax * q_max_inv

    quantized = tl.minimum(tl.maximum(x / scale, q_min), q_max)
    quantized = libdevice.round(quantized).to(tl.int8)

    if WRITE_CACHE:
        loc = tl.load(loc_ptr + row, mask=do_write, other=0)
        loc_page_index = loc // PAGE_SIZE
        loc_token_offset_in_page = loc % PAGE_SIZE
        out_k_offsets = _kpool_cache_k_offsets(
            loc_page_index,
            loc_token_offset_in_page,
            offs,
            BUF_NUMEL_PER_PAGE,
            HEAD_DIM,
            PRESHUFFLE_TILE,
        )
        out_s_offset = (
            loc_page_index * BUF_NUMEL_PER_PAGE // 4
            + S_OFFSET_NBYTES_IN_PAGE // 4
            + loc_token_offset_in_page
        )
        tl.store(buf_i8_ptr + out_k_offsets, quantized, mask=mask)
        tl.store(buf_fp32_ptr + out_s_offset, scale, mask=do_write)
    if RETURN_COMPRESSED:
        tl.store(
            compressed_k_ptr + row * HEAD_DIM + offs,
            quantized,
            mask=offs < HEAD_DIM,
        )
        tl.store(compressed_scale_ptr + row, scale)


@triton.jit
def _kpool_decode_update_and_maybe_write_cache_int8_kernel(
    buf_i8_ptr,
    buf_fp32_ptr,
    tail_k_ptr,
    tail_score_ptr,
    key_ptr,
    slot_score_ptr,
    ape_ptr,
    block_tables_ptr,
    req_pool_indices_ptr,
    positions_ptr,
    seq_lens_ptr,
    out_cache_loc_ptr,
    tail_k_stride_0,
    tail_k_stride_1,
    tail_score_stride_0,
    tail_score_stride_1,
    key_stride_0,
    slot_score_stride_0,
    ape_stride_0,
    block_tables_stride_0,
    block_tables_stride_1,
    REQ_POOL_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_TABLE_COLS: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
    PRESHUFFLE_TILE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INDEX_PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    dim_mask = offs < HEAD_DIM

    req_raw = tl.load(req_pool_indices_ptr + row)
    req_valid = (req_raw >= 0) & (req_raw < REQ_POOL_SIZE)
    req = tl.minimum(tl.maximum(req_raw, 0), REQ_POOL_SIZE - 1)

    pos = tl.load(positions_ptr + row)
    safe_pos = tl.maximum(pos, 0)
    seq_len = tl.load(seq_lens_ptr + row)
    cache_loc = tl.load(out_cache_loc_ptr + row)
    pos_valid = req_valid & (cache_loc != 0) & (pos >= 0) & (pos < seq_len)

    slot = safe_pos % POOL_SIZE
    phys_slot = safe_pos % TAIL_SIZE

    key = tl.load(
        key_ptr + row * key_stride_0 + offs,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)
    score_current = tl.load(
        slot_score_ptr + row * slot_score_stride_0 + offs,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)

    if pos_valid & (slot == POOL_SIZE - 1):
        pool_logical_start = safe_pos - slot
        max_score = tl.full((BLOCK_D,), -float("inf"), tl.float32)
        for pool_slot in tl.static_range(0, POOL_SIZE):
            is_current = pool_slot == slot
            phys = (pool_logical_start + pool_slot) % TAIL_SIZE
            score_buf = tl.load(
                tail_score_ptr
                + req * tail_score_stride_0
                + phys * tail_score_stride_1
                + offs,
                mask=dim_mask,
                other=0.0,
            ).to(tl.float32)
            score = tl.where(is_current, score_current, score_buf)
            score += tl.load(
                ape_ptr + pool_slot * ape_stride_0 + offs,
                mask=dim_mask,
                other=0.0,
            ).to(tl.float32)
            max_score = tl.maximum(max_score, score)

        acc = tl.full((BLOCK_D,), 0.0, tl.float32)
        denom = tl.full((BLOCK_D,), 0.0, tl.float32)
        for pool_slot in tl.static_range(0, POOL_SIZE):
            is_current = pool_slot == slot
            phys = (pool_logical_start + pool_slot) % TAIL_SIZE
            score_buf = tl.load(
                tail_score_ptr
                + req * tail_score_stride_0
                + phys * tail_score_stride_1
                + offs,
                mask=dim_mask,
                other=0.0,
            ).to(tl.float32)
            score = tl.where(is_current, score_current, score_buf)
            score += tl.load(
                ape_ptr + pool_slot * ape_stride_0 + offs,
                mask=dim_mask,
                other=0.0,
            ).to(tl.float32)
            prob = tl.exp(score - max_score)
            denom += prob
            k_buf = tl.load(
                tail_k_ptr + req * tail_k_stride_0 + phys * tail_k_stride_1 + offs,
                mask=dim_mask,
                other=0.0,
            ).to(tl.float32)
            k = tl.where(is_current, key, k_buf)
            acc += k * prob

        quantized, scale = _hadamard_quantize_int8(acc, denom, ROUND_SCALE)

        pool_id = safe_pos // POOL_SIZE
        pool_page_group = pool_id // INDEX_PAGE_SIZE
        token_page_row = pool_page_group * POOL_SIZE
        token_page_row = tl.minimum(tl.maximum(token_page_row, 0), BLOCK_TABLE_COLS - 1)
        packed_page = tl.load(
            block_tables_ptr
            + row * block_tables_stride_0
            + token_page_row * block_tables_stride_1,
        )
        loc_page_index = packed_page.to(tl.int64) // POOL_SIZE
        loc_token_offset_in_page = pool_id % INDEX_PAGE_SIZE
        out_k_offsets = _kpool_cache_k_offsets(
            loc_page_index,
            loc_token_offset_in_page,
            offs,
            BUF_NUMEL_PER_PAGE,
            HEAD_DIM,
            PRESHUFFLE_TILE,
        )
        out_s_offset = (
            loc_page_index * BUF_NUMEL_PER_PAGE // 4
            + S_OFFSET_NBYTES_IN_PAGE // 4
            + loc_token_offset_in_page
        )
        tl.store(buf_i8_ptr + out_k_offsets, quantized, mask=dim_mask)
        tl.store(buf_fp32_ptr + out_s_offset, scale)

    tail_k_offset = req * tail_k_stride_0 + phys_slot * tail_k_stride_1 + offs
    tail_score_offset = (
        req * tail_score_stride_0 + phys_slot * tail_score_stride_1 + offs
    )
    update_mask = dim_mask & pos_valid
    tl.store(tail_k_ptr + tail_k_offset, key, mask=update_mask)
    tl.store(tail_score_ptr + tail_score_offset, score_current, mask=update_mask)


@triton.jit
def _kpool_assemble_softmax_rotate_write_cache_int8_kernel(
    buf_i8_ptr,
    buf_fp32_ptr,
    chunk_k_ptr,
    chunk_score_ptr,
    tail_k_ptr,
    tail_score_ptr,
    req_pool_idx_ptr,
    n_from_tail_ptr,
    chunk_src_start_ptr,
    tail_logical_base_ptr,
    ape_ptr,
    loc_ptr,
    write_mask_ptr,
    chunk_stride_0,
    tail_stride_0,
    tail_stride_1,
    ape_stride_0,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
    PRESHUFFLE_TILE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    HAS_WRITE_MASK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INDEX_PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    if HAS_WRITE_MASK:
        if not tl.load(write_mask_ptr + row):
            return

    offs = tl.arange(0, BLOCK_D)
    mask = offs < HEAD_DIM

    n_tail = tl.load(n_from_tail_ptr + row)
    req = tl.load(req_pool_idx_ptr + row)
    chunk_src = tl.load(chunk_src_start_ptr + row)
    tail_base = tl.load(tail_logical_base_ptr + row)

    m = tl.full((BLOCK_D,), -float("inf"), tl.float32)
    acc = tl.full((BLOCK_D,), 0.0, tl.float32)
    denom = tl.full((BLOCK_D,), 0.0, tl.float32)
    for slot in tl.static_range(0, POOL_SIZE):
        if slot < n_tail:
            phys = (tail_base + slot) % TAIL_SIZE
            off = req * tail_stride_0 + phys * tail_stride_1 + offs
            score = tl.load(tail_score_ptr + off, mask=mask, other=0.0).to(tl.float32)
            k = tl.load(tail_k_ptr + off, mask=mask, other=0.0).to(tl.float32)
        else:
            off = (chunk_src + (slot - n_tail)) * chunk_stride_0 + offs
            score = tl.load(chunk_score_ptr + off, mask=mask, other=0.0).to(tl.float32)
            k = tl.load(chunk_k_ptr + off, mask=mask, other=0.0).to(tl.float32)

        score += tl.load(ape_ptr + slot * ape_stride_0 + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        new_m = tl.maximum(m, score)
        rescale = tl.exp(m - new_m)
        prob = tl.exp(score - new_m)
        denom = denom * rescale + prob
        acc = acc * rescale + k * prob
        m = new_m

    quantized, scale = _hadamard_quantize_int8(acc, denom, ROUND_SCALE)

    loc = tl.load(loc_ptr + row)
    loc_page_index = loc // INDEX_PAGE_SIZE
    loc_token_offset_in_page = loc % INDEX_PAGE_SIZE
    out_k_offsets = _kpool_cache_k_offsets(
        loc_page_index,
        loc_token_offset_in_page,
        offs,
        BUF_NUMEL_PER_PAGE,
        HEAD_DIM,
        PRESHUFFLE_TILE,
    )
    out_s_offset = (
        loc_page_index * BUF_NUMEL_PER_PAGE // 4
        + S_OFFSET_NBYTES_IN_PAGE // 4
        + loc_token_offset_in_page
    )
    tl.store(buf_i8_ptr + out_k_offsets, quantized, mask=mask)
    tl.store(buf_fp32_ptr + out_s_offset, scale)


@triton.jit
def _kpool_write_tail_and_maybe_compress_int8_kernel(
    key_ptr,
    score_ptr,
    tail_k_ptr,
    tail_score_ptr,
    ape_ptr,
    req_pool_indices_ptr,
    write_start_ptr,
    tail_logical_start_ptr,
    write_loc_ptr,
    out_cache_loc_ptr,
    effective_n_ptr,
    buf_i8_ptr,
    buf_fp32_ptr,
    key_stride_0,
    score_stride_0,
    tail_stride_0,
    tail_stride_1,
    ape_stride_0,
    write_loc_stride_0,
    N: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INDEX_PAGE_SIZE: tl.constexpr,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
    PRESHUFFLE_TILE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    HAS_EFFECTIVE_N: tl.constexpr,
    MAX_CLOSED_POOLS: tl.constexpr,
):
    b = tl.program_id(0)
    cache_loc_0 = tl.load(out_cache_loc_ptr + b * N)
    if cache_loc_0 == 0:
        return

    req = tl.load(req_pool_indices_ptr + b)
    write_start = tl.load(write_start_ptr + b)
    offs = tl.arange(0, BLOCK_D)
    dim_mask = offs < HEAD_DIM

    for i_n in tl.static_range(0, N):
        row = b * N + i_n
        k = tl.load(key_ptr + row * key_stride_0 + offs, mask=dim_mask)
        s = tl.load(score_ptr + row * score_stride_0 + offs, mask=dim_mask)
        phys = (write_start + i_n) % TAIL_SIZE
        dst = req * tail_stride_0 + phys * tail_stride_1 + offs
        tl.store(tail_k_ptr + dst, k, mask=dim_mask)
        tl.store(tail_score_ptr + dst, s, mask=dim_mask)

    if HAS_EFFECTIVE_N:
        gate_n = tl.load(effective_n_ptr + b).to(tl.int32)
    else:
        gate_n = N
    base_pool = write_start // POOL_SIZE
    n_pool = (write_start + gate_n) // POOL_SIZE - base_pool
    if n_pool == 0:
        return

    base0 = tl.load(tail_logical_start_ptr + b)
    for p in tl.static_range(0, MAX_CLOSED_POOLS):
        if p < n_pool:
            base = base0 + p * POOL_SIZE
            m = tl.full((BLOCK_D,), -float("inf"), tl.float32)
            acc = tl.full((BLOCK_D,), 0.0, tl.float32)
            denom = tl.full((BLOCK_D,), 0.0, tl.float32)
            for slot in tl.static_range(0, POOL_SIZE):
                phys = (base + slot) % TAIL_SIZE
                off = req * tail_stride_0 + phys * tail_stride_1 + offs
                score = tl.load(tail_score_ptr + off, mask=dim_mask, other=0.0).to(
                    tl.float32
                )
                k_ld = tl.load(tail_k_ptr + off, mask=dim_mask, other=0.0).to(
                    tl.float32
                )
                score += tl.load(
                    ape_ptr + slot * ape_stride_0 + offs,
                    mask=dim_mask,
                    other=0.0,
                ).to(tl.float32)
                new_m = tl.maximum(m, score)
                rescale = tl.exp(m - new_m)
                prob = tl.exp(score - new_m)
                denom = denom * rescale + prob
                acc = acc * rescale + k_ld * prob
                m = new_m

            quantized, scale = _hadamard_quantize_int8(acc, denom, ROUND_SCALE)
            loc = tl.load(write_loc_ptr + b * write_loc_stride_0 + p)
            loc_page_index = loc // INDEX_PAGE_SIZE
            loc_token_offset_in_page = loc % INDEX_PAGE_SIZE
            out_k_offsets = _kpool_cache_k_offsets(
                loc_page_index,
                loc_token_offset_in_page,
                offs,
                BUF_NUMEL_PER_PAGE,
                HEAD_DIM,
                PRESHUFFLE_TILE,
            )
            out_s_offset = (
                loc_page_index * BUF_NUMEL_PER_PAGE // 4
                + S_OFFSET_NBYTES_IN_PAGE // 4
                + loc_token_offset_in_page
            )
            tl.store(buf_i8_ptr + out_k_offsets, quantized, mask=dim_mask)
            tl.store(buf_fp32_ptr + out_s_offset, scale)


# ---------------------------------------------------------------------------
# Python wrappers replacing kpool_fp8_index's 4 write/compress entrypoints
# ---------------------------------------------------------------------------


def kpool_softmax_rotate_write_cache_int8(
    pool,
    buf: torch.Tensor,
    slot_k: torch.Tensor,
    slot_score: torch.Tensor,
    ape: torch.Tensor,
    loc: torch.Tensor,
    write_mask: torch.Tensor | None = None,
    round_scale: bool = False,
    return_compressed: bool = False,
    write_cache: bool = True,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    assert slot_k.ndim == 3
    assert slot_score.shape == slot_k.shape
    assert ape.shape == slot_k.shape[1:]
    assert slot_k.shape[2] == _INDEX_HEAD_DIM
    assert slot_k.dtype == torch.bfloat16
    assert slot_score.dtype in _KPOOL_SCORE_DTYPES
    assert ape.dtype == torch.float32
    assert buf.dtype == torch.uint8
    assert pool.index_page_size == _BLOCK_SIZE_K
    assert pool.index_head_dim == _INDEX_HEAD_DIM
    assert loc.dtype == torch.int64
    assert write_cache or return_compressed

    slot_k = slot_k.contiguous()
    slot_score = slot_score.contiguous()
    ape = ape.contiguous()
    loc = loc.contiguous()
    if write_mask is None:
        write_mask = torch.empty((1,), dtype=torch.bool, device=slot_k.device)
        has_write_mask = False
    else:
        assert write_mask.shape == (slot_k.shape[0],)
        assert not return_compressed
        write_mask = write_mask.contiguous()
        has_write_mask = True

    if slot_k.shape[0] == 0:
        if return_compressed:
            return (
                torch.empty(
                    (0, slot_k.shape[2]), dtype=torch.int8, device=slot_k.device
                ),
                torch.empty((0,), dtype=torch.float32, device=slot_k.device),
            )
        return None

    buf_i8 = buf.view(torch.int8)
    buf_fp32 = buf.view(torch.float32)
    if return_compressed:
        compressed_k = torch.empty(
            (slot_k.shape[0], slot_k.shape[2]), dtype=torch.int8, device=slot_k.device
        )
        compressed_scale = torch.empty(
            (slot_k.shape[0],), dtype=torch.float32, device=slot_k.device
        )
    else:
        compressed_k = buf_i8
        compressed_scale = buf_fp32

    _kpool_softmax_rotate_write_cache_int8_kernel[(slot_k.shape[0],)](
        buf_i8,
        buf_fp32,
        slot_k,
        slot_score,
        ape,
        loc,
        write_mask,
        compressed_k,
        compressed_scale,
        slot_k.stride(0),
        slot_k.stride(1),
        slot_score.stride(0),
        slot_score.stride(1),
        ape.stride(0),
        PAGE_SIZE=pool.index_page_size,
        BUF_NUMEL_PER_PAGE=buf.shape[1],
        PRESHUFFLE_TILE=0,
        POOL_SIZE=slot_k.shape[1],
        HEAD_DIM=slot_k.shape[2],
        S_OFFSET_NBYTES_IN_PAGE=pool.index_page_size * pool.index_head_dim,
        ROUND_SCALE=round_scale,
        HAS_WRITE_MASK=has_write_mask,
        RETURN_COMPRESSED=return_compressed,
        WRITE_CACHE=write_cache,
        BLOCK_D=triton.next_power_of_2(slot_k.shape[2]),
    )
    if return_compressed:
        return compressed_k, compressed_scale
    return None


def kpool_decode_update_and_maybe_write_cache_int8(
    pool,
    buf: torch.Tensor,
    tail_k: torch.Tensor,
    tail_score: torch.Tensor,
    key: torch.Tensor,
    slot_score: torch.Tensor,
    ape: torch.Tensor,
    block_tables: torch.Tensor,
    req_pool_indices: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    round_scale: bool = False,
) -> None:
    batch = key.shape[0]
    if batch == 0:
        return

    key = key.contiguous()
    slot_score = slot_score.contiguous()
    ape = ape.contiguous()
    req_pool_indices = req_pool_indices.contiguous()
    positions = positions.contiguous()
    seq_lens = seq_lens.contiguous()
    out_cache_loc = out_cache_loc.contiguous()

    buf_i8 = buf.view(torch.int8)
    buf_fp32 = buf.view(torch.float32)
    _kpool_decode_update_and_maybe_write_cache_int8_kernel[(batch,)](
        buf_i8,
        buf_fp32,
        tail_k,
        tail_score,
        key,
        slot_score,
        ape,
        block_tables,
        req_pool_indices,
        positions,
        seq_lens,
        out_cache_loc,
        tail_k.stride(0),
        tail_k.stride(1),
        tail_score.stride(0),
        tail_score.stride(1),
        key.stride(0),
        slot_score.stride(0),
        ape.stride(0),
        block_tables.stride(0),
        block_tables.stride(1),
        REQ_POOL_SIZE=tail_k.shape[0],
        PAGE_SIZE=pool.page_size,
        BUF_NUMEL_PER_PAGE=buf.shape[1],
        PRESHUFFLE_TILE=0,
        POOL_SIZE=pool.index_kpool,
        TAIL_SIZE=tail_k.shape[1],
        HEAD_DIM=tail_k.shape[2],
        BLOCK_TABLE_COLS=block_tables.shape[1],
        S_OFFSET_NBYTES_IN_PAGE=pool.index_page_size * pool.index_head_dim,
        ROUND_SCALE=round_scale,
        BLOCK_D=triton.next_power_of_2(tail_k.shape[2]),
        INDEX_PAGE_SIZE=pool.index_page_size,
    )


def kpool_assemble_softmax_rotate_write_cache_int8(
    pool,
    buf: torch.Tensor,
    chunk_k: torch.Tensor,
    chunk_score: torch.Tensor,
    tail_k: torch.Tensor,
    tail_score: torch.Tensor,
    req_pool_idx: torch.Tensor,
    n_from_tail: torch.Tensor,
    chunk_src_start: torch.Tensor,
    tail_logical_base: torch.Tensor,
    ape: torch.Tensor,
    loc: torch.Tensor,
    write_mask: torch.Tensor | None = None,
    round_scale: bool = False,
) -> None:
    kpool = pool.index_kpool
    n_pools = req_pool_idx.shape[0]
    if n_pools == 0:
        return

    chunk_k = chunk_k.contiguous()
    chunk_score = chunk_score.contiguous()
    ape = ape.contiguous()
    loc = loc.contiguous()
    if write_mask is None:
        write_mask = torch.empty((1,), dtype=torch.bool, device=chunk_k.device)
        has_write_mask = False
    else:
        write_mask = write_mask.contiguous()
        has_write_mask = True

    buf_i8 = buf.view(torch.int8)
    buf_fp32 = buf.view(torch.float32)
    index_page_size = pool.index_page_size
    _kpool_assemble_softmax_rotate_write_cache_int8_kernel[(n_pools,)](
        buf_i8,
        buf_fp32,
        chunk_k,
        chunk_score,
        tail_k,
        tail_score,
        req_pool_idx,
        n_from_tail,
        chunk_src_start,
        tail_logical_base,
        ape,
        loc,
        write_mask,
        chunk_k.stride(0),
        tail_k.stride(0),
        tail_k.stride(1),
        ape.stride(0),
        BUF_NUMEL_PER_PAGE=buf.shape[1],
        PRESHUFFLE_TILE=0,
        POOL_SIZE=kpool,
        TAIL_SIZE=tail_k.shape[1],
        HEAD_DIM=_INDEX_HEAD_DIM,
        S_OFFSET_NBYTES_IN_PAGE=index_page_size * _INDEX_HEAD_DIM,
        ROUND_SCALE=round_scale,
        HAS_WRITE_MASK=has_write_mask,
        BLOCK_D=triton.next_power_of_2(_INDEX_HEAD_DIM),
        INDEX_PAGE_SIZE=index_page_size,
    )


def kpool_write_tail_and_maybe_compress_int8(
    pool,
    buf: torch.Tensor,
    key: torch.Tensor,
    score: torch.Tensor,
    tail_k: torch.Tensor,
    tail_score: torch.Tensor,
    ape: torch.Tensor,
    req_pool_indices: torch.Tensor,
    write_start: torch.Tensor,
    tail_logical_start: torch.Tensor,
    write_loc: torch.Tensor,
    out_cache_loc: torch.Tensor,
    num_draft_tokens: int,
    round_scale: bool,
    effective_n_per_batch: Optional[torch.Tensor] = None,
) -> None:
    from sglang.srt.layers.attention.dsa.kpool_fp8_index import kpool_max_closed_pools

    bn = key.shape[0]
    if bn == 0:
        return
    assert bn % num_draft_tokens == 0
    bs = bn // num_draft_tokens
    max_closed_pools = kpool_max_closed_pools(num_draft_tokens, pool.index_kpool)

    key = key.contiguous()
    score = score.contiguous()
    ape = ape.contiguous()
    req_pool_indices = req_pool_indices.contiguous()
    write_start = write_start.contiguous()
    tail_logical_start = tail_logical_start.contiguous()
    write_loc = write_loc.contiguous()
    out_cache_loc = out_cache_loc.contiguous()
    if effective_n_per_batch is not None:
        effective_n_per_batch = effective_n_per_batch.contiguous()

    index_page_size = pool.index_page_size
    buf_i8 = buf.view(torch.int8)
    buf_fp32 = buf.view(torch.float32)
    _kpool_write_tail_and_maybe_compress_int8_kernel[(bs,)](
        key,
        score,
        tail_k,
        tail_score,
        ape,
        req_pool_indices,
        write_start,
        tail_logical_start,
        write_loc,
        out_cache_loc,
        effective_n_per_batch,
        buf_i8,
        buf_fp32,
        key.stride(0),
        score.stride(0),
        tail_k.stride(0),
        tail_k.stride(1),
        ape.stride(0),
        write_loc.stride(0),
        N=num_draft_tokens,
        POOL_SIZE=pool.index_kpool,
        TAIL_SIZE=tail_k.shape[1],
        HEAD_DIM=_INDEX_HEAD_DIM,
        BLOCK_D=triton.next_power_of_2(_INDEX_HEAD_DIM),
        INDEX_PAGE_SIZE=index_page_size,
        BUF_NUMEL_PER_PAGE=buf.shape[1],
        PRESHUFFLE_TILE=0,
        S_OFFSET_NBYTES_IN_PAGE=index_page_size * pool.index_head_dim,
        ROUND_SCALE=round_scale,
        HAS_EFFECTIVE_N=effective_n_per_batch is not None,
        MAX_CLOSED_POOLS=max_closed_pools,
    )


# ---------------------------------------------------------------------------
# DeepGEMM int8 MQA logits proxy & IndexerKPool glue
# ---------------------------------------------------------------------------


class _Int8DeepGemmProxy:
    """Proxy for ``deep_gemm`` inside ``dsa_indexer_kpool`` routing FP8 MQA
    logits calls to their SM80 INT8 equivalents."""

    def __init__(self, real_dg):
        self._dg = real_dg

    def fp8_mqa_logits(
        self,
        q,
        kv_s,
        weights,
        cu_seq_len_k_start,
        cu_seq_len_k_end,
        *,
        clean_logits: bool = True,
        **kwargs,
    ):
        k, k_scale = kv_s
        if k.dtype != torch.int8:
            k = k.view(torch.int8)
        if q.dtype != torch.int8:
            q = q.view(torch.int8)
        return self._dg.int8_mqa_logits(
            q,
            (k, k_scale),
            weights,
            cu_seq_len_k_start,
            cu_seq_len_k_end,
            clean_logits=clean_logits,
            **kwargs,
        )

    def fp8_paged_mqa_logits(
        self,
        q,
        fused_kv_cache,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_context_len,
        *,
        clean_logits: bool = False,
        **kwargs,
    ):
        if q.dtype != torch.int8:
            q = q.view(torch.int8)
        return self._dg.int8_paged_mqa_logits(
            q,
            fused_kv_cache,
            weights,
            context_lens,
            block_table,
            schedule_meta,
            max_context_len,
            clean_logits=clean_logits,
            **kwargs,
        )

    def __getattr__(self, name: str):
        return getattr(self._dg, name)


def _int8_act_quant(x: torch.Tensor, block_size=None, scale_fmt=None):
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    return per_token_quant_int8(x)


def _forward_native_to_cuda(original_fn, self, *args, **kwargs):
    return self.forward_cuda(*args, **kwargs)


def patch_dsa_indexer_int8() -> None:
    """Enable INT8 DSA KPool Indexer on SM80 PPU when bypass is off."""
    if not _enabled():
        return

    try:
        import deep_gemm
    except ImportError:
        logger.warning("thead: deep_gemm unavailable; skipping INT8 DSA indexer patch")
        return

    if not (
        hasattr(deep_gemm, "int8_mqa_logits")
        and hasattr(deep_gemm, "int8_paged_mqa_logits")
    ):
        logger.warning(
            "thead: deep_gemm lacks int8_mqa_logits/int8_paged_mqa_logits; "
            "skipping INT8 DSA indexer patch"
        )
        return

    from sglang.kernels.ops.quantization import act_quant_triton
    from sglang.srt.layers.attention.dsa import dsa_indexer_kpool, kpool_fp8_index
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    # 1. Replace K-pool write/compress kernels with INT8 versions.
    kpool_fp8_index.kpool_softmax_rotate_write_cache = (
        kpool_softmax_rotate_write_cache_int8
    )
    kpool_fp8_index.kpool_decode_update_and_maybe_write_cache = (
        kpool_decode_update_and_maybe_write_cache_int8
    )
    kpool_fp8_index.kpool_assemble_softmax_rotate_write_cache = (
        kpool_assemble_softmax_rotate_write_cache_int8
    )
    kpool_fp8_index.kpool_write_tail_and_maybe_compress = (
        kpool_write_tail_and_maybe_compress_int8
    )

    # 2. Replace FP8 Q act_quant with per-token INT8 quant.
    act_quant_triton.act_quant = _int8_act_quant

    # 3. Route deep_gemm FP8 MQA logits inside dsa_indexer_kpool to INT8.
    dsa_indexer_kpool.deep_gemm = _Int8DeepGemmProxy(deep_gemm)

    # 4. Bridge IndexerKPool.forward_native -> forward_cuda on thead ("oot").
    target = (
        "sglang.srt.layers.attention.dsa.dsa_indexer_kpool.IndexerKPool.forward_native"
    )
    if target not in HookRegistry._patched:
        HookRegistry.register(target, _forward_native_to_cuda, HookType.AROUND)
        HookRegistry.apply_hooks()
    logger.info(
        "thead: INT8 DSA KPool indexer enabled via deep_gemm.int8_*_mqa_logits"
    )
