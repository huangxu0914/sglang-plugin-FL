# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PPU dense W8A8 INT8 GEMM hook (deep_gemm.int8_gemm_nt).

The numeric checks run the real kernel, because the two ways this goes wrong
(weight layout, output dtype) only show up against ``deep_gemm`` itself. They are
skipped where no PPU or no ``deep_gemm`` is present.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("sglang")

from sglang_fl.dispatch.backends.vendor.thead.patches import w8a8_int8_gemm as patch

_HAS_DEEP_GEMM_PPU = False
try:  # real package only; the PPU import placeholder has no int8_gemm_nt kernel
    import deep_gemm

    _HAS_DEEP_GEMM_PPU = (
        torch.cuda.is_available()
        and hasattr(deep_gemm, "int8_gemm_nt")
        and not getattr(deep_gemm, "__sglang_fl_placeholder__", False)
    )
except Exception:  # pragma: no cover - environment dependent
    pass

needs_ppu = pytest.mark.skipif(
    not _HAS_DEEP_GEMM_PPU, reason="needs a PPU with the vendor deep_gemm"
)


def _quantize(x: torch.Tensor):
    # The reference must use the quantizer the hook uses. SGLang's triton kernel
    # rounds ~0.1% of elements differently from torch.round(), which would make
    # an exact comparison fail for reasons that have nothing to do with the GEMM.
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    q, scale = per_token_quant_int8(x.contiguous().view(-1, x.shape[-1]))
    return q, scale


def _layer(n: int, k: int, device: str):
    # Stored [N, K] in the checkpoint; process_weights_after_loading leaves the
    # [K, N] transpose view as layer.weight, so layer.weight.t() is contiguous.
    ckpt = torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8)
    scale = (torch.rand(n, 1, device=device) * 0.01 + 1e-3).float()
    return SimpleNamespace(weight=ckpt.t(), weight_scale=scale)


def _reference(x: torch.Tensor, layer) -> torch.Tensor:
    q, scale = _quantize(x)
    out = (q.float() @ layer.weight.float()) * scale * layer.weight_scale.view(1, -1)
    return out.to(x.dtype)


@needs_ppu
@pytest.mark.parametrize("m", [1, 7, 128, 2048])
def test_hook_matches_torch_reference(m: int) -> None:
    torch.manual_seed(0)
    k, n = 4096, 2048
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    layer = _layer(n, k, "cuda")
    original = Mock(side_effect=AssertionError("must not fall back"))

    out = patch._int8_linear_apply(original, object(), layer, x)

    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert torch.equal(out, _reference(x, layer))
    original.assert_not_called()


@needs_ppu
def test_hook_keeps_leading_dims_and_adds_bias() -> None:
    torch.manual_seed(1)
    k, n = 1536, 4096
    x = torch.randn(2, 5, k, device="cuda", dtype=torch.bfloat16)
    layer = _layer(n, k, "cuda")
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

    out = patch._int8_linear_apply(Mock(), object(), layer, x, bias)

    want = _reference(x.view(-1, k), layer) + bias
    assert out.shape == (2, 5, n)
    assert torch.equal(out.view(-1, n), want)


@needs_ppu
def test_hook_returns_the_input_dtype_when_not_bf16() -> None:
    # deep_gemm only writes bf16; the hook converts back for fp16 callers.
    k, n = 4096, 2048
    x = torch.randn(4, k, device="cuda", dtype=torch.float16)
    out = patch._int8_linear_apply(Mock(), object(), _layer(n, k, "cuda"), x)
    assert out.dtype == torch.float16


@needs_ppu
def test_non_contiguous_weight_uses_the_stock_path() -> None:
    k, n = 4096, 2048
    x = torch.randn(2, k, device="cuda", dtype=torch.bfloat16)
    layer = _layer(n, k, "cuda")
    layer.weight = torch.randint(-127, 128, (k, n), device="cuda", dtype=torch.int8)
    original = Mock(return_value="stock")

    assert patch._int8_linear_apply(original, "self", layer, x, None) == "stock"
    original.assert_called_once_with("self", layer, x, None)


def test_cpu_input_uses_the_stock_path() -> None:
    # No deep_gemm needed: the device check comes first.
    pytest.importorskip("deep_gemm")
    layer = SimpleNamespace(
        weight=torch.zeros(8, 4, dtype=torch.int8).t(), weight_scale=torch.ones(4, 1)
    )
    original = Mock(return_value="stock")
    x = torch.zeros(1, 8)

    assert patch._int8_linear_apply(original, "self", layer, x, None) == "stock"


def test_hook_is_registered_on_the_linear_method(monkeypatch) -> None:
    from sglang.srt.plugins import hook_registry

    registered = []
    monkeypatch.setattr(
        hook_registry.HookRegistry,
        "register",
        staticmethod(lambda target, fn, kind: registered.append((target, fn, kind))),
    )

    patch.patch_w8a8_int8_gemm()

    target, fn, kind = registered[0]
    assert target.endswith("W8A8Int8LinearMethod.apply")
    assert fn is patch._int8_linear_apply
    assert kind == hook_registry.HookType.AROUND


def test_w8a8_int8_ignore_mapper_rewrites_hf_prefixes() -> None:
    from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
    from sglang.srt.models.utils import WeightsMapper

    patch._patch_w8a8_int8_ignore_mapper()
    cfg = W8A8Int8Config(
        {
            "ignore": [
                "lm_head",
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.3.mlp.gate",
                "model.visual.blocks.0.attn.qkv",
            ]
        }
    )
    mapper = WeightsMapper(
        orig_to_new_substr={"model.visual": "visual"},
        orig_to_new_prefix={"model.language_model.": "model."},
        orig_to_new_suffix={".attn.qkv": ".attn.qkv_proj"},
    )
    cfg.apply_weight_name_mapper(mapper)

    assert cfg.ignore == [
        "lm_head",
        "model.layers.0.self_attn.q_proj",
        "model.layers.3.mlp.gate",
        "visual.blocks.0.attn.qkv_proj",
    ]
    assert cfg.quant_description["ignore"] == cfg.ignore
