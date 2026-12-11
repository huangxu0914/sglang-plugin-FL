# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for T-Head PPU model-scoped patches and PlatformFL.post_load_model."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.nn as nn

pytest.importorskip("sglang")

from sglang_fl.dispatch.backends.vendor.thead import model_patches as mp
from sglang_fl.dispatch.model_patch import ModelPatchRegistry, ModelPatchSpec
from sglang_fl.platform import PlatformFL
from sglang_fl.utils import import_optional_vendor_module


def _make_platform_stub(vendor_name: str, device_type: str = "cuda"):
    p = PlatformFL.__new__(PlatformFL)
    p._vendor_name = vendor_name
    p._device_type = device_type
    return p


class _FakeW8A8Int8LinearMethod:
    pass


_FakeW8A8Int8LinearMethod.__name__ = "W8A8Int8LinearMethod"


class _FakeW8A8Int8MoEMethod:
    pass


_FakeW8A8Int8MoEMethod.__name__ = "W8A8Int8MoEMethod"


class _FakeIndexerKPool(nn.Module):
    pass


_FakeIndexerKPool.__name__ = "IndexerKPool"


class _FakeLinear(nn.Module):
    def __init__(self, quant_method=None):
        super().__init__()
        self.quant_method = quant_method


class _FakeFusedMoE(nn.Module):
    def __init__(self, quant_method=None):
        super().__init__()
        self.quant_method = quant_method


_FakeFusedMoE.__name__ = "FusedMoE"


class _PlainLlamaForCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["LlamaForCausalLM"],
            model_type="llama",
        )
        self.proj = _FakeLinear(quant_method=None)


_PlainLlamaForCausalLM.__name__ = "LlamaForCausalLM"


class _QwenMoEBF16(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            model_type="qwen3_5_moe",
            text_config=SimpleNamespace(
                model_type="qwen3_5_moe_text",
                num_experts=64,
            ),
        )
        self.moe = _FakeFusedMoE(quant_method=None)


_QwenMoEBF16.__name__ = "Qwen3_5MoeForConditionalGeneration"


class _Glm5NextW8A8(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["Glm5NextForConditionalGeneration"],
            model_type="glm5_next",
            text_config=SimpleNamespace(
                model_type="glm5_next_text",
                index_kpool=4,
                index_n_heads=32,
                index_topk=2048,
                mhc=True,
                hc_mult=4,
                n_routed_experts=288,
            ),
        )
        self.linear = _FakeLinear(quant_method=_FakeW8A8Int8LinearMethod())
        self.moe = _FakeFusedMoE(quant_method=_FakeW8A8Int8MoEMethod())
        self.indexer = _FakeIndexerKPool()


_Glm5NextW8A8.__name__ = "Glm5NextForConditionalGeneration"


class _Glm5NextDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["Glm5NextForConditionalGenerationNextN"],
            model_type="glm5_next_text",
            mhc=True,
            hc_mult=4,
            n_routed_experts=288,
        )
        self.linear = _FakeLinear(quant_method=_FakeW8A8Int8LinearMethod())
        self.moe = _FakeFusedMoE(quant_method=_FakeW8A8Int8MoEMethod())


_Glm5NextDraft.__name__ = "Glm5NextForConditionalGenerationNextN"


@pytest.fixture(autouse=True)
def _clean_model_patch_state(monkeypatch):
    monkeypatch.delenv(mp.MODE_ENV, raising=False)
    monkeypatch.delenv("SGLANG_FL_MODEL_PATCHES", raising=False)
    mp.reset_applied_model_patches()
    yield
    mp.reset_applied_model_patches()


def test_thead_registry_uses_lazy_string_targets():
    assert isinstance(mp.REGISTRY, ModelPatchRegistry)
    for spec in mp.REGISTRY.specs:
        assert isinstance(spec.target, str) and ":" in spec.target


def test_plain_bf16_llama_matches_zero_model_patches():
    ctx, matched = mp.select_model_patches(_PlainLlamaForCausalLM())
    assert ctx.model_class == "LlamaForCausalLM"
    assert [s.name for s in matched] == []


def test_qwen_bf16_moe_only_matches_moe_flaggems():
    ctx, matched = mp.select_model_patches(_QwenMoEBF16())
    assert [s.name for s in matched] == ["moe_flaggems"]


def test_glm5_next_w8a8_matches_full_glm5_patch_set():
    ctx, matched = mp.select_model_patches(_Glm5NextW8A8())
    assert ctx.has_quant_method("W8A8Int8LinearMethod")
    assert ctx.has_quant_method("W8A8Int8MoEMethod")
    assert ctx.has_module("IndexerKPool")
    assert [s.name for s in matched] == [
        "w8a8_int8_gemm",
        "w8a8_int8_moe",
        "dsa_indexer_bypass",
        "dsa_indexer_int8",
        "flashmla_sparse",
        "mhc_deepgemm",
        "flagos_ops_coverage",
        "moe_flaggems",
    ]


def test_glm5_next_draft_and_target_apply_idempotently(monkeypatch):
    calls: list[str] = []
    fake_specs = [
        ModelPatchSpec(
            name=s.name,
            target=lambda n=s.name: calls.append(n),
            architectures=s.architectures,
            model_types=s.model_types,
            quant_methods=s.quant_methods,
            module_classes=s.module_classes,
            predicate=s.predicate,
        )
        for s in mp.REGISTRY.specs
    ]
    monkeypatch.setattr(mp.REGISTRY, "_specs", fake_specs)

    first = mp.apply_model_patches(_Glm5NextDraft())
    assert "flagos_ops_coverage" in first
    assert "w8a8_int8_gemm" in first
    assert "dsa_indexer_int8" not in first

    second = mp.apply_model_patches(_Glm5NextW8A8())
    assert second == ["dsa_indexer_bypass", "dsa_indexer_int8", "flashmla_sparse"]
    assert len(calls) == len(set(calls))


def test_env_mode_overrides(monkeypatch):
    llama = _PlainLlamaForCausalLM()

    monkeypatch.setenv(mp.MODE_ENV, "none")
    _, matched = mp.select_model_patches(_Glm5NextW8A8())
    assert matched == []

    monkeypatch.setenv(mp.MODE_ENV, "all")
    _, matched = mp.select_model_patches(llama)
    assert len(matched) == len(mp.REGISTRY.specs)

    monkeypatch.setenv(mp.MODE_ENV, "w8a8_int8_gemm,mhc_deepgemm")
    _, matched = mp.select_model_patches(llama)
    assert [s.name for s in matched] == ["w8a8_int8_gemm", "mhc_deepgemm"]

    monkeypatch.setenv(mp.MODE_ENV, "nonexistent_patch")
    with pytest.raises(ValueError, match="nonexistent_patch"):
        mp.select_model_patches(llama)


def test_platform_post_load_model_dispatches_to_registry(inject_vendor_module):
    mod = inject_vendor_module("fakevendor_reg", "model_patches")
    spy = Mock()
    mod.REGISTRY = SimpleNamespace(apply=spy)

    p = _make_platform_stub("fakevendor_reg")
    model = _PlainLlamaForCausalLM()
    p.post_load_model(model)
    spy.assert_called_once_with(model)


def test_platform_post_load_model_supports_legacy_apply_fn(inject_vendor_module):
    mod = inject_vendor_module("fakevendor_postload", "model_patches")
    spy = Mock()
    mod.apply_model_patches = spy

    p = _make_platform_stub("fakevendor_postload")
    model = _PlainLlamaForCausalLM()
    p.post_load_model(model)
    spy.assert_called_once_with(model)


def test_platform_post_load_model_noop_when_absent():
    p = _make_platform_stub("nonexistent_vendor_postload_xyz")
    p.post_load_model(_PlainLlamaForCausalLM())


def test_platform_post_load_model_propagates_errors(inject_vendor_module):
    mod = inject_vendor_module("fakevendor_fail", "model_patches")

    def _boom(_model):
        raise RuntimeError("model patch boom")

    mod.apply_model_patches = _boom
    p = _make_platform_stub("fakevendor_fail")
    with pytest.raises(RuntimeError, match="model patch boom"):
        p.post_load_model(_PlainLlamaForCausalLM())


def test_thead_has_no_load_plugin_patch_module():
    """thead must not ship vendor/thead/patch.py so load_plugin() does nothing."""
    assert import_optional_vendor_module("thead", "patch") is None
