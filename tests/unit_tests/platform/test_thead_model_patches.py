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


class _PlainLlamaForCausalLM(nn.Module):
    pass


_PlainLlamaForCausalLM.__name__ = "LlamaForCausalLM"


class _QwenMoE(nn.Module):
    pass


_QwenMoE.__name__ = "Qwen3_5MoeForConditionalGeneration"


class _Glm5NextTarget(nn.Module):
    pass


_Glm5NextTarget.__name__ = "Glm5NextForConditionalGeneration"


class _Glm5NextDraft(nn.Module):
    pass


_Glm5NextDraft.__name__ = "Glm5NextForConditionalGenerationNextN"


@pytest.fixture(autouse=True)
def _clean_model_patch_state(monkeypatch):
    monkeypatch.delenv(mp.MODE_ENV, raising=False)
    monkeypatch.delenv("SGLANG_FL_MODEL_PATCHES", raising=False)
    mp.reset_applied_model_patches()
    yield
    mp.reset_applied_model_patches()


def test_thead_registry_uses_lazy_string_targets_and_explicit_models():
    assert isinstance(mp.REGISTRY, ModelPatchRegistry)
    for spec in mp.REGISTRY.specs:
        assert isinstance(spec.target, str) and ":" in spec.target
        assert spec.models


@pytest.mark.parametrize("model_cls", [_PlainLlamaForCausalLM, _QwenMoE])
def test_unlisted_models_match_zero_patches(model_cls):
    model_class, matched = mp.select_model_patches(model_cls())
    assert model_class == model_cls.__name__
    assert matched == []


@pytest.mark.parametrize("model_cls", [_Glm5NextTarget, _Glm5NextDraft])
def test_glm5_next_target_and_draft_match_full_glm5_patch_set(model_cls):
    model_class, matched = mp.select_model_patches(model_cls())
    assert model_class == model_cls.__name__
    assert [s.name for s in matched] == [
        "w8a8_int8_gemm",
        "w8a8_int8_moe",
        "dsa_indexer_bypass",
        "dsa_indexer_int8",
        "flashmla_sparse",
        "mhc_deepgemm",
        "flagos_ops_coverage",
    ]


def test_glm5_next_target_then_draft_is_idempotent(monkeypatch):
    calls: list[str] = []
    fake_specs = [
        ModelPatchSpec(
            name=s.name,
            target=lambda n=s.name: calls.append(n),
            models=s.models,
        )
        for s in mp.REGISTRY.specs
    ]
    monkeypatch.setattr(mp.REGISTRY, "_specs", fake_specs)

    first = mp.apply_model_patches(_Glm5NextTarget())
    assert len(first) == len(fake_specs)

    # Draft model loaded in the same worker hits the idempotency guard.
    second = mp.apply_model_patches(_Glm5NextDraft())
    assert second == []
    assert calls == [s.name for s in fake_specs]


def test_env_mode_overrides(monkeypatch):
    llama = _PlainLlamaForCausalLM()

    monkeypatch.setenv(mp.MODE_ENV, "none")
    _, matched = mp.select_model_patches(_Glm5NextTarget())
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
