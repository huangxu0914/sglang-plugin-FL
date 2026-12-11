# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the cross-vendor ModelPatchRegistry framework in dispatch.model_patch."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.nn as nn

from sglang_fl.dispatch.model_patch import (
    GLOBAL_MODE_ENV,
    ModelContext,
    ModelPatchRegistry,
    ModelPatchSpec,
)


class _DummyQuant:
    pass


_DummyQuant.__name__ = "CustomQuantMethod"


class _DummyChild(nn.Module):
    def __init__(self, qm=None):
        super().__init__()
        self.quant_method = qm


_DummyChild.__name__ = "SpecialAttention"


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["DemoV2ForConditionalGeneration"],
            model_type="demo_v2",
            text_config=SimpleNamespace(
                model_type="demo_v2_text",
                num_experts=32,
                use_special_flag=True,
            ),
        )
        self.attn = _DummyChild(qm=_DummyQuant())


_DummyModel.__name__ = "DemoV2ForConditionalGeneration"


def test_model_context_inspects_root_and_text_config_and_modules():
    ctx = ModelContext.from_model(_DummyModel())
    assert ctx.model_class == "DemoV2ForConditionalGeneration"
    assert ctx.architectures == ("DemoV2ForConditionalGeneration",)
    assert ctx.model_types == ("demo_v2", "demo_v2_text")
    assert ctx.has_module("SpecialAttention")
    assert not ctx.has_module("OtherModule")
    assert ctx.has_quant_method("CustomQuantMethod")
    assert ctx.matches_arch("DemoV2*")
    assert ctx.matches_arch("DemoV2ForConditionalGeneration")
    assert not ctx.matches_arch("Llama*")
    assert ctx.matches_model_type("demo_v2_text")
    assert ctx.config_any("num_experts", lambda v: (v or 0) > 16)
    assert ctx.config_any("use_special_flag")
    assert not ctx.config_any("missing_key")


def test_lazy_target_imports_only_when_matched(monkeypatch):
    imported: list[str] = []
    calls: list[str] = []

    fake_pkg = "sglang_fl._test_lazy_vendor"
    fake_mod_name = f"{fake_pkg}.patches.opt_a"
    fake_mod = ModuleType(fake_mod_name)
    fake_mod.apply_opt_a = lambda: calls.append("opt_a")

    real_import = __import__("importlib").import_module

    def _spy_import(name, package=None):
        full = (
            __import__("importlib").util.resolve_name(name, package)
            if name.startswith(".")
            else name
        )
        imported.append(full)
        if full == fake_mod_name:
            return fake_mod
        return real_import(name, package=package)

    monkeypatch.setattr("importlib.import_module", _spy_import)

    reg = ModelPatchRegistry(
        vendor="testv",
        package=fake_pkg,
        specs=(
            ModelPatchSpec(
                name="opt_a",
                target=".patches.opt_a:apply_opt_a",
                architectures=("DemoV2*",),
            ),
            ModelPatchSpec(
                name="never_matched",
                target=".patches.never_loaded:patch_never",
                architectures=("UnrelatedArch*",),
            ),
        ),
    )

    applied = reg.apply(_DummyModel())
    assert applied == ["opt_a"]
    assert calls == ["opt_a"]
    assert imported == [fake_mod_name]

    # Second call is idempotent: neither re-imports nor re-invokes.
    applied_again = reg.apply(_DummyModel())
    assert applied_again == []
    assert calls == ["opt_a"]
    assert imported == [fake_mod_name]


def test_patch_callable_can_optionally_accept_model_context():
    seen: list[ModelContext] = []
    reg = ModelPatchRegistry(
        vendor="ctxv",
        specs=(
            ModelPatchSpec(
                name="ctx_aware",
                target=lambda ctx: seen.append(ctx),
                model_types=("demo_v2",),
            ),
        ),
    )
    applied = reg.apply(_DummyModel())
    assert applied == ["ctx_aware"]
    assert len(seen) == 1
    assert seen[0].model_class == "DemoV2ForConditionalGeneration"


def test_env_precedence_vendor_over_global(monkeypatch):
    reg = ModelPatchRegistry(
        vendor="acme",
        specs=(
            ModelPatchSpec("p1", lambda: None, architectures=("Never*",)),
            ModelPatchSpec("p2", lambda: None, architectures=("Never*",)),
        ),
    )
    model = _DummyModel()

    monkeypatch.setenv(GLOBAL_MODE_ENV, "all")
    monkeypatch.delenv("SGLANG_FL_ACME_MODEL_PATCHES", raising=False)
    _, matched = reg.select(model)
    assert [s.name for s in matched] == ["p1", "p2"]

    # Vendor-specific env takes precedence over global env.
    monkeypatch.setenv("SGLANG_FL_ACME_MODEL_PATCHES", "p2")
    _, matched = reg.select(model)
    assert [s.name for s in matched] == ["p2"]

    monkeypatch.setenv("SGLANG_FL_ACME_MODEL_PATCHES", "none")
    _, matched = reg.select(model)
    assert matched == []


def test_duplicate_spec_name_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        ModelPatchRegistry(
            vendor="dup",
            specs=(
                ModelPatchSpec("same", lambda: None),
                ModelPatchSpec("same", lambda: None),
            ),
        )


def test_unknown_explicit_patch_name_raises(monkeypatch):
    reg = ModelPatchRegistry(
        vendor="check",
        specs=(ModelPatchSpec("only_one", lambda: None),),
    )
    monkeypatch.setenv("SGLANG_FL_CHECK_MODEL_PATCHES", "bogus")
    with pytest.raises(ValueError, match="bogus"):
        reg.select(_DummyModel())


def test_import_optional_vendor_module_helper(monkeypatch):
    from sglang_fl.utils import import_optional_vendor_module

    # Missing vendor returns None.
    assert import_optional_vendor_module("nonexistent_vendor_helper_xyz", "foo") is None

    # Present module in sys.modules returns it.
    pkg = "sglang_fl.dispatch.backends.vendor.helperv"
    mod = ModuleType(f"{pkg}.sub")
    monkeypatch.setitem(sys.modules, pkg, ModuleType(pkg))
    monkeypatch.setitem(sys.modules, f"{pkg}.sub", mod)
    assert import_optional_vendor_module("helperv", "sub") is mod

    # Transitive ModuleNotFoundError inside the module propagates.
    import importlib

    real_import = importlib.import_module

    def _boom(name, *a, **kw):
        if name == f"{pkg}.broken":
            raise ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", _boom)
    with pytest.raises(ModuleNotFoundError, match="missing_dep"):
        import_optional_vendor_module("helperv", "broken")
