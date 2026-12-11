# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the cross-vendor ModelPatchRegistry framework in dispatch.model_patch."""

import importlib
import sys
from types import ModuleType

import pytest
import torch.nn as nn

from sglang_fl.dispatch.model_patch import (
    GLOBAL_MODE_ENV,
    ModelPatchRegistry,
    ModelPatchSpec,
)


class _DemoModel(nn.Module):
    pass


_DemoModel.__name__ = "DemoV2ForConditionalGeneration"


class _OtherModel(nn.Module):
    pass


_OtherModel.__name__ = "LlamaForCausalLM"


def test_spec_requires_non_empty_models():
    with pytest.raises(ValueError, match="at least one explicit model class name"):
        ModelPatchSpec(name="empty", target=lambda: None, models=())


def test_exact_model_class_matching():
    spec = ModelPatchSpec(
        name="demo_opt",
        target=lambda: None,
        models=("DemoV2ForConditionalGeneration",),
    )
    assert spec.matches("DemoV2ForConditionalGeneration") is True
    assert spec.matches("DemoV2ForConditionalGenerationNextN") is False
    assert spec.matches("LlamaForCausalLM") is False


def test_lazy_target_imports_only_when_matched(monkeypatch):
    imported: list[str] = []
    calls: list[str] = []

    fake_pkg = "sglang_fl._test_lazy_vendor"
    fake_mod_name = f"{fake_pkg}.patches.opt_a"
    fake_mod = ModuleType(fake_mod_name)
    fake_mod.apply_opt_a = lambda: calls.append("opt_a")

    real_import = importlib.import_module

    def _spy_import(name, package=None):
        full = (
            importlib.util.resolve_name(name, package)
            if name.startswith(".")
            else name
        )
        imported.append(full)
        if full == fake_mod_name:
            return fake_mod
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", _spy_import)

    reg = ModelPatchRegistry(
        vendor="testv",
        package=fake_pkg,
        specs=(
            ModelPatchSpec(
                name="opt_a",
                target=".patches.opt_a:apply_opt_a",
                models=("DemoV2ForConditionalGeneration",),
            ),
            ModelPatchSpec(
                name="never_matched",
                target=".patches.never_loaded:patch_never",
                models=("UnrelatedForCausalLM",),
            ),
        ),
    )

    # Unlisted model: zero imports, zero calls.
    assert reg.apply(_OtherModel()) == []
    assert imported == []
    assert calls == []

    # Matching model: only opt_a is imported and executed.
    assert reg.apply(_DemoModel()) == ["opt_a"]
    assert calls == ["opt_a"]
    assert imported == [fake_mod_name]

    # Repeated call is idempotent: neither re-imports nor re-invokes.
    assert reg.apply(_DemoModel()) == []
    assert calls == ["opt_a"]
    assert imported == [fake_mod_name]


def test_patch_callable_can_optionally_accept_model():
    seen: list[nn.Module] = []
    reg = ModelPatchRegistry(
        vendor="modelv",
        specs=(
            ModelPatchSpec(
                name="model_aware",
                target=lambda model: seen.append(model),
                models=("DemoV2ForConditionalGeneration",),
            ),
        ),
    )
    model = _DemoModel()
    assert reg.apply(model) == ["model_aware"]
    assert seen == [model]


def test_env_precedence_vendor_over_global(monkeypatch):
    reg = ModelPatchRegistry(
        vendor="acme",
        specs=(
            ModelPatchSpec("p1", lambda: None, models=("NeverModel",)),
            ModelPatchSpec("p2", lambda: None, models=("NeverModel",)),
        ),
    )
    model = _DemoModel()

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
                ModelPatchSpec("same", lambda: None, models=("M1",)),
                ModelPatchSpec("same", lambda: None, models=("M2",)),
            ),
        )


def test_unknown_explicit_patch_name_raises(monkeypatch):
    reg = ModelPatchRegistry(
        vendor="check",
        specs=(ModelPatchSpec("only_one", lambda: None, models=("M1",)),),
    )
    monkeypatch.setenv("SGLANG_FL_CHECK_MODEL_PATCHES", "bogus")
    with pytest.raises(ValueError, match="bogus"):
        reg.select(_DemoModel())


def test_import_optional_vendor_module_helper(monkeypatch):
    from sglang_fl.utils import import_optional_vendor_module

    assert import_optional_vendor_module("nonexistent_vendor_helper_xyz", "foo") is None

    pkg = "sglang_fl.dispatch.backends.vendor.helperv"
    mod = ModuleType(f"{pkg}.sub")
    monkeypatch.setitem(sys.modules, pkg, ModuleType(pkg))
    monkeypatch.setitem(sys.modules, f"{pkg}.sub", mod)
    assert import_optional_vendor_module("helperv", "sub") is mod

    real_import = importlib.import_module

    def _boom(name, *a, **kw):
        if name == f"{pkg}.broken":
            raise ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", _boom)
    with pytest.raises(ModuleNotFoundError, match="missing_dep"):
        import_optional_vendor_module("helperv", "broken")
