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

"""Cross-vendor model-scoped patch management for ``PlatformFL.post_load_model``.

Unlike ``load_plugin()`` (which runs unconditionally in every process before
the model is known and swallows exceptions), ``PlatformFL.post_load_model(model)``
runs strictly in model-worker processes immediately after ``load_model()`` and
before ``init_attention_backends()`` / graph capture, with fail-fast error
propagation.

This module provides the vendor-agnostic registry framework:

- :class:`ModelContext`: normalized, vendor-neutral view of a loaded
  ``torch.nn.Module`` (class name, HuggingFace ``architectures`` and
  ``model_type`` across root and nested ``text_config``, instantiated module
  class names, and quantization method class names).
- :class:`ModelPatchSpec`: declarative binding from model/feature rules to a
  patch callable or lazy ``"module:callable"`` target string (imported only
  when the rule matches the loaded model).
- :class:`ModelPatchRegistry`: per-vendor registry handling rule matching,
  environment variable overrides, idempotent application across target + draft
  models, structured logging, and fail-fast error propagation.

Environment overrides (checked in order):
  1. ``SGLANG_FL_<VENDOR>_MODEL_PATCHES`` (e.g. ``SGLANG_FL_THEAD_MODEL_PATCHES``)
  2. ``SGLANG_FL_MODEL_PATCHES``

Accepted values:
  - ``auto`` (default): apply only patches whose rule matches ``model``.
  - ``all``: apply every registered model patch regardless of model.
  - ``none`` / ``0`` / ``false`` / ``off``: skip all model patches.
  - comma-separated patch names: apply only the listed patches (unknown names
    raise ``ValueError``).
"""

from __future__ import annotations

import fnmatch
import importlib
import inspect
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Union

logger = logging.getLogger(__name__)

GLOBAL_MODE_ENV = "SGLANG_FL_MODEL_PATCHES"

PatchTarget = Union[str, Callable[..., Any]]


def _cfg_attr(cfg: Any, name: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _iter_configs(model: Any) -> tuple[Any, ...]:
    """Collect ``model.config`` and nested ``text_config`` (if any)."""
    configs = []
    seen: set[int] = set()
    root = getattr(model, "config", None)
    if root is not None:
        configs.append(root)
        seen.add(id(root))
        text_cfg = _cfg_attr(root, "text_config", None)
        if text_cfg is not None and id(text_cfg) not in seen:
            configs.append(text_cfg)
            seen.add(id(text_cfg))
    return tuple(configs)


@dataclass(frozen=True)
class ModelContext:
    """Vendor-neutral snapshot of a loaded model for patch rule matching."""

    model: Any
    model_class: str
    architectures: tuple[str, ...]
    model_types: tuple[str, ...]
    configs: tuple[Any, ...]
    module_classes: frozenset[str]
    quant_methods: frozenset[str]

    @classmethod
    def from_model(cls, model: Any) -> "ModelContext":
        """Inspect ``model`` once and build an immutable :class:`ModelContext`."""
        model_class = type(model).__name__
        configs = _iter_configs(model)

        arch_list: list[str] = []
        type_list: list[str] = []
        for cfg in configs:
            archs = _cfg_attr(cfg, "architectures", None)
            if isinstance(archs, (list, tuple)):
                for a in archs:
                    if a and str(a) not in arch_list:
                        arch_list.append(str(a))
            mt = _cfg_attr(cfg, "model_type", None)
            if mt and str(mt) not in type_list:
                type_list.append(str(mt))

        module_classes: set[str] = set()
        quant_methods: set[str] = set()
        modules_iter = model.modules() if hasattr(model, "modules") else ()
        for mod in modules_iter:
            module_classes.add(type(mod).__name__)
            qm = getattr(mod, "quant_method", None)
            if qm is not None:
                quant_methods.add(type(qm).__name__)

        return cls(
            model=model,
            model_class=model_class,
            architectures=tuple(arch_list),
            model_types=tuple(type_list),
            configs=configs,
            module_classes=frozenset(module_classes),
            quant_methods=frozenset(quant_methods),
        )

    def has_module(self, *names: str) -> bool:
        """True if any instantiated module class name matches ``names``."""
        return any(name in self.module_classes for name in names)

    def has_quant_method(self, *names: str) -> bool:
        """True if any module's ``quant_method`` class name matches ``names``."""
        return any(name in self.quant_methods for name in names)

    def matches_arch(self, *patterns: str) -> bool:
        """True if ``model_class`` or any HF architecture matches ``patterns``.

        Supports exact names as well as ``fnmatch`` globs (e.g. ``"Glm5Next*"``).
        """
        candidates = (self.model_class, *self.architectures)
        return any(
            fnmatch.fnmatchcase(cand, pat) for cand in candidates for pat in patterns
        )

    def matches_model_type(self, *types: str) -> bool:
        """True if any discovered ``model_type`` matches ``types``."""
        return any(mt in types for mt in self.model_types)

    def config_any(
        self,
        key: str,
        check: Callable[[Any], bool] = bool,
        default: Any = None,
    ) -> bool:
        """True if ``check(cfg.<key>)`` holds on root config or ``text_config``."""
        return any(check(_cfg_attr(cfg, key, default)) for cfg in self.configs)


@dataclass(frozen=True)
class ModelPatchSpec:
    """Declarative rule binding model/feature conditions to a patch target.

    Non-empty declarative filters are evaluated as follows:
      - ``architectures`` and ``model_types`` form a model-identity group (OR
        between them when both are provided, matching either architecture name
        or HF ``model_type``).
      - ``quant_methods``, ``module_classes``, and ``predicate`` are each
        AND-ed with the remaining non-empty conditions.
      - If no condition is set at all, the spec matches every model.

    ``target`` may be either a callable or a lazy ``"module_path:attr_name"``
    string (relative module paths such as ``".patches.foo:patch_foo"`` resolve
    against the owning :class:`ModelPatchRegistry`'s ``package``).
    """

    name: str
    target: PatchTarget
    architectures: tuple[str, ...] = ()
    model_types: tuple[str, ...] = ()
    quant_methods: tuple[str, ...] = ()
    module_classes: tuple[str, ...] = ()
    predicate: Optional[Callable[[ModelContext], bool]] = None

    def matches(self, ctx: ModelContext) -> bool:
        if self.architectures or self.model_types:
            identity_ok = (
                bool(self.architectures) and ctx.matches_arch(*self.architectures)
            ) or (
                bool(self.model_types) and ctx.matches_model_type(*self.model_types)
            )
            if not identity_ok:
                return False
        if self.quant_methods and not ctx.has_quant_method(*self.quant_methods):
            return False
        if self.module_classes and not ctx.has_module(*self.module_classes):
            return False
        if self.predicate is not None and not self.predicate(ctx):
            return False
        return True

    def resolve(self, package: Optional[str] = None) -> Callable[..., Any]:
        """Resolve ``target`` to a callable, importing lazily if it is a string."""
        if callable(self.target):
            return self.target
        if not isinstance(self.target, str) or ":" not in self.target:
            raise ValueError(
                f"ModelPatchSpec({self.name!r}) target must be a callable or "
                f"'module:attr' string, got {self.target!r}"
            )
        mod_path, attr_name = self.target.split(":", 1)
        if mod_path.startswith(".") and not package:
            raise ValueError(
                f"ModelPatchSpec({self.name!r}) uses relative target "
                f"{self.target!r} without a registry package"
            )
        mod = importlib.import_module(mod_path, package=package)
        fn = getattr(mod, attr_name)
        if not callable(fn):
            raise TypeError(
                f"ModelPatchSpec({self.name!r}) resolved {self.target!r} to "
                f"non-callable {type(fn).__name__}"
            )
        return fn


def _invoke_patch(fn: Callable[..., Any], ctx: ModelContext) -> None:
    """Call ``fn()`` or ``fn(ctx)`` depending on whether ``fn`` requires a positional arg.

    Functions whose positional parameters all have defaults (e.g.
    ``lambda n=name: ...``) are called with zero arguments so default-bound
    closures are not accidentally overwritten by ``ctx``.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        fn()
        return

    requires_ctx = any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        and p.default is inspect.Parameter.empty
        for p in sig.parameters.values()
    )
    if requires_ctx:
        fn(ctx)
    else:
        fn()


class ModelPatchRegistry:
    """Per-vendor registry of model-scoped patches for ``post_load_model``."""

    def __init__(
        self,
        vendor: str,
        *,
        package: Optional[str] = None,
        specs: Iterable[ModelPatchSpec] = (),
        mode_env: Optional[str] = None,
    ) -> None:
        self.vendor = vendor
        self.package = package
        self.mode_env = mode_env or f"SGLANG_FL_{vendor.upper()}_MODEL_PATCHES"
        self._specs: list[ModelPatchSpec] = []
        self._applied: set[str] = set()
        for spec in specs:
            self.register(spec)

    @property
    def specs(self) -> tuple[ModelPatchSpec, ...]:
        return tuple(self._specs)

    @property
    def applied(self) -> frozenset[str]:
        return frozenset(self._applied)

    def register(self, spec: ModelPatchSpec) -> ModelPatchSpec:
        if any(existing.name == spec.name for existing in self._specs):
            raise ValueError(
                f"Duplicate model patch spec {spec.name!r} for vendor {self.vendor!r}"
            )
        self._specs.append(spec)
        return spec

    def _parse_mode(self) -> tuple[str, Optional[set[str]]]:
        raw = os.environ.get(self.mode_env, "").strip()
        source_env = self.mode_env
        if not raw:
            raw = os.environ.get(GLOBAL_MODE_ENV, "auto").strip()
            source_env = GLOBAL_MODE_ENV
        lower = raw.lower()
        if lower in ("", "auto"):
            return "auto", None
        if lower == "all":
            return "all", None
        if lower in ("none", "0", "false", "off"):
            return "none", None
        selected = {item.strip() for item in raw.split(",") if item.strip()}
        known = {spec.name for spec in self._specs}
        unknown = selected - known
        if unknown:
            raise ValueError(
                f"Unknown patch name(s) in {source_env}={raw!r}: {sorted(unknown)}. "
                f"Valid names for vendor {self.vendor!r}: {sorted(known)}"
            )
        return "explicit", selected

    def select(self, model: Any) -> tuple[ModelContext, list[ModelPatchSpec]]:
        """Inspect ``model`` and return ``(context, matched_specs)`` without applying."""
        ctx = ModelContext.from_model(model)
        mode, explicit = self._parse_mode()
        if mode == "none":
            return ctx, []
        if mode == "all":
            return ctx, list(self._specs)
        if mode == "explicit":
            assert explicit is not None
            return ctx, [s for s in self._specs if s.name in explicit]
        return ctx, [s for s in self._specs if s.matches(ctx)]

    def apply(self, model: Any) -> list[str]:
        """Resolve and apply matching patches for ``model`` (idempotent, fail-fast).

        Returns the list of patch names newly applied by this invocation.
        """
        ctx, matched = self.select(model)
        matched_names = [s.name for s in matched]
        skipped_names = [s.name for s in self._specs if s.name not in matched_names]

        newly_applied: list[str] = []
        for spec in matched:
            if spec.name in self._applied:
                continue
            fn = spec.resolve(package=self.package)
            _invoke_patch(fn, ctx)
            self._applied.add(spec.name)
            newly_applied.append(spec.name)

        logger.info(
            "%s: post_load_model(%s, types=%s) matched=%s newly_applied=%s skipped=%s",
            self.vendor,
            ctx.model_class,
            list(ctx.model_types),
            matched_names,
            newly_applied,
            skipped_names,
        )
        return newly_applied

    def reset(self) -> None:
        """Clear applied-patch tracking (intended for unit tests)."""
        self._applied.clear()
