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

Matching is strictly deterministic: each :class:`ModelPatchSpec` binds a patch
to an explicit whitelist of SGLang model class names (``type(model).__name__``,
the exact ``EntryClass`` registered in ``sglang.srt.models``). No heuristic
config or module-tree probing is performed.

- :class:`ModelPatchSpec`: binds ``name`` + lazy ``"module:callable"`` target
  (or callable) to explicit ``models: tuple[str, ...]``.
- :class:`ModelPatchRegistry`: per-vendor registry handling whitelist matching,
  environment variable overrides, lazy imports, idempotent application across
  target + draft models, structured logging, and fail-fast error propagation.

Environment overrides (checked in order):
  1. ``SGLANG_FL_<VENDOR>_MODEL_PATCHES`` (e.g. ``SGLANG_FL_THEAD_MODEL_PATCHES``)
  2. ``SGLANG_FL_MODEL_PATCHES``

Accepted values:
  - ``auto`` (default): apply only patches whose ``models`` list contains
    ``type(model).__name__``.
  - ``all``: apply every registered model patch regardless of model.
  - ``none`` / ``0`` / ``false`` / ``off``: skip all model patches.
  - comma-separated patch names: apply only the listed patches (unknown names
    raise ``ValueError``).
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Union

logger = logging.getLogger(__name__)

GLOBAL_MODE_ENV = "SGLANG_FL_MODEL_PATCHES"

PatchTarget = Union[str, Callable[..., Any]]


@dataclass(frozen=True)
class ModelPatchSpec:
    """Explicit binding from SGLang model class names to a patch target.

    ``models`` lists exact SGLang ``EntryClass`` names (``type(model).__name__``),
    e.g. ``("Glm5NextForConditionalGeneration",)``.

    ``target`` may be either a callable or a lazy ``"module_path:attr_name"``
    string (relative module paths such as ``".patches.foo:patch_foo"`` resolve
    against the owning :class:`ModelPatchRegistry`'s ``package``). The patch
    module is imported only when the spec matches the loaded model.
    """

    name: str
    target: PatchTarget
    models: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError(
                f"ModelPatchSpec({self.name!r}) must declare at least one "
                "explicit model class name in 'models'"
            )

    def matches(self, model_class: str) -> bool:
        return model_class in self.models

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


def _invoke_patch(fn: Callable[..., Any], model: Any) -> None:
    """Call ``fn(model)`` if ``fn`` requires a positional arg, else ``fn()``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        fn()
        return

    requires_model = any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        and p.default is inspect.Parameter.empty
        for p in sig.parameters.values()
    )
    if requires_model:
        fn(model)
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

    def select(self, model: Any) -> tuple[str, list[ModelPatchSpec]]:
        """Return ``(model_class, matched_specs)`` for ``model`` without applying."""
        model_class = type(model).__name__
        mode, explicit = self._parse_mode()
        if mode == "none":
            return model_class, []
        if mode == "all":
            return model_class, list(self._specs)
        if mode == "explicit":
            assert explicit is not None
            return model_class, [s for s in self._specs if s.name in explicit]
        return model_class, [s for s in self._specs if s.matches(model_class)]

    def apply(self, model: Any) -> list[str]:
        """Resolve and apply matching patches for ``model`` (idempotent, fail-fast).

        Returns the list of patch names newly applied by this invocation.
        """
        model_class, matched = self.select(model)
        matched_names = [s.name for s in matched]
        skipped_names = [s.name for s in self._specs if s.name not in matched_names]

        newly_applied: list[str] = []
        for spec in matched:
            if spec.name in self._applied:
                continue
            fn = spec.resolve(package=self.package)
            _invoke_patch(fn, model)
            self._applied.add(spec.name)
            newly_applied.append(spec.name)

        logger.info(
            "%s: post_load_model(%s) matched=%s newly_applied=%s skipped=%s",
            self.vendor,
            model_class,
            matched_names,
            newly_applied,
            skipped_names,
        )
        return newly_applied

    def reset(self) -> None:
        """Clear applied-patch tracking (intended for unit tests)."""
        self._applied.clear()
