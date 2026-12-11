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

"""T-Head PPU model-scoped patch declarations (GLM-5.3 / W8A8 INT8 / DSA / mHC).

Uses the cross-vendor :class:`sglang_fl.dispatch.model_patch.ModelPatchRegistry`
driven by ``PlatformFL.post_load_model(model)``. Each patch target is a lazy
``"module:callable"`` string so patch modules are only imported when a loaded
model matches the spec.
"""

from __future__ import annotations

from sglang_fl.dispatch.model_patch import (
    ModelContext,
    ModelPatchRegistry,
    ModelPatchSpec,
)

MODE_ENV = "SGLANG_FL_THEAD_MODEL_PATCHES"

_MOE_COUNT_KEYS = (
    "n_routed_experts",
    "num_experts",
    "num_local_experts",
    "moe_num_experts",
)


def _has_dsa_kpool(ctx: ModelContext) -> bool:
    return (
        ctx.has_module("IndexerKPool")
        or ctx.config_any("index_kpool", lambda v: (v or 0) > 1)
        or ctx.config_any("index_n_heads", lambda v: (v or 0) > 0)
        or ctx.config_any("index_topk", lambda v: (v or 0) > 0)
    )


def _has_mhc(ctx: ModelContext) -> bool:
    return ctx.config_any("mhc", bool) or ctx.config_any(
        "hc_mult", lambda v: (v or 1) > 1
    )


def _has_moe(ctx: ModelContext) -> bool:
    return (
        ctx.has_quant_method("W8A8Int8MoEMethod")
        or any("FusedMoE" in name for name in ctx.module_classes)
        or any(
            ctx.config_any(k, lambda v: isinstance(v, int) and v > 1)
            for k in _MOE_COUNT_KEYS
        )
    )


REGISTRY = ModelPatchRegistry(
    vendor="thead",
    package=__package__,
    mode_env=MODE_ENV,
    specs=(
        ModelPatchSpec(
            name="w8a8_int8_gemm",
            target=".patches.w8a8_int8_gemm:patch_w8a8_int8_gemm",
            quant_methods=("W8A8Int8LinearMethod",),
        ),
        ModelPatchSpec(
            name="w8a8_int8_moe",
            target=".patches.w8a8_int8_moe:patch_w8a8_int8_moe",
            quant_methods=("W8A8Int8MoEMethod",),
        ),
        ModelPatchSpec(
            name="dsa_indexer_bypass",
            target=".patches.dsa_indexer_bypass:patch_dsa_indexer_bypass",
            predicate=_has_dsa_kpool,
        ),
        ModelPatchSpec(
            name="dsa_indexer_int8",
            target=".patches.dsa_indexer_int8:patch_dsa_indexer_int8",
            predicate=_has_dsa_kpool,
        ),
        ModelPatchSpec(
            name="flashmla_sparse",
            target=".patches.flashmla_sparse:patch_flashmla_sparse",
            predicate=_has_dsa_kpool,
        ),
        ModelPatchSpec(
            name="mhc_deepgemm",
            target=".patches.mhc_deepgemm:patch_mhc_deepgemm",
            predicate=_has_mhc,
        ),
        ModelPatchSpec(
            name="flagos_ops_coverage",
            target=".patches.flagos_ops_coverage:patch_flagos_ops_coverage",
            architectures=("Glm5Next*",),
            model_types=("glm5_next", "glm5_next_text"),
        ),
        ModelPatchSpec(
            name="moe_flaggems",
            target=".patches.moe_flaggems:patch_moe_flaggems",
            predicate=_has_moe,
        ),
    ),
)

apply_model_patches = REGISTRY.apply
select_model_patches = REGISTRY.select
reset_applied_model_patches = REGISTRY.reset
