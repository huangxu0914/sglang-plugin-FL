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

"""T-Head PPU model-scoped patch declarations.

Uses the cross-vendor :class:`sglang_fl.dispatch.model_patch.ModelPatchRegistry`
driven by ``PlatformFL.post_load_model(model)``. Each patch is bound strictly
to explicit SGLang ``EntryClass`` model names (``type(model).__name__``), and
each target is a lazy ``"module:callable"`` string so patch modules are only
imported when a matching model is loaded.
"""

from __future__ import annotations

from sglang_fl.dispatch.model_patch import ModelPatchRegistry, ModelPatchSpec

MODE_ENV = "SGLANG_FL_THEAD_MODEL_PATCHES"

# SGLang EntryClass names for GLM-5.3 (target + EAGLE MTP NextN draft).
_GLM5_NEXT_MODELS = (
    "Glm5NextForConditionalGeneration",
    "Glm5NextForConditionalGenerationNextN",
)

REGISTRY = ModelPatchRegistry(
    vendor="thead",
    package=__package__,
    mode_env=MODE_ENV,
    specs=(
        ModelPatchSpec(
            name="w8a8_int8_gemm",
            target=".patches.w8a8_int8_gemm:patch_w8a8_int8_gemm",
            models=_GLM5_NEXT_MODELS,
        ),
        ModelPatchSpec(
            name="w8a8_int8_moe",
            target=".patches.w8a8_int8_moe:patch_w8a8_int8_moe",
            models=_GLM5_NEXT_MODELS,
        ),
        ModelPatchSpec(
            name="dsa_indexer_bypass",
            target=".patches.dsa_indexer_bypass:patch_dsa_indexer_bypass",
            models=_GLM5_NEXT_MODELS,
        ),
        ModelPatchSpec(
            name="dsa_indexer_int8",
            target=".patches.dsa_indexer_int8:patch_dsa_indexer_int8",
            models=_GLM5_NEXT_MODELS,
        ),
        ModelPatchSpec(
            name="flashmla_sparse",
            target=".patches.flashmla_sparse:patch_flashmla_sparse",
            models=_GLM5_NEXT_MODELS,
        ),
        ModelPatchSpec(
            name="mhc_deepgemm",
            target=".patches.mhc_deepgemm:patch_mhc_deepgemm",
            models=_GLM5_NEXT_MODELS,
        ),
        ModelPatchSpec(
            name="flagos_ops_coverage",
            target=".patches.flagos_ops_coverage:patch_flagos_ops_coverage",
            models=_GLM5_NEXT_MODELS,
        ),
    ),
)

apply_model_patches = REGISTRY.apply
select_model_patches = REGISTRY.select
reset_applied_model_patches = REGISTRY.reset
