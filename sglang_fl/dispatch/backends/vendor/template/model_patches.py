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

"""Template for vendor model-scoped patches (``PlatformFL.post_load_model``).

Copy this file into ``vendor/<your_vendor>/model_patches.py`` to register
patches that should only be applied for specific models or model features.
``PlatformFL.post_load_model(model)`` auto-discovers ``REGISTRY`` in each
worker process immediately after weights are loaded (before attention backend
init and graph capture), with fail-fast error propagation.

Use lazy ``".patches.<module>:<callable>"`` target strings so patch modules
are imported only when a loaded model matches the rule.
"""

from __future__ import annotations

from sglang_fl.dispatch.model_patch import (
    ModelContext,
    ModelPatchRegistry,
    ModelPatchSpec,
)


def _example_predicate(ctx: ModelContext) -> bool:
    return ctx.config_any("num_experts", lambda v: isinstance(v, int) and v > 1)


REGISTRY = ModelPatchRegistry(
    vendor="template",
    package=__package__,
    specs=(
        # ModelPatchSpec(
        #     name="my_model_opt",
        #     target=".patches.my_model_opt:patch_my_model_opt",
        #     architectures=("MyModelForCausalLM*",),
        #     model_types=("my_model",),
        # ),
        # ModelPatchSpec(
        #     name="my_moe_opt",
        #     target=".patches.my_moe_opt:patch_my_moe_opt",
        #     predicate=_example_predicate,
        # ),
    ),
)
