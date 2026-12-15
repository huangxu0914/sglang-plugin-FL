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

"""Apply worker-scoped T-Head PPU platform patches from ``PlatformFL.init_backend``.

SGLang invokes ``current_platform.init_backend()`` strictly inside model-worker
processes (when ``model_runner`` is imported, before model weight loading),
without swallowing exceptions. This makes ``init_backend()`` the right place
for PPU-wide platform compatibility patches:

- ``sgl_kernel_compat`` (``is_ppu``, NVTX env flags, ``flash_mla`` stubs)
- ``jit_cuda_arch`` (``sm_80a`` JIT target)
- ``graph_capture_status`` (torch stream-capture status on HGGC)
- ``flaggems_codegen`` (1D-tile ``CodeGenConfig`` to avoid per-shape recompiles)
- ``moe_flaggems`` (opt-in via ``SGLANG_FL_THEAD_MOE_FLAGGEMS=1``)
- ``W8A8Int8Config.apply_weight_name_mapper`` (needed during weight loading)

Benefits over ``load_plugin()`` / ``patch.py``:
- Non-worker processes (HTTP server, tokenizer, detokenizer) never import or
  apply PPU patches.
- Entry points that skip ``load_plugins()`` (e.g. ``sglang.bench_one_batch``)
  still receive the required PPU platform patches.
- Failures raise immediately instead of being masked until inference time.

Model-specific patches are declared in ``vendor/thead/model_patches.py`` and
applied later in ``PlatformFL.post_load_model(model)``.
"""

from .patches.flaggems_codegen import patch_flaggems_codegen
from .patches.graph_capture_status import patch_graph_capture_status
from .patches.jit_cuda_arch import patch_jit_cuda_arch
from .patches.moe_flaggems import patch_moe_flaggems
from .patches.sgl_kernel_compat import patch_sgl_kernel_compat
from .patches.w8a8_int8_gemm import patch_w8a8_int8_ignore_mapper

_platform_patches_applied = False


def apply_thead_platform_patches() -> None:
    """Apply PPU-wide platform patches once in a model-worker process."""
    global _platform_patches_applied
    if _platform_patches_applied:
        return
    _platform_patches_applied = True

    patch_sgl_kernel_compat()
    patch_jit_cuda_arch()
    patch_graph_capture_status()
    patch_flaggems_codegen()
    patch_moe_flaggems()
    patch_w8a8_int8_ignore_mapper()


apply_thead_platform_patches()
