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

"""Provide the SGLang/flash_mla symbols that PPU builds expect.

PPU's sgl_kernel (``flash_attn.py``, ``flash_mla.py``) was built against
T-Head's patched SGLang and reads symbols upstream SGLang does not define:

- ``sglang.srt.utils.is_ppu``
- ``envs.SGLANG_PROFILE_NVTX`` / ``envs.SGLANG_PROFILE_NVTX_PRINT_SEQLEN``

In addition, SGLang 0.5.23's ``flash_mla_interface.py`` imports
``fused_norm_rope_attn_rope_cast`` (MegaAttention, added in a newer
``sgl-flash-mla`` wheel) at module level. PPU ships an older ``flash_mla``
without it, and EAGLE/MTP's ``eagle_worker_v2._capture_cuda_graphs`` imports
``flashmla_backend`` unconditionally just for an ``isinstance`` check even when
running with ``--attention-backend dsa``. Providing a stub that fails only if
actually called lets the import succeed.
"""

import importlib
import logging
from functools import lru_cache

logger = logging.getLogger(__name__)

_UTILS_MODULES = ("sglang.srt.utils.common", "sglang.srt.utils")
_ENV_BOOLS = ("SGLANG_PROFILE_NVTX", "SGLANG_PROFILE_NVTX_PRINT_SEQLEN")
_FLASH_MLA_OPTIONAL_SYMBOLS = ("fused_norm_rope_attn_rope_cast",)


@lru_cache(maxsize=1)
def is_ppu() -> bool:
    return True


def _patch_is_ppu() -> None:
    for name in _UTILS_MODULES:
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if not hasattr(mod, "is_ppu"):
            mod.is_ppu = is_ppu


def _patch_envs() -> None:
    try:
        from sglang.srt.environ import EnvBool, Envs
    except ImportError:
        return
    for name in _ENV_BOOLS:
        if hasattr(Envs, name):
            continue
        # Fields are plain class attributes named via __set_name__ when the
        # registry class is built; set the name directly for late additions.
        field = EnvBool(False)
        field.name = name
        setattr(Envs, name, field)


def _patch_flash_mla_compat() -> None:
    """Stub newer ``flash_mla`` symbols absent from the PPU vendor wheel."""
    try:
        flash_mla = importlib.import_module("flash_mla")
    except ImportError:
        return

    for name in _FLASH_MLA_OPTIONAL_SYMBOLS:
        if hasattr(flash_mla, name):
            continue

        def _missing(*args, _sym=name, **kwargs):
            raise NotImplementedError(
                f"flash_mla.{_sym} is not available in the PPU flash_mla wheel"
            )

        setattr(flash_mla, name, _missing)




def _patch_direct_register_custom_op() -> None:
    """Also bind ``CUDA`` dispatch key for SGLang custom ops on PPU.

    Upstream ``direct_register_custom_op`` registers only ``PrivateUse1``
    whenever ``current_platform.is_out_of_tree()`` is True, assuming OOT
    devices are PrivateUse1 backends. T-Head PPU uses CUDA tensors, so when
    torch profiler (or torch.compile) disables CustomOpWrapper's fast path and
    invokes ``torch.ops.sglang.*``, dispatch fails with ``NotImplementedError``
    on backend ``CUDA``. Wrapping ``direct_register_custom_op`` and
    ``torch.library.Library.impl`` (for ``sglang`` PrivateUse1 ops) ensures
    the ``CUDA`` dispatch key is always bound too.
    """
    try:
        from sglang.srt.utils import common as sgl_common
    except ImportError:
        return

    orig = getattr(sgl_common, "direct_register_custom_op", None)
    if orig is None or getattr(orig, "_thead_cuda_impl_wrapped", False):
        return

    def _wrapped(op_name, op_func, mutates_args, fake_impl=None, target_lib=None):
        orig(op_name, op_func, mutates_args, fake_impl=fake_impl, target_lib=target_lib)
        my_lib = target_lib or sgl_common.sglang_lib
        try:
            my_lib.impl(op_name, op_func, "CUDA")
        except Exception:
            pass

    _wrapped._thead_cuda_impl_wrapped = True
    sgl_common.direct_register_custom_op = _wrapped
    try:
        import sglang.srt.utils as sgl_utils

        if hasattr(sgl_utils, "direct_register_custom_op"):
            sgl_utils.direct_register_custom_op = _wrapped
    except ImportError:
        pass

def patch_sgl_kernel_compat() -> None:
    _patch_is_ppu()
    _patch_envs()
    _patch_flash_mla_compat()
    _patch_direct_register_custom_op()
    logger.info("thead: sglang compat symbols provided for PPU sgl_kernel")
