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

"""Configure FlagGems pointwise_dynamic codegen to use 1D tiles on T-Head PPU.

FlagGems does not define a ``vendors.THEAD`` entry in ``CODEGEN_COFIGS``,
so ``get_codegen_config()`` falls back to ``vendors.NVIDIA``
(``prefer_block_pointer=True, prefer_1d_tile=False`` on Triton 3.x). With
block pointers enabled, ``pointwise_dynamic`` specializes every tensor stride
as ``tl.constexpr``; under variable-length batches (e.g. ``random_range_ratio=0``),
3D/4D ops such as ``copy_`` recompile a fresh Triton/HGBIN kernel for every
novel token count, causing ~250 ms CPU stalls per compile.

Setting ``prefer_1d_tile=True`` (which automatically sets
``prefer_block_pointer=False``) switches ``pointwise_dynamic`` to runtime
``int`` stride arguments, eliminating per-shape recompilation.

Because ``flag_gems.enable()`` runs earlier in ``load_plugin()``, existing
``PointwiseDynamicFunction`` instances have already captured the NVIDIA
fallback ``CodeGenConfig`` object. This patch registers a dedicated
``vendors.THEAD`` config in ``CODEGEN_COFIGS`` and rebinds any already-created
``PointwiseDynamicFunction`` instances that still reference the fallback
config (leaving ops with custom explicit configs untouched).

Opt-out: set ``SGLANG_FL_THEAD_FLAGGEMS_1D_TILE=0``.
"""

import gc
import logging
import os

logger = logging.getLogger(__name__)

_ENV_VAR = "SGLANG_FL_THEAD_FLAGGEMS_1D_TILE"
_FALSE_VALUES = {"0", "false", "no", "off"}


def _is_enabled() -> bool:
    return os.environ.get(_ENV_VAR, "1").strip().lower() not in _FALSE_VALUES


def patch_flaggems_codegen() -> int:
    """Register 1D-tile ``CodeGenConfig`` for ``vendors.THEAD`` and rebind ops.

    Returns the number of existing ``PointwiseDynamicFunction`` instances
    rebound to the new config (0 if skipped or FlagGems is unavailable).
    """
    if not _is_enabled():
        logger.info("thead: FlagGems 1D-tile codegen disabled via %s", _ENV_VAR)
        return 0

    try:
        from flag_gems.runtime.common import vendors
        from flag_gems.utils import codegen_config_utils as ccu
        from flag_gems.utils.pointwise_dynamic import PointwiseDynamicFunction
    except ImportError:
        return 0

    thead_vendor = getattr(vendors, "THEAD", None)
    if thead_vendor is None:
        return 0

    nvidia_cfg = ccu.CODEGEN_COFIGS.get(getattr(vendors, "NVIDIA", None))
    existing_thead = ccu.CODEGEN_COFIGS.get(thead_vendor)
    base_cfg = existing_thead or nvidia_cfg

    if (
        existing_thead is not None
        and existing_thead.prefer_1d_tile
        and not existing_thead.prefer_block_pointer
    ):
        thead_cfg = existing_thead
    else:
        thead_cfg = ccu.CodeGenConfig(
            max_tile_size=getattr(base_cfg, "max_tile_size", 512),
            max_grid_size=getattr(base_cfg, "max_grid_size", (65536, 65536, 65536)),
            max_num_warps_per_cta=getattr(base_cfg, "max_num_warps_per_cta", 32),
            prefer_block_pointer=False,
            prefer_1d_tile=True,
            balance_grid=getattr(base_cfg, "balance_grid", False),
        )
        ccu.CODEGEN_COFIGS[thead_vendor] = thead_cfg

    # Rebind any PointwiseDynamicFunction instances that captured the fallback
    # NVIDIA config (or a prior non-1D-tile THEAD config) before init_backend().
    old_cfg_ids = {
        id(cfg)
        for cfg in (nvidia_cfg, existing_thead)
        if cfg is not None and cfg is not thead_cfg
    }
    rebound = 0
    if old_cfg_ids:
        for obj in gc.get_objects():
            if issubclass(type(obj), PointwiseDynamicFunction) and (
                id(getattr(obj, "config", None)) in old_cfg_ids
            ):
                obj.config = thead_cfg
                for cache_attr in (
                    "overloads",
                    "_kernel_info_cache",
                    "_materialization_cache",
                ):
                    cache = getattr(obj, cache_attr, None)
                    if isinstance(cache, dict):
                        cache.clear()
                rebound += 1

    logger.info(
        "thead: FlagGems pointwise_dynamic CodeGenConfig set to prefer_1d_tile=True "
        "(rebound %d existing ops)",
        rebound,
    )
    return rebound
