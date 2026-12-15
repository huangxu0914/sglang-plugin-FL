"""Tests for FlagGems 1D-tile CodeGenConfig patch on T-Head PPU."""

from dataclasses import dataclass
import sys
from types import ModuleType
from typing import Tuple

import pytest

from sglang_fl.dispatch.backends.vendor.thead.patches import flaggems_codegen as fc


@dataclass
class _FakeCodeGenConfig:
    max_tile_size: int
    max_grid_size: Tuple[int, int, int]
    max_num_warps_per_cta: int
    prefer_block_pointer: bool
    prefer_1d_tile: bool
    balance_grid: bool = False

    def __post_init__(self):
        if self.prefer_1d_tile:
            self.prefer_block_pointer = False


class _FakePointwiseDynamicFunction:
    def __init__(self, config):
        self.config = config
        self.overloads = {"3_True_False": object()}
        self._kernel_info_cache = {"3": object()}
        self._materialization_cache = {"3": object()}


def _install_fake_flaggems(monkeypatch, initial_configs):
    vendors = ModuleType("vendors")
    vendors.NVIDIA = "nvidia"
    vendors.THEAD = "thead"

    common_mod = ModuleType("flag_gems.runtime.common")
    common_mod.vendors = vendors

    ccu_mod = ModuleType("flag_gems.utils.codegen_config_utils")
    ccu_mod.CodeGenConfig = _FakeCodeGenConfig
    ccu_mod.CODEGEN_COFIGS = dict(initial_configs)

    pd_mod = ModuleType("flag_gems.utils.pointwise_dynamic")
    pd_mod.PointwiseDynamicFunction = _FakePointwiseDynamicFunction

    rt_mod = ModuleType("flag_gems.runtime")
    rt_mod.common = common_mod
    utils_mod = ModuleType("flag_gems.utils")
    utils_mod.codegen_config_utils = ccu_mod
    utils_mod.pointwise_dynamic = pd_mod
    root_mod = ModuleType("flag_gems")
    root_mod.runtime = rt_mod
    root_mod.utils = utils_mod

    for name, mod in {
        "flag_gems": root_mod,
        "flag_gems.runtime": rt_mod,
        "flag_gems.runtime.common": common_mod,
        "flag_gems.utils": utils_mod,
        "flag_gems.utils.codegen_config_utils": ccu_mod,
        "flag_gems.utils.pointwise_dynamic": pd_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    return vendors, ccu_mod


def test_registers_thead_1d_tile_and_rebinds_fallback_ops(monkeypatch):
    monkeypatch.delenv(fc._ENV_VAR, raising=False)
    nvidia_cfg = _FakeCodeGenConfig(512, (65536, 65536, 65536), 32, True, False)
    custom_cfg = _FakeCodeGenConfig(1024, (65536, 65536, 65536), 16, True, False)
    vendors, ccu = _install_fake_flaggems(monkeypatch, {"nvidia": nvidia_cfg})

    fallback_op = _FakePointwiseDynamicFunction(nvidia_cfg)
    custom_op = _FakePointwiseDynamicFunction(custom_cfg)

    rebound = fc.patch_flaggems_codegen()

    assert rebound == 1
    thead_cfg = ccu.CODEGEN_COFIGS[vendors.THEAD]
    assert thead_cfg.prefer_1d_tile is True
    assert thead_cfg.prefer_block_pointer is False
    assert thead_cfg.max_tile_size == 512
    assert thead_cfg.max_num_warps_per_cta == 32
    # NVIDIA config must remain untouched.
    assert nvidia_cfg.prefer_block_pointer is True
    assert nvidia_cfg.prefer_1d_tile is False
    # Fallback op is rebound and its stale caches cleared; custom op is untouched.
    assert fallback_op.config is thead_cfg
    assert fallback_op.overloads == {}
    assert fallback_op._kernel_info_cache == {}
    assert fallback_op._materialization_cache == {}
    assert custom_op.config is custom_cfg
    assert len(custom_op.overloads) == 1

    # Second call is idempotent.
    assert fc.patch_flaggems_codegen() == 0


@pytest.mark.parametrize("val", ["0", "false", "OFF", "no"])
def test_env_var_opt_out(monkeypatch, val):
    monkeypatch.setenv(fc._ENV_VAR, val)
    nvidia_cfg = _FakeCodeGenConfig(512, (65536, 65536, 65536), 32, True, False)
    vendors, ccu = _install_fake_flaggems(monkeypatch, {"nvidia": nvidia_cfg})
    op = _FakePointwiseDynamicFunction(nvidia_cfg)

    assert fc.patch_flaggems_codegen() == 0
    assert vendors.THEAD not in ccu.CODEGEN_COFIGS
    assert op.config is nvidia_cfg


def test_missing_flaggems_is_ignored(monkeypatch):
    monkeypatch.delenv(fc._ENV_VAR, raising=False)
    monkeypatch.setitem(sys.modules, "flag_gems", None)
    monkeypatch.setitem(sys.modules, "flag_gems.runtime.common", None)
    assert fc.patch_flaggems_codegen() == 0
