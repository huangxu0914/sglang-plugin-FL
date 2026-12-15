"""init_backend imports vendor/thead/register_platform, which applies platform patches.

Covers worker entry points (including sglang.bench_one_batch that skips
load_plugins()) while ensuring model-specific patches are NOT applied at
init_backend time.
"""

import importlib
import sys
from unittest.mock import Mock


def test_register_platform_applies_platform_patches_only(monkeypatch):
    pkg = "sglang_fl.dispatch.backends.vendor.thead"
    patches_pkg = f"{pkg}.patches"

    sgl_compat = importlib.import_module(f"{patches_pkg}.sgl_kernel_compat")
    jit_arch = importlib.import_module(f"{patches_pkg}.jit_cuda_arch")
    graph_status = importlib.import_module(f"{patches_pkg}.graph_capture_status")
    fg_codegen = importlib.import_module(f"{patches_pkg}.flaggems_codegen")
    moe_fg = importlib.import_module(f"{patches_pkg}.moe_flaggems")
    w8a8_gemm = importlib.import_module(f"{patches_pkg}.w8a8_int8_gemm")

    m_compat = Mock()
    m_jit = Mock()
    m_graph = Mock()
    m_fg_codegen = Mock()
    m_moe_fg = Mock()
    m_ignore = Mock()
    m_gemm = Mock()

    monkeypatch.setattr(sgl_compat, "patch_sgl_kernel_compat", m_compat)
    monkeypatch.setattr(jit_arch, "patch_jit_cuda_arch", m_jit)
    monkeypatch.setattr(graph_status, "patch_graph_capture_status", m_graph)
    monkeypatch.setattr(fg_codegen, "patch_flaggems_codegen", m_fg_codegen)
    monkeypatch.setattr(moe_fg, "patch_moe_flaggems", m_moe_fg)
    monkeypatch.setattr(w8a8_gemm, "patch_w8a8_int8_ignore_mapper", m_ignore)
    monkeypatch.setattr(w8a8_gemm, "patch_w8a8_int8_gemm", m_gemm)
    monkeypatch.delitem(sys.modules, f"{pkg}.register_platform", raising=False)

    module = importlib.import_module(f"{pkg}.register_platform")
    try:
        assert module._platform_patches_applied is True
        m_compat.assert_called_once_with()
        m_jit.assert_called_once_with()
        m_graph.assert_called_once_with()
        m_fg_codegen.assert_called_once_with()
        m_moe_fg.assert_called_once_with()
        m_ignore.assert_called_once_with()
        m_gemm.assert_not_called()
    finally:
        monkeypatch.delitem(sys.modules, f"{pkg}.register_platform", raising=False)
