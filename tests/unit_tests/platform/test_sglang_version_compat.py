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

"""Cross-platform compatibility checks for the SGLang 0.5.18 upgrade."""

import sys
from types import ModuleType

import pytest

# Import SGLang first, matching its real entry-point lifecycle. Importing the
# plugin platform module directly while ``sglang.__init__`` is still pending
# reverses the platform-discovery order and can create an artificial cycle.
pytest.importorskip("sglang")

from sglang_fl.platform import PlatformFL


def _platform(vendor: str, device_type: str):
    platform = PlatformFL.__new__(PlatformFL)
    platform._vendor_name = vendor
    platform._device_type = device_type
    return platform


def test_nvidia_uses_cuda_fused_op_fallback_key() -> None:
    assert _platform("nvidia", "cuda").get_dispatch_key_name() == "cuda"


def test_nvidia_uses_sglang_cuda_piecewise_backend(monkeypatch) -> None:
    module_name = "sglang.srt.compilation.cuda_piecewise_backend"
    fake_module = ModuleType(module_name)

    class FakeCUDAPiecewiseBackend:
        pass

    fake_module.CUDAPiecewiseBackend = FakeCUDAPiecewiseBackend
    monkeypatch.setitem(sys.modules, module_name, fake_module)

    platform = _platform("nvidia", "cuda")

    assert platform.capabilities.piecewise_graph is True
    assert platform.get_piecewise_backend_cls() is FakeCUDAPiecewiseBackend


@pytest.mark.parametrize(
    ("vendor", "device_type"),
    [("ascend", "npu"), ("mthreads", "musa")],
)
def test_non_nvidia_piecewise_backend_remains_unsupported(
    vendor: str, device_type: str
) -> None:
    platform = _platform(vendor, device_type)

    assert platform.capabilities.piecewise_graph is False
    # 0.5.23 returns None (in-tree default) instead of raising.
    assert platform.get_piecewise_backend_cls() is None


def test_ascend_uses_npu_fused_op_fallback_key() -> None:
    platform = _platform("ascend", "npu")

    assert platform.is_npu() is True
    assert platform.is_out_of_tree() is True
    assert platform.get_dispatch_key_name() == "npu"


def test_ascend_npugraph_uses_torchair_backend(monkeypatch) -> None:
    torchair = ModuleType("torchair")
    configs = ModuleType("torchair.configs")
    compiler_config = ModuleType("torchair.configs.compiler_config")
    ge = ModuleType("torchair.ge_concrete_graph")
    converter = ModuleType("torchair.ge_concrete_graph.ge_converter")
    experimental = ModuleType("torchair.ge_concrete_graph.ge_converter.experimental")
    hcom_patch = ModuleType(
        "torchair.ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce"
    )

    class CompilerConfig:
        def __init__(self):
            self.mode = None
            self.debug = ModuleType("debug")
            self.debug.run_eagerly = False

    calls = []
    compiler_config.CompilerConfig = CompilerConfig
    torchair.get_npu_backend = lambda *, compiler_config: (
        calls.append(compiler_config) or "npu-backend"
    )

    for module in (
        torchair,
        configs,
        compiler_config,
        ge,
        converter,
        experimental,
        hcom_patch,
    ):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    backend = _platform("ascend", "npu").get_compile_backend("npugraph_ex")

    assert backend == "npu-backend"
    assert len(calls) == 1
    assert calls[0].mode == "reduce-overhead"
    assert calls[0].debug.run_eagerly is True


def test_mthreads_uses_musa_fused_op_fallback_key() -> None:
    assert _platform("mthreads", "musa").get_dispatch_key_name() == "musa"


def test_pin_memory_signature_accepts_device() -> None:
    platform = _platform("nvidia", "cuda")
    assert platform.is_pin_memory_available() is True
    assert platform.is_pin_memory_available("cuda") is True
    assert platform.is_pin_memory_available("cpu") is False


@pytest.mark.parametrize(
    ("vendor", "device_type", "torch_backend"),
    [
        ("nvidia", "cuda", "nccl"),
        ("ascend", "npu", "hccl"),
        ("mthreads", "musa", "mccl"),
    ],
)
def test_flagcx_uses_vendor_backend_for_c10d_bootstrap(
    vendor: str, device_type: str, torch_backend: str
) -> None:
    from sglang_fl.distributed.communicator import CommunicatorFL

    platform = _platform(vendor, device_type)
    platform._dist_backend = "flagcx"

    assert platform.get_torch_distributed_backend_str() == torch_backend
    assert platform.get_communicator_class() is CommunicatorFL


def test_native_dist_backend_is_returned_unchanged() -> None:
    platform = _platform("nvidia", "cuda")
    platform._dist_backend = "nccl"

    assert platform.get_torch_distributed_backend_str() == "nccl"


@pytest.mark.parametrize("kind", ["mha", "mla", "dsa"])
def test_cuda_like_devices_use_in_tree_kv_pools(kind: str) -> None:
    # None selects SGLang's in-tree pool (0.5.23 get_kv_pool_cls contract).
    assert _platform("thead", "cuda").get_kv_pool_cls(kind=kind) is None


def test_ascend_swaps_in_npu_kv_pools(monkeypatch) -> None:
    module_name = "sglang.srt.hardware_backend.npu.memory_pool_npu"
    fake_module = ModuleType(module_name)

    class NPUMHATokenToKVPool:
        pass

    class NPUMLATokenToKVPool:
        pass

    fake_module.NPUMHATokenToKVPool = NPUMHATokenToKVPool
    fake_module.NPUMLATokenToKVPool = NPUMLATokenToKVPool
    monkeypatch.setitem(sys.modules, module_name, fake_module)

    platform = _platform("ascend", "npu")
    assert platform.get_kv_pool_cls(kind="mha") is NPUMHATokenToKVPool
    assert platform.get_kv_pool_cls(kind="mla") is NPUMLATokenToKVPool
    assert platform.get_kv_pool_cls(kind="dsa") is NPUMLATokenToKVPool


def test_thead_capabilities_with_native_and_flagcx_backends() -> None:
    platform = _platform("thead", "cuda")

    platform._dist_backend = "nccl"
    caps = platform.capabilities
    assert caps.graph_capture and caps.supports_triton and caps.supports_pynccl
    assert not caps.piecewise_graph and not caps.hicache_device_kernels

    # FlagCX replaces PyNccl on every group, so it must not be created.
    platform._dist_backend = "flagcx"
    assert platform.capabilities.supports_pynccl is False
    assert platform.capabilities.graph_capture is True


def test_ascend_does_not_declare_triton_or_pynccl() -> None:
    caps = _platform("ascend", "npu").capabilities
    assert caps.graph_capture is True
    assert not caps.supports_triton and not caps.supports_pynccl


@pytest.mark.parametrize(
    ("vendor", "device_type", "expected"),
    [
        ("thead", "cuda", True),
        ("nvidia", "cuda", True),
        ("ascend", "npu", True),
        ("mthreads", "musa", True),
        # MetaX exposes torch.cuda but reports is_cuda() False; keep 0.5.18 behaviour.
        ("metax", "cuda", False),
        ("kunlunxin", "cpu", False),
    ],
)
def test_mamba_cache_extra_buffer_follows_device_class(
    vendor: str, device_type: str, expected: bool
) -> None:
    # 0.5.23 asks the platform; the base answer is False and would reject every
    # hybrid linear-attention model (GLM-5.3 KDA, Qwen3.5 GDN) at arg validation.
    platform = _platform(vendor, device_type)
    assert platform.support_mamba_cache_extra_buffer() is expected


@pytest.mark.parametrize("algorithm", ["EAGLE", "eagle", "EAGLE3", "STANDALONE"])
def test_thead_accepts_the_eagle_family(algorithm: str) -> None:
    assert _platform("thead", "cuda").supports_speculative_algorithm(algorithm)


@pytest.mark.parametrize("algorithm", ["DFLASH", "NGRAM", "UNO"])
def test_thead_does_not_claim_unvalidated_algorithms(algorithm: str) -> None:
    assert not _platform("thead", "cuda").supports_speculative_algorithm(algorithm)


def test_other_vendors_do_not_claim_speculative_support() -> None:
    assert not _platform("nvidia", "cuda").supports_speculative_algorithm("EAGLE")


def test_thead_returns_eagle_draft_graph_runners() -> None:
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
        EAGLEDraftCudaGraphRunner,
    )
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
        EAGLEDraftExtendCudaGraphRunner,
    )

    plat = _platform("thead", "cuda")
    assert plat.get_speculative_graph_runner_cls("EAGLE", "draft_decode") is EAGLEDraftCudaGraphRunner
    assert plat.get_speculative_graph_runner_cls("EAGLE", "draft_extend") is EAGLEDraftExtendCudaGraphRunner
    assert plat.get_speculative_graph_runner_cls("EAGLE", "unknown") is None
    assert plat.get_speculative_graph_runner_cls("NGRAM", "draft_decode") is None
    assert _platform("nvidia", "cuda").get_speculative_graph_runner_cls("EAGLE", "draft_decode") is None


def test_torch_profiler_activity_methods() -> None:
    import torch

    plat = _platform("thead", "cuda")
    assert plat.get_torch_profiler_activity_str() == "CUDA"
    assert plat.get_torch_profiler_activity() == torch.profiler.ProfilerActivity.CUDA
    assert _platform("ascend", "npu").get_torch_profiler_activity_str() == "NPU"
