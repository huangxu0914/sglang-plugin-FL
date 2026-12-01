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

"""T-Head PPU patches that must run before SGLang imports its layers.

Auto-imported by ``sglang_fl.activate_platform()`` (see
``_apply_vendor_early_patches``). Keep imports here free of ``sglang.srt``.
"""

import torch.library

from .import_guard import install_import_guards

install_import_guards()


def _install_sglang_cuda_custom_op_mirror() -> None:
    """Mirror ``sglang`` PrivateUse1 custom-op registrations onto ``CUDA``.

    SGLang's ``direct_register_custom_op`` binds only ``PrivateUse1`` whenever
    ``current_platform.is_out_of_tree()`` is True. On T-Head PPU, tensors use
    the ``CUDA`` dispatch key, so when torch profiler / torch.compile routes
    through ``torch.ops.sglang.*``, dispatch fails with NotImplementedError.
    Installing this early ensures ops registered at module import time also
    have a ``CUDA`` kernel.
    """
    orig_impl = torch.library.Library.impl
    if getattr(orig_impl, "_thead_cuda_mirror", False):
        return

    def _impl_with_cuda_mirror(self, op_name, fn, dispatch_key="", *args, **kwargs):
        res = orig_impl(self, op_name, fn, dispatch_key, *args, **kwargs)
        if dispatch_key == "PrivateUse1" and getattr(self, "ns", None) == "sglang":
            try:
                orig_impl(self, op_name, fn, "CUDA", *args, **kwargs)
            except Exception:
                pass
        return res

    _impl_with_cuda_mirror._thead_cuda_mirror = True
    torch.library.Library.impl = _impl_with_cuda_mirror


_install_sglang_cuda_custom_op_mirror()
