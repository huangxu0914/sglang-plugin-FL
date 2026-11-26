# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The CUDA-compatible vendor TopK must run SGLang's own TopK.forward_cuda."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import torch

from sglang_fl.dispatch.backends.vendor.cuda.impl.topk import topk_cuda


def test_topk_cuda_delegates_to_forward_cuda_with_every_kwarg() -> None:
    hidden_states = torch.randn(3, 8)
    router_logits = torch.randn(3, 4)
    num_token_non_padded = torch.tensor([3])
    bias = torch.randn(4)
    partials = torch.randn(2, 3, 4)
    info = object()
    forward_cuda = Mock(return_value="topk-output")
    obj = SimpleNamespace(forward_cuda=forward_cuda)

    result = topk_cuda(
        obj,
        hidden_states,
        router_logits,
        num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=info,
        dynamic_expert_bias=bias,
        router_logits_partials=partials,
    )

    assert result == "topk-output"
    forward_cuda.assert_called_once_with(
        hidden_states,
        router_logits,
        num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=info,
        dynamic_expert_bias=bias,
        router_logits_partials=partials,
    )


def test_topk_cuda_does_not_bypass_forward_cuda_via_select_experts(
    monkeypatch,
) -> None:
    # select_experts skips routing-input resolution, output-format selection and
    # waterfill; the implementation must not reach for it directly.
    topk_module = ModuleType("sglang.srt.layers.moe.topk")
    topk_module.select_experts = Mock(side_effect=AssertionError("bypassed"))
    monkeypatch.setitem(sys.modules, topk_module.__name__, topk_module)

    obj = SimpleNamespace(forward_cuda=Mock(return_value="ok"))
    assert topk_cuda(obj, torch.randn(1, 2), torch.randn(1, 2)) == "ok"
    topk_module.select_experts.assert_not_called()
