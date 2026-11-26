from types import SimpleNamespace

import torch

import sglang_fl.dispatch.bridge.topk as bridge


def test_topk_bridge_forwards_kwargs_to_call_op(monkeypatch) -> None:
    obj = SimpleNamespace()
    hidden_states = torch.randn(3, 8)
    router_logits = torch.randn(3, 4)
    num_token_non_padded = torch.tensor([3])
    expert_info = object()
    expected = object()
    calls = []

    def fake_call_op(*args, **kwargs):
        calls.append((args, kwargs))
        return expected

    monkeypatch.setattr(bridge, "call_op", fake_call_op)

    result = bridge.topk_bridge(
        obj,
        hidden_states,
        router_logits,
        num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=expert_info,
    )

    assert result is expected
    args, kwargs = calls[0]
    assert args == ("topk", obj, hidden_states, router_logits)
    assert kwargs == {
        "num_token_non_padded": num_token_non_padded,
        "expert_location_dispatch_info": expert_info,
    }


def test_topk_bridge_forwards_new_kwargs_only_when_set(monkeypatch) -> None:
    obj = SimpleNamespace()
    hidden_states = torch.randn(3, 8)
    router_logits = torch.randn(3, 4)
    bias = torch.randn(4)
    partials = torch.randn(2, 3, 4)
    calls = []

    monkeypatch.setattr(
        bridge, "call_op", lambda *args, **kwargs: calls.append(kwargs) or "out"
    )

    bridge.topk_bridge(obj, hidden_states, router_logits)
    bridge.topk_bridge(
        obj,
        hidden_states,
        router_logits,
        dynamic_expert_bias=bias,
        router_logits_partials=partials,
    )

    # Unset: implementations that predate the kwargs must not see them.
    assert "dynamic_expert_bias" not in calls[0]
    assert "router_logits_partials" not in calls[0]
    assert calls[1]["dynamic_expert_bias"] is bias
    assert calls[1]["router_logits_partials"] is partials
