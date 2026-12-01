# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bring-up bypass of the DSA kpool indexer on PPU (off by default)."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("sglang")

from sglang_fl.dispatch.backends.vendor.thead.patches import dsa_indexer_bypass as bypass


class _Mode:
    def __init__(self, idle=False):
        self._idle = idle

    def is_idle(self):
        return self._idle


def _batch(seq_lens, idle=False):
    t = torch.tensor(seq_lens, dtype=torch.int32)
    return SimpleNamespace(
        forward_mode=_Mode(idle), seq_lens=t, seq_lens_cpu=t.clone()
    )


@pytest.fixture
def attn_backend(monkeypatch):
    metadata = object()
    backend = SimpleNamespace(get_indexer_metadata=Mock(return_value=metadata))
    module = ModuleType("sglang.srt.model_executor.forward_context")
    module.get_attn_backend = lambda: backend
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return backend, metadata


def _indexer(topk=2048):
    return SimpleNamespace(
        index_topk=topk,
        topk_output_width=topk + 3,
        _full_topk_for_short_sequence=Mock(return_value="trivial-topk"),
    )


def test_returns_the_trivial_topk_for_short_sequences(attn_backend) -> None:
    original = Mock(side_effect=AssertionError("real indexer must not run"))
    indexer = _indexer()
    x = torch.zeros(2, 8)

    out = bypass._indexer_bypass(
        original, indexer, x, None, None, _batch([5, 2048]), layer_id=3
    )

    assert out == "trivial-topk"
    original.assert_not_called()
    indexer._full_topk_for_short_sequence.assert_called_once()
    attn_backend[0].get_indexer_metadata.assert_called_once()


def test_refuses_batches_where_dense_attention_would_be_wrong(attn_backend) -> None:
    indexer = _indexer(topk=2048)
    with pytest.raises(RuntimeError, match="2049"):
        bypass._indexer_bypass(
            Mock(), indexer, torch.zeros(1, 8), None, None, _batch([2049]), layer_id=0
        )
    indexer._full_topk_for_short_sequence.assert_not_called()


def test_return_indices_false_returns_none(attn_backend) -> None:
    out = bypass._indexer_bypass(
        Mock(), _indexer(), torch.zeros(1, 8), None, None, _batch([4]), 0,
        return_indices=False,
    )
    assert out is None


def test_idle_batch_returns_padding_without_touching_metadata(attn_backend) -> None:
    out = bypass._indexer_bypass(
        Mock(), _indexer(), torch.zeros(3, 8), None, None, _batch([1], idle=True), 0
    )
    assert out.shape == (3, 2048 + 3) and bool((out == -1).all())
    attn_backend[0].get_indexer_metadata.assert_not_called()


@pytest.mark.parametrize("value,expected", [("1", True), ("true", True), ("0", False), ("", False)])
def test_enabled_only_by_the_env_var(monkeypatch, value, expected) -> None:
    monkeypatch.setenv(bypass.ENV, value)
    assert bypass._enabled() is expected


def test_not_registered_unless_enabled(monkeypatch) -> None:
    from sglang.srt.plugins import hook_registry

    registered = []
    monkeypatch.setattr(
        hook_registry.HookRegistry,
        "register",
        staticmethod(lambda *a: registered.append(a)),
    )
    monkeypatch.delenv(bypass.ENV, raising=False)
    bypass.patch_dsa_indexer_bypass()
    assert registered == []

    monkeypatch.setenv(bypass.ENV, "1")
    bypass.patch_dsa_indexer_bypass()
    assert len(registered) == 1 and registered[0][0].endswith("IndexerKPool.forward_native")
