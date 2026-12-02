"""Tiny query adapter checks; no model training, saved brain, or app startup."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import torch
from omni_core.basic_query_memory import fit, initial, adapt, pack, unpack, scope, commit_replay, metadata, restore
from omni_core.model import CausalSelfAttention, OmniDecoder


def test_query_memory_is_causal_saveable_and_leaves_kv_unchanged():
    generator = torch.Generator().manual_seed(81)
    key = torch.randn((1, 2, 41, 8), generator=generator)
    value = torch.randn((1, 2, 41, 8), generator=generator)
    original = key.clone(), value.clone()
    query = torch.randn((1, 2, 41, 8), generator=generator)
    durable = fit(initial(), key[..., :16, :], value[..., :16, :])
    assert durable is not None and durable != initial()
    assert unpack(pack(durable, "current-fence"), "current-fence") == durable
    assert unpack(pack(durable, "current-fence"), "different-fence") is None
    whole = adapt(query, key, value, 0, durable)
    chunked = torch.cat([adapt(query[..., start:end, :], key[..., :end, :], value[..., :end, :], start, durable)
                         for start, end in ((0, 11), (11, 28), (28, 41))], dim=-2)
    torch.testing.assert_close(whole, chunked)
    assert not torch.equal(whole[..., 16:, :], query[..., 16:, :])
    torch.testing.assert_close(adapt(query, key, value, 0, None)[..., :16, :], query[..., :16, :])
    assert torch.equal(key, original[0]) and torch.equal(value, original[1])


def test_actual_attention_uses_query_memory_and_replay_reopens_without_a_brain():
    class TinyPolicy:
        def reserve_ram(self, count, operation):
            assert count > 0 and operation
            return nullcontext()

    attention = object.__new__(CausalSelfAttention)
    torch.nn.Module.__init__(attention)
    attention.n_heads, attention.head_dim = 1, 8
    attention.query_chunk_tokens = attention.key_chunk_tokens = 16
    attention.dropout = 0.0
    attention.output = torch.nn.Identity()
    decoder = object.__new__(OmniDecoder)
    torch.nn.Module.__init__(decoder)
    block = torch.nn.Module()
    block.attention = attention
    decoder.blocks = torch.nn.ModuleList([block])
    device = TinyPolicy()
    stamp = {"revision": 1, "selectionSha256": "a" * 64}
    brain = SimpleNamespace(decoder=decoder, resource_policy=device, unlearningSourceFence=stamp)
    generator = torch.Generator().manual_seed(42)
    query, key, value = (torch.randn((1, 1, 20, 8), generator=generator) for _ in range(3))
    original = attention._attend(query, key, value)
    with scope(brain, replay=True) as replay:
        torch.testing.assert_close(attention._attend(query, key, value), original)
    commit_replay(brain, replay)
    saved = json.loads(json.dumps(metadata(brain)))["basic_query_memory"]
    reopened = SimpleNamespace(decoder=decoder, resource_policy=device, unlearningSourceFence=stamp)
    restore(reopened, saved)
    with scope(reopened):
        assert not torch.equal(attention._attend(query, key, value), original)
    reopened.unlearningSourceFence = {**stamp, "revision": 2}
    assert metadata(reopened) == {}
    torch.testing.assert_close(attention._attend(query, key, value), original)
