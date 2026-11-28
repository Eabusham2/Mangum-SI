from pathlib import Path

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.basic_brain_factory import build_basic_brain_plan
from omni_core.config import OmniConfig
from omni_core.model import OmniDecoder
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


@pytest.fixture
def decoder(tmp_path: Path):
    from omni_core.mini_native_decoder import construct_mini_decoder

    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mini-decoder-fixture",
        shared_storage_pool_bytes=32 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        disk_reserve_bytes=GIB, execution_device="cpu")
    weights = NativeCorePager(tmp_path / "weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    working = WorkingAttentionPager(tmp_path / "context", resident_budget_bytes=MIB,
        scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    try:
        yield construct_mini_decoder(build_basic_brain_plan(OmniConfig.micro()), weights, working)
    finally:
        working.close()
        weights.close()
def test_actual_decoder_has_only_paged_mini_learned_owners(decoder):
    from omni_core.mini_native_decoder import mini_decoder_owners

    assert type(decoder) is OmniDecoder
    assert not tuple(decoder.parameters())
    owners = mini_decoder_owners(decoder)
    assert len(owners) == 32
    assert {item._name for item in owners} == {record.name for record in decoder.native_core_pager._owners.values()}
    with torch.no_grad():
        assert torch.equal(decoder.embedding(torch.tensor([0])), torch.zeros((1, 32)))
        out = decoder(torch.tensor([[3, 7, 19]]))
    assert out["logits"].shape == (1, 3, 261)
    assert bool(out["logits"].isfinite().all() and out["logits"].ne(0).any())
    assert out["action_logits"].shape == (1, 8)


def test_reuses_normal_seeded_sampling_and_context_cache(decoder):
    tokens = torch.tensor([[3, 7, 19]])
    with torch.no_grad(), acceleration_scope(False):
        stock, scores = decoder.generate(tokens, max_new_tokens=2, seed=431, use_cache=False)
    with torch.no_grad(), acceleration_scope(True):
        cached, cached_scores = decoder.generate(tokens, max_new_tokens=2, seed=431, use_cache=True)
    assert stock.shape == (1, 5)
    assert torch.equal(stock, cached)
    assert scores == pytest.approx(cached_scores, abs=2e-5)


def test_whole_input_workspace_does_not_borrow_the_primary_kv_budget(decoder):
    workspace = decoder._working_pager()
    workspace.resident_budget_bytes = 128
    workspace.configure_retained_kv_spill_only(True)
    with torch.no_grad(), acceleration_scope(False):
        with pytest.raises(NeuralStateResourcePause, match="reserved for retained KV"):
            decoder.encode_whole(torch.tensor([[3, 7, 19, 23, 29, 31, 37, 41]]))
    assert workspace.status()["bytesWritten"] == workspace.status()["spillBytes"] == 0


def test_actual_next_token_loss_publishes_embedding_and_gain_with_no_stale_cache(decoder):
    from omni_core.mini_native_decoder import mini_decoder_owners
    from omni_core.mini_native_linear import mini_owner_learning

    owners = mini_decoder_owners(decoder)
    by_name = {owner._name: owner for owner in owners}
    old_signature = decoder._generation_signature(None, learned_only=True)
    ids = torch.tensor([[9, 13, 23, 31]])
    with mini_owner_learning(decoder.native_core_pager, tuple((owner, 0) for owner in owners)) as updates:
        loss = decoder(ids, labels=ids)["loss"]
        assert loss.item() > 0
        loss.backward()
        for name in ("decoder.embedding.owner", "decoder.final_norm.scale_delta.owner"):
            index = owners.index(by_name[name])
            state = updates[index].training_state
            value = state.primary.l if hasattr(state, "primary") else state
            assert value.grad is not None and bool(value.grad.ne(0).any())
            with torch.no_grad():
                value.sub_(value.grad.sign() * .02)
            updates[index].publish()
    assert by_name["decoder.embedding.owner"].revision == by_name["decoder.final_norm.scale_delta.owner"].revision == 1
    assert decoder._generation_signature(None, learned_only=True) != old_signature


def test_full_decoder_checkpoint_reopens_learned_and_control_state(decoder, tmp_path):
    from omni_core.mini_decoder_checkpoint import load_mini_decoder, save_mini_decoder
    from omni_core.mini_native_decoder import mini_decoder_owners

    owners = mini_decoder_owners(decoder)
    norm = next(owner for owner in owners if owner._name == "decoder.final_norm.scale_delta.owner")
    with norm.update(pager=decoder.native_core_pager, expected_revision=0) as update:
        with torch.no_grad():
            update.training_state.add_(.125)
        update.publish()
    decoder.tool_route_head.training_steps.fill_(3)
    ids = torch.tensor([[9, 13, 23]])
    with torch.no_grad():
        expected = decoder(ids)["logits"]
    path = tmp_path / "mini-decoder.safetensors"
    save_mini_decoder(decoder, path)

    policy = decoder.native_core_pager.shared_resource_policy
    weights = NativeCorePager(tmp_path / "restored-weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    working = WorkingAttentionPager(tmp_path / "restored-context", resident_budget_bytes=MIB,
        scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    try:
        restored = load_mini_decoder(build_basic_brain_plan(OmniConfig.micro()), weights, working, path)
        with torch.no_grad():
            assert torch.equal(restored(ids)["logits"], expected)
        assert restored.tool_route_head.training_steps.item() == 3
        assert [item.revision for item in mini_decoder_owners(restored)] == [item.revision for item in owners]
    finally:
        working.close()
        weights.close()
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        last = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes((last[0] ^ 1,)))
    refused = NativeCorePager(tmp_path / "refused-weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    fresh_working = WorkingAttentionPager(tmp_path / "refused-context", resident_budget_bytes=MIB,
        scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    try:
        with pytest.raises(ValueError, match="integrity changed|controls changed"):
            load_mini_decoder(build_basic_brain_plan(OmniConfig.micro()), refused, fresh_working, path)
        assert not refused._owners
    finally:
        fresh_working.close()
        refused.close()
