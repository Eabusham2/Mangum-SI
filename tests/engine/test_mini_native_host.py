import pytest
import torch

from omni_core.basic_brain_factory import build_basic_brain_plan
from omni_core.config import OmniConfig
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


@pytest.fixture
def mini_host(tmp_path):
    from omni_core.mini_native_host import construct_mini_host

    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mini-host-fixture",
        shared_storage_pool_bytes=64 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        disk_reserve_bytes=GIB, execution_device="cpu")
    weights = NativeCorePager(tmp_path / "weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    working = WorkingAttentionPager(tmp_path / "context", resident_budget_bytes=MIB,
        scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    host = construct_mini_host(build_basic_brain_plan(OmniConfig.micro()), weights, working)
    try:
        yield host, weights, policy
    finally:
        host.close()


def test_same_mini_host_learns_recalls_and_uses_its_actual_router_and_decoder(mini_host):
    host, weights, policy = mini_host
    message = "crimson fox studies a winter star"
    learned = host.memory.learn(message, source_label="host fixture")
    signal, matched = host.memory.recall_vector(host.memory.vector_for_text(message))
    assert matched[0]["assembly_id"] == learned["assembly_id"]
    assert host.memory.pager is weights and host.memory.policy is policy
    with torch.no_grad():
        idea = host.forest.idea_adapter(host.forest.memory_bridge(signal.view(1, -1)))
        state, controls = host.forest.liquid(idea)
        routed, metrics = host.forest.router.route(state, learn=True,
            threshold_offset=controls["threshold_offset"].item())
        scores = host.forest.decoder(torch.tensor([[4, 17, 29]]), memory_bias=routed)["logits"]
    assert set(host.owners()) == set(weights._owners)
    assert len(host.owners()) > 116
    assert scores.shape == (1, 3, 261) and bool(scores.isfinite().all())
    assert "stdp_update" in metrics


def test_existing_text_objectives_update_decoder_idea_and_liquid_in_one_step(mini_host):
    from omni_core.mini_experience_learning import train_mini_text_window

    host, _, _ = mini_host
    before = {owner._name: owner.revision for owner in host.owners()}
    sequence = torch.tensor([[1, 67, 71, 33, 2]])
    vector = host.memory.vector_for_text("bounded fast learning")
    public_rng = torch.random.get_rng_state().clone()
    metrics = train_mini_text_window(host, sequence, vector, seed=83)
    actual = {owner._name: owner.revision for owner in host.owners()}
    assert metrics["language_loss"] > 0 and metrics["idea_loss"] > 0
    assert metrics["workspace_loss"] > 0 and metrics["temporal_loss"] > 0
    for name in ("decoder.language_head", "memory_bridge", "idea_adapter.0", "liquid.cell.candidate"):
        assert actual[name] == before[name] + 1
    assert actual["modalities.imagination_selector"] == before["modalities.imagination_selector"]
    assert torch.equal(torch.random.get_rng_state(), public_rng)


def test_stop_after_all_factors_are_staged_preserves_the_host(mini_host):
    from omni_core.mini_experience_learning import train_mini_text_window

    host, weights, _ = mini_host
    sequence = torch.tensor([[1, 34, 57, 82, 2]])
    vector = host.memory.vector_for_text("cancel the entire learning window")
    seals = {owner._name: owner._publication for owner in host.owners()}
    version = weights.learning_revision
    checks = 0

    def stop():
        nonlocal checks
        checks += 1
        return checks >= 3

    with pytest.raises(InterruptedError, match="before publication"):
        train_mini_text_window(host, sequence, vector, seed=17, cancelled=stop)
    assert checks == 3
    assert weights.learning_revision == version
    assert {owner._name: owner._publication for owner in host.owners()} == seals


def test_whole_host_reopens_with_exact_active_memory_and_learned_owners(mini_host, tmp_path):
    from omni_core.mini_native_host_checkpoint import load_mini_host, save_mini_host

    host, _, policy = mini_host
    cue = "red fox maps a winter river"
    learned = host.memory.learn(cue, source_label="memory checkpoint test")
    key = host.memory.vector_for_text(cue)
    vector, hits = host.memory.recall_vector(key)
    with torch.no_grad():
        idea = host.forest.memory_bridge(vector.reshape(1, -1))
        expected = host.forest.decoder(torch.tensor([[8, 5, 21]]), memory_bias=idea)["logits"].clone()
    assert hits[0]["assembly_id"] == learned["assembly_id"]
    topology = host.memory.metadata()
    sealed = {owner._name: owner._publication for owner in host.owners()}
    path = tmp_path / "mini-host.safetensors"
    save_mini_host(host, path)

    restored_weights = NativeCorePager(tmp_path / "restored-weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    restored_working = WorkingAttentionPager(tmp_path / "restored-context", resident_budget_bytes=MIB,
        scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    restored = load_mini_host(build_basic_brain_plan(OmniConfig.micro()), restored_weights, restored_working, path)
    try:
        assert restored.memory.pager is restored_weights
        assert restored.memory.metadata() == topology
        assert {owner._name: owner._publication for owner in restored.owners()} == sealed
        actual, reopened_hits = restored.memory.recall_vector(restored.memory.vector_for_text(cue))
        assert reopened_hits[0]["assembly_id"] == hits[0]["assembly_id"]
        assert torch.equal(actual, vector)
        with torch.no_grad():
            idea = restored.forest.memory_bridge(actual.reshape(1, -1))
            assert torch.equal(restored.forest.decoder(torch.tensor([[8, 5, 21]]), memory_bias=idea)["logits"], expected)
    finally:
        restored.close()
