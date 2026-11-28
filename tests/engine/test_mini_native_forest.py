import pytest
import torch

from omni_core.basic_brain_factory import BASIC_ROOT_NAMES, build_basic_brain_plan
from omni_core.config import OmniConfig
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


def test_all_basic_module_roots_join_one_mini_owner_forest(tmp_path):
    from omni_core.mini_native_forest import construct_mini_forest

    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mini-forest-fixture",
        shared_storage_pool_bytes=64 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        disk_reserve_bytes=GIB, execution_device="cpu")
    weights = NativeCorePager(tmp_path / "weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    working = WorkingAttentionPager(tmp_path / "context", resident_budget_bytes=MIB,
        scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    plan = build_basic_brain_plan(OmniConfig.micro())
    forest = construct_mini_forest(plan, weights, working)
    try:
        assert tuple(forest._modules) == BASIC_ROOT_NAMES
        assert not tuple(forest.parameters())
        assert set(forest.owners()) == set(weights._owners)
        assert len(forest.owners()) == 116
        with torch.no_grad():
            tokens = torch.tensor([[9, 13, 23]])
            memory = forest.memory_bridge(torch.linspace(-.4, .4, 64).reshape(1, 64))
            image = forest.modalities.image.encode(torch.full((1, 3, 8, 8), .25))
            idea = forest.idea_adapter(memory + image)
            liquid, controls = forest.liquid(idea)
            routed, metrics = forest.router.route(liquid, learn=False, threshold_offset=controls["threshold_offset"].item())
            result = forest.decoder(tokens, memory_bias=routed)
        assert result["logits"].shape == (1, 3, 261)
        assert bool(result["logits"].isfinite().all() and result["logits"].ne(0).any())
        assert metrics["stdp_update"] == 0.0
    finally:
        forest.close()
    with pytest.raises(RuntimeError, match="closed"):
        forest.owners()


def test_whole_forest_checkpoint_restores_sparse_routes_and_learned_owners(tmp_path):
    from omni_core.mini_forest_checkpoint import load_mini_forest, save_mini_forest
    from omni_core.mini_native_forest import construct_mini_forest

    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mini-forest-resume-fixture",
        shared_storage_pool_bytes=64 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        disk_reserve_bytes=GIB, execution_device="cpu")

    def pagers(label):
        weights = NativeCorePager(tmp_path / (label + "-weights"), cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
            resource_policy=policy, reserve_disk=policy.require_disk)
        working = WorkingAttentionPager(tmp_path / (label + "-context"), resident_budget_bytes=MIB,
            scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
        return weights, working

    forest = construct_mini_forest(build_basic_brain_plan(OmniConfig.micro()), *pagers("saved"))
    ids, image = torch.tensor([[4, 7, 21]]), torch.full((1, 3, 8, 8), .25)
    path = tmp_path / "mini-forest.safetensors"
    try:
        tile = forest.router.synapses.allocate_block("r0_c0")
        with tile.learning(expected_revision=0) as update:
            with torch.no_grad():
                update.training_state.primary.l.fill_(.5)
            update.publish()
        with torch.no_grad():
            idea = forest.modalities.image.encode(image)
            routed, _ = forest.router.route(idea, learn=False)
            expected = forest.decoder(ids, memory_bias=routed)["logits"].clone()
            membrane = forest.router.population.membrane.clone()
        saved = {owner._name: owner.revision for owner in forest.owners()}
        save_mini_forest(forest, path)
    finally:
        forest.close()

    reopened = load_mini_forest(build_basic_brain_plan(OmniConfig.micro()), *pagers("restored"), path)
    try:
        assert torch.equal(reopened.router.population.membrane, membrane)
        assert {owner._name: owner.revision for owner in reopened.owners()} == saved
        assert saved["router.synapses.blocks.r0_c0"] == 1
        with torch.no_grad():
            assert torch.equal(reopened.modalities.image.encode(image), idea)
            assert torch.equal(reopened.decoder(ids, memory_bias=routed)["logits"], expected)
            assert bool(reopened.router.synapses(torch.ones(24)).ne(0).any())
    finally:
        reopened.close()
