from hashlib import sha256

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.activity_clock import ActivityClock
from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from omni_core.offload import MIB
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from tests.engine.test_mini_connected_sources import parents
from worker import RpcFault, Worker


def test_connected_worker_controller_uses_the_real_joined_cortex_without_learning(selected_minis):
    storage, policy, _, logits, roots = selected_minis
    original = roots[storage / "engine" / "brain.json"]
    plan = MiniConnectedLoadPlan(policy, original, cpu_hot_bytes=2 * MIB, resident_bytes=MIB,
        scratch_bytes=MIB, tile_bytes=MIB, page_tokens=2)
    worker = Worker()
    rng = torch.random.get_rng_state().clone()
    try:
        with admit_mini_connected_load(worker, storage, plan):
            rpc(worker, storage, "load")
        brain = worker.brains[storage.name]
        assert brain.modalities is brain.decoder.modalities
        assert brain.memory is brain.decoder.mini_memory
        assert brain.core_pager is brain.decoder.native_core_pager
        assert brain.working_attention_pager is brain.decoder.working_attention_pager
        assert brain.resource_policy is policy
        assert type(brain.activity_clock) is ActivityClock
        assert brain.counters["inference_count"] == 0 and brain._optimizer is None

        prompt = "small native graph left-mini"
        memories = tuple(memory for _, memory in brain.memory.iter_memories())
        revisions = tuple(memory.state_revision for memory in memories)
        with acceleration_scope(False), torch.no_grad():
            # Calculate the expected normal controller idea from the original
            # regional projections, not the aggregate controller under test.
            vector = brain.memory.vector_for_text(prompt)
            cue = torch.where(vector >= 0, 1.0, -1.0)
            recalled, _ = brain.memory.recall_vector(cue, workspace_slots=brain.config.working_memory_slots)
            expected = torch.cat([region.idea_adapter(torch.tanh(region.memory_bridge(part[None])))
                for region, part in zip(brain.decoder.regions, recalled.split((64, 64)), strict=True)], dim=-1)
            idea = brain._modality_idea(prompt)
            assert idea.shape == (1, 80) and torch.equal(idea, expected)
            assert torch.equal(brain.decoder(torch.tensor([[3, 7, 19]]))["logits"], logits)
            routed, receipt = brain.router.route(idea, steps=2)
            assert routed.shape == (1, 80)
            assert [row["regionId"] for row in receipt["regions"]] == ["mini-region-0", "mini-region-1"]
            state = torch.cat([region.liquid_state for region in brain.decoder.regions], dim=-1)
            actual_liquid, controls = brain.liquid(idea, state=state)
            original_liquids = [region.liquid(part, state=region.liquid_state)[0]
                for region, part in zip(brain.decoder.regions, idea.split((32, 48), dim=-1), strict=True)]
            assert torch.equal(actual_liquid, torch.cat(original_liquids, dim=-1))
            assert controls["retention"].shape == (1, 2)
            expected_cold = torch.cat([region.idea_adapter(torch.tanh(region.memory_bridge(
                memory.space.symbol("unprompted-imagination")[None])))
                for region, memory in zip(brain.decoder.regions, memories, strict=True)], dim=-1)
            assert torch.equal(brain._modality_idea(), expected_cold)
            tools = [{"id": "clock", "grant": "ask", "actions": ["read"],
                      "inputSchema": {"properties": {"zone": {"type": "string"}}}}]
            expected_tools = []
            for region, memory in zip(brain.decoder.regions, memories, strict=True):
                space = memory.space
                cue_id = space.symbol("tool-id:clock")
                schema_cue = space.bundle([space.bind(cue_id, space.symbol(name)) for name in
                                           ("tool-grant:ask", "tool-action:read", "tool-field:zone:string")])
                expected_tools.append(torch.tanh(region.memory_bridge(schema_cue[None])))
            assert torch.equal(brain._tool_schema_vector(tools), torch.cat(expected_tools, -1))
            assert brain._tool_schema_vector([]) is None
            with pytest.raises(ValueError, match="Connected Mini.*assembly"):
                brain._modality_idea(prompt, ["unqualified-assembly"])
            before = brain._mini_connected_cortex.temporal_activity()
            actual = brain._preview_chat_experience(prompt, cue, [])
            projected = torch.cat([torch.tanh(region.memory_bridge(part[None]))
                for region, part in zip(brain.decoder.regions, cue.split((64, 64)), strict=True)], -1)
            _, preview_controls = brain.liquid(projected, state=state)
            steps = max(2, round(float(preview_controls["ponder_scale"].mean())))
            threshold = tuple(float(item) for item in preview_controls["threshold_offset"][0])
            expected_preview, _ = brain.router.route(projected, steps=steps, threshold_offset=threshold)
            assert actual["preview"] and torch.equal(actual["idea"], expected_preview)
            assert {name.split("/")[0] for name in actual["concept_ids"]} == {"mini-region-0", "mini-region-1"}
            after = brain._mini_connected_cortex.temporal_activity()
            for left, right in zip(before, after, strict=True):
                for name in ("membrane", "spikeCount", "liquidState", "preTrace", "postTrace"):
                    assert torch.equal(left[name], right[name])

        tokens, history = brain._prompt_with_recent_context("é")
        assert tokens == [1, 259, 198, 172, 260]
        assert history == []
        brain._append_working_memory(idea)
        assert torch.equal(brain._working_memory_vector(), idea.tanh())
        assert torch.equal(brain._modality_idea(), idea.tanh().tanh())
        assert tuple(memory.state_revision for memory in memories) == revisions
        assert torch.equal(torch.random.get_rng_state(), rng)

        # Initializing these controls must not make the generic write paths
        # fall through to the wrong application checkpoint or public RPCs.
        with pytest.raises(ValueError, match="Connected Mini.*custody"):
            brain.save()
        with pytest.raises(ValueError, match="Connected Mini.*custody"):
            brain.update_config({"name": "not the selected graph"})
        with pytest.raises(RpcFault, match="Connected Mini.*mount"):
            rpc(worker, storage, "generate_modality")
        assert rpc(worker, storage, "unload")["unloaded"] is True
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in roots.items())
    finally:
        worker.shutdown({}, None)
