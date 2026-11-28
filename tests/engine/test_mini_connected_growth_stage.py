"""Actual isolated mounted growth boundary. Do not run during static-only work."""
from hashlib import sha256
import json

import pytest

from omni_core.mini_connected_growth import stage_mini_connected_regional_expert
from omni_core.mini_connected_learning import _mounted_graph
from tests.engine.test_mini_connected_chat_input import _load
from tests.engine.test_mini_connected_file_media import _load_no_spill
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import Worker


def test_connected_growth_stages_one_original_cohort_but_cannot_select_it(selected_minis):
    storage, policy, _, _, prior = selected_minis
    root = storage / "engine" / "brain.json"
    worker = Worker()
    try:
        brain = _load_no_spill(worker, storage, policy, prior[root])
        mount, hosts = _mounted_graph(brain)
        before = tuple(tuple((owner, owner._publication) for owner in host.owners()) for host in hosts)
        frontiers = tuple(region.decoder.expert_count for region in brain.decoder.regions)
        cue = brain.memory.vector_for_text("original selected tiny lesson")
        paused = False

        def stopped():
            return paused

        with pytest.raises(InterruptedError, match="stopped"):
            with stage_mini_connected_regional_expert(brain, "isolated-expert-probe", cue, cancelled=stopped) as stage:
                assert stage is not None
                assert stage.region_id == brain.decoder.regions[stage.region_index].identity.region_id
                assert stage.base_expert_count == frontiers[stage.region_index]
                assert len(stage.added_owner_ids) == 4 and stage.current_expert_count == stage.base_expert_count + 1
                source = hosts[stage.region_index]
                assert len(source.owners()) == len(before[stage.region_index]) + 4
                assert len(brain.decoder.experts) == sum(frontiers) + 1
                with pytest.raises(ValueError, match="unpublished regional expert"):
                    _mounted_graph(brain)
                with pytest.raises(ValueError, match="unpublished regional expert"):
                    mount.commit_checkpoint(worker, brain, "must-remain-original")
                paused = True
        assert not mount.retiring and brain.decoder.expert_count == sum(frontiers)
        assert tuple(tuple((owner, owner._publication) for owner in host.owners()) for host in hosts) == before
        assert tuple(region.decoder.expert_count for region in brain.decoder.regions) == frontiers
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in prior.items())
    finally:
        worker.shutdown({}, None)


def test_actual_completed_replay_selects_one_expert_after_a_cold_novelty_streak(selected_minis):
    storage, policy, _, _, previous = selected_minis
    root = storage / "engine" / "brain.json"
    worker = Worker()
    try:
        brain = _load(worker, storage, policy, previous[root], learning=True)
        counts = tuple(region.decoder.expert_count for region in brain.decoder.regions)

        def completed(brain, turn, text):
            # Make the tiny fixture exercise Standard's actual patience rule.
            brain.config.growth_patience = 2
            brain.config.growth_novelty_threshold = 0.0
            brain.config.online_steps = 1
            receipt, _, _ = brain._admit_connected_mini_text_input(text, turn, defer_slow_learning=True)
            result = rpc(worker, storage, "consolidate_chat_learning", jobId=receipt["slowJobId"], onlineLearning=True)
            assert result["processed"] and result["jobComplete"]
            return receipt["slowJobId"], result

        _, first = completed(brain, "joined-growth-1", "hi")
        assert first["expertGrew"] is False
        assert json.loads(root.read_bytes())["expertGrowth"]["noveltyStreak"] == 1
        rpc(worker, storage, "unload")
        brain = _load(worker, storage, policy, sha256(root.read_bytes()).hexdigest(), learning=True)
        job_id, second = completed(brain, "joined-growth-2", "bye")
        assert second["expertGrew"] is True
        wire = json.loads(root.read_bytes())["expertGrowth"]
        birth, = wire["births"]
        selected_region = birth["regionIndex"]
        assert birth["expertIndex"] == counts[selected_region] and wire["noveltyStreak"] == 0
        expected = tuple(count + (index == selected_region) for index, count in enumerate(counts))
        assert tuple(region.decoder.expert_count for region in brain.decoder.regions) == expected
        after, seal = brain.parameter_checksum(), sha256(root.read_bytes()).hexdigest()
        rpc(worker, storage, "unload")
        brain = _load(worker, storage, policy, seal, learning=True)
        assert tuple(region.decoder.expert_count for region in brain.decoder.regions) == expected
        assert brain.parameter_checksum() == after
        retry = rpc(worker, storage, "consolidate_chat_learning", jobId=job_id, onlineLearning=True)
        assert retry["idempotent"] and not retry["processed"]
        assert sha256(root.read_bytes()).hexdigest() == seal
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in previous.items() if path != root)
    finally:
        worker.shutdown({}, None)
