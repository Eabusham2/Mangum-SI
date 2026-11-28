from contextlib import ExitStack
from hashlib import sha256
import json

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.mini_substrate import mini_substrate_owners
from omni_core.mini_substrate_checkpoint import encode_mini_memory_topology
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB
from omni_core.working_attention_paging import WorkingAttentionPager
from tests.engine.test_mini_connected_sources import _raw_sha, parents, policy


@pytest.fixture
def connected(tmp_path, parents, policy):
    from omni_core import mini_connected_decoder as loader

    stage = tmp_path / "sealed-source"
    architecture = stage_mini_connected_sources(stage, "combined-mini-memory", tuple(row[0] for row in parents), policy=policy)
    with ExitStack() as lifetime:
        weights = NativeCorePager(tmp_path / "link-cache", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
            resource_policy=policy, reserve_disk=policy.require_disk)
        lifetime.callback(weights.close)
        working = WorkingAttentionPager(tmp_path / "activity", resident_budget_bytes=MIB, scratch_budget_bytes=MIB,
            device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
        lifetime.callback(working.close)
        links = construct_mini_connected_links(stage, architecture, weights)
        decoder = loader.load_mini_connected_decoder(stage, architecture, links, working, tmp_path / "private-region-cache")
        lifetime.callback(decoder.close)
        yield decoder, architecture, loader.require_mini_connected_hosts(decoder, links, architecture), stage


def _memory_seal(memory):
    return (encode_mini_memory_topology(memory),
        tuple((name, owner._publication.revision, owner._publication.digests)
            for name, owner in mini_substrate_owners(memory)),
        memory._last_recall_audit, getattr(memory, "_last_recall_rounds", None))


def test_combined_mini_recall_preserves_both_qualified_native_memories(connected, parents):
    decoder, _, hosts, _ = connected
    combined = decoder.mini_memory
    assert decoder.widths == (32, 48)
    assert combined.dimensions == 128
    slot_counts = [region.config.working_memory_slots for region in decoder.regions]
    independent = [
        host.memory.recall_vector(parent[3], workspace_slots=slots, record_activity=False)
        for host, parent, slots in zip(hosts, parents, slot_counts, strict=True)
    ]
    before = [_memory_seal(host.memory) for host in hosts]
    assert list(combined.iter_memories()) == [("mini-region-0", hosts[0].memory), ("mini-region-1", hosts[1].memory)]
    expected_owners = [(f"mini-region-{i}/{name}", owner) for i, host in enumerate(hosts)
        for name, owner in mini_substrate_owners(host.memory)]
    assert list(combined.iter_factor_owners()) == expected_owners
    assert len({name for name, _ in expected_owners}) == len(expected_owners)
    assert torch.equal(combined.vector_for_text("owl"), torch.cat([host.memory.vector_for_text("owl") for host in hosts]))
    with acceleration_scope(False):
        signal, hits = combined.recall_vector(torch.cat([parent[3] for parent in parents]))
        assert torch.equal(signal, torch.cat([value for value, _ in independent]))
        assert {hit["assembly_id"] for hit in hits} == {f"mini-region-{i}/{parent[4]}" for i, parent in enumerate(parents)}
        assert all(identifier.startswith(hit["regionId"] + "/") for hit in hits for identifier in hit["concept_ids"])
        assert torch.equal(decoder.regions[0]._recall(parents[0][3]), independent[0][0])
        assert torch.equal(decoder.regions[1]._recall(parents[1][3]), independent[1][0])
    assert [_memory_seal(host.memory) for host in hosts] == before
    with pytest.raises(ValueError, match="read-only"):
        combined.recall_vector(torch.cat([parent[3] for parent in parents]), record_activity=True)


def test_committed_mini_observation_changes_only_its_selected_region_once(connected, parents, policy, tmp_path):
    from omni_core.mini_adaptive_application import mini_born_plan
    from omni_core.mini_native_host_checkpoint import load_mini_host, save_mini_host

    decoder, architecture, hosts, stage = connected
    combined = decoder.mini_memory
    before = [_memory_seal(host.memory) for host in hosts]
    activity = torch.arange(48, dtype=torch.float32) / 48
    with acceleration_scope(False):
        observed = combined.observe_region("mini-region-1", activity, event_key="owned-observation", importance=.7)
    assert observed["eventKey"] == "owned-observation"
    assert observed["assembly_id"].startswith("mini-region-1/")
    local = observed["assembly_id"].split("/", 1)[1]
    assert hosts[1].memory.assembly_by_id[local]["rehearsals"] == 1
    assert hosts[1].memory.assembly_by_id[local]["kind"] == "connected-experience"
    assert local not in hosts[0].memory.assembly_by_id
    after = [_memory_seal(host.memory) for host in hosts]
    assert after[0] == before[0] and after[1] != before[1]
    with pytest.raises(ValueError, match="already committed"):
        combined.observe_region("mini-region-1", activity, event_key="owned-observation")
    assert [_memory_seal(host.memory) for host in hosts] == after
    for ownership, parent in zip(architecture["regions"], parents, strict=True):
        for source in (stage / ownership["path"], parent[0]["enginePath"]):
            assert _raw_sha(source / "brain.json") == parent[0]["rootSha256"]
            assert _raw_sha(source / "state" / ownership["roles"]["core"]["path"]) == ownership["roles"]["core"]["sha256"]

    # This is a standalone exact native regional artifact, not publication
    # of a whole connected application checkpoint or replacement of a parent.
    target = tmp_path / "regional-after-observation.safetensors"
    save_mini_host(hosts[1], target)
    weights = NativeCorePager(tmp_path / "reopened-region-weights", cpu_hot_bytes=MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    working = WorkingAttentionPager(tmp_path / "reopened-region-context", resident_budget_bytes=MIB, scratch_budget_bytes=MIB,
        device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    try:
        reopened = load_mini_host(mini_born_plan(decoder.regions[1].config), weights, working, target)
        try:
            assert reopened.memory.assembly_by_id[local]["rehearsals"] == 1
            assert _memory_seal(reopened.memory)[:2] == after[1][:2]
        finally:
            reopened.close()
    finally:
        working.close()
        weights.close()


def test_aborted_mini_regional_operation_restores_exact_native_topology(connected, parents):
    _, _, hosts, _ = connected
    memory = hosts[1].memory
    before = _memory_seal(memory)
    with pytest.raises(InterruptedError, match="before regional publication"):
        with memory.learning():
            memory.recall_vector(parents[1][3], record_activity=True)
            memory.learn_vector(parents[1][3], fingerprint="aborted-event", kind="connected-experience", source="fixture")
            assert memory.state_revision > json.loads(before[0])["state_revision"]
            raise InterruptedError("fixture interrupted before regional publication")
    after = _memory_seal(memory)
    assert json.loads(after[0])["node_revision"] == json.loads(before[0])["node_revision"]
    assert after == before


def test_connected_preview_reads_only_the_qualified_original_concept_uncertainty(connected):
    decoder, _, hosts, _ = connected
    combined = decoder.mini_memory
    before = [_memory_seal(host.memory) for host in hosts]

    assert combined.extract_concepts("Owl reads OwL") == [
        "owl", "reads", "owl::reads", "reads::owl", "owl::reads::owl",
    ]
    left_id = sha256(b"semantic:left-mini").hexdigest()[:24]
    shared_id = sha256(b"semantic:small").hexdigest()[:24]
    assert left_id in hosts[0].memory.concepts and left_id not in hosts[1].memory.concepts
    view = combined.concepts
    assert len(view) == len(hosts[0].memory.concepts) + len(hosts[1].memory.concepts)
    assert set(view) == {f"mini-region-{i}/{key}" for i, host in enumerate(hosts) for key in host.memory.concepts}
    for i, host in enumerate(hosts):
        assert view[f"mini-region-{i}/{shared_id}"]["uncertainty"] == host.memory.concepts[shared_id]["uncertainty"]
    left = view[f"mini-region-0/{left_id}"]
    assert left["uncertainty"] == hosts[0].memory.concepts[left_id]["uncertainty"]
    with pytest.raises(TypeError):
        left["uncertainty"] = 0
    assert left_id not in view and f"mini-region-1/{left_id}" not in view
    with pytest.raises(KeyError):
        view["mini-region-9/" + shared_id]
    assert [_memory_seal(host.memory) for host in hosts] == before


def test_joined_recall_audit_is_fresh_qualified_and_detached_without_touching_native_audits(connected, parents):
    decoder, _, hosts, _ = connected
    combined = decoder.mini_memory
    cues = [parent[3] for parent in parents]
    for host, cue, region in zip(hosts, cues, decoder.regions, strict=True):
        host.memory.recall_vector(cue, workspace_slots=region.config.working_memory_slots, record_activity=False)
    audits = [host.memory._last_recall_audit for host in hosts]
    before = [_memory_seal(host.memory) for host in hosts]
    expected = {f"mini-region-{i}/{key}": score for i, audit in enumerate(audits)
                for key, score in audit["activationByAssembly"].items()}
    assert expected

    combined.recall_vector(torch.cat(cues))
    reported = dict(combined._last_recall_audit)  # As in AdaptiveBrain.chat.
    assert reported["activationByAssembly"] == expected
    assert reported["activationCount"] == len(expected)
    assert reported["settledRounds"] == max(audit["settledRounds"] for audit in audits)
    assert reported["inhibitorySignals"] == sum(audit["inhibitorySignals"] for audit in audits)
    assert reported["exactTernaryContribution"] is False
    reported["activationByAssembly"].clear()
    assert combined._last_recall_audit["activationByAssembly"] == expected

    combined.recall_region("mini-region-0", cues[0])
    assert combined._last_recall_audit["activationByAssembly"] == expected
    _, empty = combined.recall_vector(torch.zeros(combined.dimensions))
    assert not empty
    assert combined._last_recall_audit["activationCount"] == 0
    assert combined._last_recall_audit["activationByAssembly"] == {}
    assert [_memory_seal(host.memory) for host in hosts] == before
