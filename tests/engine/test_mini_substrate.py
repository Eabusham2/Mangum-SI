"""Real small associative operations, not a stored-text answering fixture."""
import copy
from contextlib import contextmanager

import pytest
import torch

from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


@pytest.fixture
def pager(tmp_path, monkeypatch):
    monkeypatch.setattr(ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _: GIB))
    policy = ResourcePolicy(tmp_path, ram_reserve_bytes=MIB, disk_reserve_bytes=GIB,
        shared_storage_pool_bytes=32 * MIB,
        shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"), execution_device="cpu")
    value = NativeCorePager(tmp_path / "pages", cpu_hot_bytes=0,
        resource_policy=policy, chunk_bytes=64)
    yield value
    value.close()
    with policy.shared_ledger._transaction() as db:
        assert db.execute("SELECT count(*) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0] == 0


def memory(pager, **kwargs):
    from omni_core.mini_substrate import construct_mini_substrate
    return construct_mini_substrate(pager, 32, seed=7, **kwargs)


def test_real_learn_and_recurrent_recall_survive_cold_native_pages(pager):
    from omni_core.mini_paged_owner import MiniPagedProjection
    from omni_core.mini_substrate import mini_substrate_owners
    value = memory(pager)
    learned = value.learn("amber fox follows comet", source_label="fixture")
    assert learned["assemblies_created"] == 1
    assert len(value.synapses) > 0
    assert all("source_text" not in record for record in value.assemblies)
    owners = mini_substrate_owners(value)
    assert owners and all(type(owner) is MiniPagedProjection for _, owner in owners)
    assert all(not tuple(owner.parameters()) for _, owner in owners)
    assert not tuple(value.module_root.parameters())
    before = value.assembly_vectors[learned["assembly_id"]].clone()
    pager.cool_to_budget(0)
    signal, recalled = value.recall_vector(value.vector_for_text("amber fox follows comet"))
    assert recalled[0]["assembly_id"] == learned["assembly_id"]
    assert signal.shape == (32,) and bool(torch.isfinite(signal).all())
    assert value._last_recall_audit["eligibleEdges"] > 0
    assert value._last_recall_audit["settledRounds"] > 0
    assert torch.equal(before, value.assembly_vectors[learned["assembly_id"]])


def test_factor_learning_changes_the_authoritative_row_without_retained_dense_shadow(pager):
    from omni_core.mini_substrate import mini_substrate_owners
    value = memory(pager)
    first = value.learn("amber fox follows comet")
    original = value.neuron_vectors[first["neuron_ids"][0]].clone()
    old = {name: owner.revision for name, owner in mini_substrate_owners(value)}
    value.learn("amber fox follows comet")
    updated = value.neuron_vectors[first["neuron_ids"][0]]
    assert not torch.equal(original, updated)
    assert any(owner.revision > old.get(name, -1) for name, owner in mini_substrate_owners(value))
    assert value._pending is None
    assert all(not isinstance(item, torch.Tensor) for item in value.neuron_vectors.__dict__.values())


def test_one_admitted_mini_birth_wave_reuses_pager_construction_without_changing_weights(pager, monkeypatch):
    from omni_core.acceleration import acceleration_scope
    from omni_core.mini_substrate import mini_substrate_owners

    reference, candidate = memory(pager, name="serial"), memory(pager, name="cohort")
    opened, scratch_admissions = [], []
    construct = pager.construction
    reserve_ram = pager.shared_resource_policy.reserve_ram

    @contextmanager
    def record_real_construction(*args, **kwargs):
        opened.append(len(pager._owners))
        with construct(*args, **kwargs):
            yield

    def record_real_admission(byte_count, operation, **kwargs):
        if operation == "Mini initialized stream admission":
            scratch_admissions.append((byte_count, bool(kwargs.get("_optional_coalesced"))))
        return reserve_ram(byte_count, operation, **kwargs)

    monkeypatch.setattr(pager, "construction", record_real_construction)
    monkeypatch.setattr(pager.shared_resource_policy, "reserve_ram", record_real_admission)
    cue = "amber fox follows comet"
    with acceleration_scope(False):
        reference.learn(cue)
    original = mini_substrate_owners(reference)
    assert len(opened) == len(original) > 2
    original_scratch = tuple(scratch_admissions)
    assert len(original_scratch) == len(original) and not any(optional for _, optional in original_scratch)
    opened.clear()
    scratch_admissions.clear()
    with acceleration_scope(True):
        candidate.learn(cue)
    actual = mini_substrate_owners(candidate)
    assert len(opened) == 1
    assert scratch_admissions == [(max(size for size, _ in original_scratch), True)]
    assert [(name.split(".", 1)[1], owner._publication) for name, owner in actual] == [
        (name.split(".", 1)[1], owner._publication) for name, owner in original]
    assert torch.equal(reference.generator.get_state(), candidate.generator.get_state())


def test_rejected_optional_birth_scratch_uses_original_per_row_admissions(pager, monkeypatch):
    from omni_core.acceleration import acceleration_scope
    from omni_core.mini_substrate import mini_substrate_owners
    from omni_core.offload import NeuralStateResourcePause

    value = memory(pager)
    reserve_ram = pager.shared_resource_policy.reserve_ram
    issued = []

    def refuse_only_coalesced(byte_count, operation, **kwargs):
        if operation == "Mini initialized stream admission":
            optional = bool(kwargs.get("_optional_coalesced"))
            issued.append(optional)
            if optional:
                raise NeuralStateResourcePause("fixture denies shared birth scratch", {"paused": True})
        return reserve_ram(byte_count, operation, **kwargs)

    monkeypatch.setattr(pager.shared_resource_policy, "reserve_ram", refuse_only_coalesced)
    with acceleration_scope(True):
        result = value.learn("amber fox follows comet")
    assert result["assemblies_created"] == 1
    assert issued == [True] + [False] * len(mini_substrate_owners(value))


def test_mini_birth_scratch_cannot_be_constructed_without_ram_custody(pager):
    from omni_core.mini_paged_owner import _MiniRowBirthWorkspace

    with pytest.raises(TypeError, match="issued RAM custody"):
        _MiniRowBirthWorkspace(pager, "memory", 128, None)


def test_later_mini_birth_failure_discards_the_entire_provisional_wave(pager, monkeypatch):
    from omni_core.acceleration import acceleration_scope
    from omni_core.mini_paged_owner import MiniPagedProjection
    from omni_core.mini_substrate import mini_substrate_owners

    value = memory(pager)
    real_copy = MiniPagedProjection._copy_stream
    seen = set()

    def fail_on_second_owner(owner, name, tensor, raw):
        seen.add(owner._name)
        real_copy(owner, name, tensor, raw)
        if len(seen) == 2:
            raise OSError("late Mini birth stream copy")

    monkeypatch.setattr(MiniPagedProjection, "_copy_stream", fail_on_second_owner)
    seed = value.generator.get_state().clone()
    with acceleration_scope(True), pytest.raises(OSError, match="late Mini birth"):
        value.learn("amber fox follows comet")
    assert len(seen) == 2
    assert not value.neurons and not value.synapses and not value.assemblies
    assert mini_substrate_owners(value) == ()
    assert pager.status()["registeredPackedOwners"] == 0
    assert not pager._owned_files
    assert torch.equal(value.generator.get_state(), seed)


def test_existing_owner_copy_failure_restores_graph_rows_and_provisional_births(pager, monkeypatch):
    from omni_core.mini_substrate import mini_substrate_owners
    value = memory(pager)
    learned = value.learn("amber fox follows comet")
    before_nodes = copy.deepcopy(dict(value.neurons))
    before_assemblies = copy.deepcopy(value.assemblies)
    before_edges = {key: dict(record) for key, record in value.synapses.items()}
    owners = mini_substrate_owners(value)
    before_rows = {key: vector.clone() for key, vector in value.neuron_vectors.items()}
    target = owners[0][1]
    real_copy = target._copy_stream

    def fail_after_copy(name, tensor, raw):
        real_copy(name, tensor, raw)
        if name == "_mini_fp32_masters":
            raise OSError("lost associative write acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(target, "_copy_stream", fail_after_copy)
        with pytest.raises(OSError, match="lost associative"):
            value.learn("amber fox follows comet. indigo whale navigates aurora")
    assert dict(value.neurons) == before_nodes
    assert value.assemblies == before_assemblies
    assert {key: dict(record) for key, record in value.synapses.items()} == before_edges
    assert mini_substrate_owners(value) == owners
    assert pager.status()["registeredPackedOwners"] == len(owners)
    assert all(torch.equal(vector, value.neuron_vectors[key]) for key, vector in before_rows.items())
    assert value.recall_vector(value.vector_for_text("amber fox follows comet"))[1][0]["assembly_id"] == learned["assembly_id"]


def test_corruption_is_detected_even_with_a_warm_recall_graph(pager):
    from omni_core.mini_substrate import mini_substrate_owners
    value = memory(pager)
    value.learn("amber fox follows comet")
    cue = value.vector_for_text("amber fox follows comet")
    value.recall_vector(cue)
    before_nodes = copy.deepcopy(dict(value.neurons))
    edge = next(owner for name, owner in mini_substrate_owners(value) if ".edges." in name)
    with torch.no_grad():
        edge._buffers["_mini_packed_weights"][0] ^= 1
    with pytest.raises(ValueError, match="integrity"):
        value.recall_vector(cue)
    assert dict(value.neurons) == before_nodes


def test_growth_denial_and_outer_exception_do_not_publish_any_memory(pager):
    value = memory(pager, growth_guard=lambda _: False)
    with pytest.raises(RuntimeError, match="reserve"):
        value.learn("amber fox follows comet")
    assert not value.neurons and not value.assemblies
    assert pager.status()["registeredPackedOwners"] == 0
    value.growth_guard = None
    with pytest.raises(InterruptedError):
        with value.learning():
            value.learn("amber fox follows comet")
            raise InterruptedError("cancelled enclosing operation")
    assert not value.neurons and not value.assemblies and not value.synapses
    assert pager.status()["registeredPackedOwners"] == 0


def test_enclosing_learning_read_matches_the_published_half_factors(pager):
    value = memory(pager)
    with value.learning():
        result = value.learn_vector(torch.arange(1., 33.), fingerprint="spectrum-1",
            kind="image", source="fixture")
        staged = value.assembly_vectors[result["assembly_id"]].clone()
    assert torch.equal(staged, value.assembly_vectors[result["assembly_id"]])


def test_contact_page_rewrites_do_not_reserve_duplicate_live_candidate_rows(pager, monkeypatch):
    from omni_core.mini_substrate import mini_substrate_owners

    value = memory(pager)
    policy = value.policy
    reserve = policy.reserve_ram
    row_grants = []

    def observe(amount, operation, **kwargs):
        lease = reserve(amount, operation, **kwargs)
        if operation == "Mini associative candidate row":
            row_grants.append(amount)
        return lease

    monkeypatch.setattr(policy, "reserve_ram", observe)
    cue = "amber fox follows comet"
    learned = value.learn(cue)
    owners = mini_substrate_owners(value)
    assert len(value.synapses) > 20
    # Each retained pending row has its own admission. Rewriting it uses a
    # separately admitted temporary row (at most one each for vectors/edges).
    assert len(owners) <= len(row_grants) <= len(owners) + 2
    assert value.recall_vector(value.vector_for_text(cue))[1][0]["assembly_id"] == learned["assembly_id"]


def test_local_contact_batches_preserve_serial_weights_and_fall_back_on_denial(pager, monkeypatch):
    from omni_core.mini_substrate import MiniNeuralSubstrate
    from omni_core.vsa import NeuralSubstrate

    admitted, narrow, serial = [], [], []
    def reject_new_admission_size(bytes_needed):
        narrow.append(bytes_needed)
        return bytes_needed in serial

    full = memory(pager, name="full", growth_guard=lambda size: admitted.append(size) or True)
    limited = memory(pager, name="limited", growth_guard=reject_new_admission_size)
    normal = memory(pager, name="serial", growth_guard=lambda size: serial.append(size) or True)
    cue = "amber fox follows comet"
    with monkeypatch.context() as baseline:
        baseline.setattr(MiniNeuralSubstrate, "_wire_local_structure", NeuralSubstrate._wire_local_structure)
        normal.learn(cue)
    full.learn(cue)
    limited.learn(cue)

    def contacts(source):
        return [(key, record["effective_weight"], record["uses"]) for key, record in source.synapses.items()]

    assert contacts(full) == contacts(limited) == contacts(normal)
    assert len(admitted) < len(serial)
    assert sum(admitted) == sum(serial)
    assert any(size not in serial for size in narrow)
    assert torch.equal(full.generator.get_state(), normal.generator.get_state())
    assert torch.equal(limited.generator.get_state(), normal.generator.get_state())


def test_raw_text_retention_is_rejected_also_for_positional_legacy_call(pager):
    value = memory(pager)
    with pytest.raises(ValueError, match="retain"):
        value.learn("amber fox follows comet", "knowledge", "conversation", "", True)
    assert not value.assemblies


def test_replacing_an_owned_vector_leaf_cannot_redirect_memory_reads(pager):
    from omni_core.mini_substrate import mini_substrate_owners
    value = memory(pager)
    value.learn("amber fox follows comet")
    names = list(value.neuron_vectors.rows.owners)
    first = value.neuron_vectors.rows.owners[names[0]]
    value.neuron_vectors.rows.owners[names[0]] = value.neuron_vectors.rows.owners[names[1]]
    with pytest.raises(RuntimeError, match="closure"):
        mini_substrate_owners(value)
    value.neuron_vectors.rows.owners[names[0]] = first


def test_statistical_field_learning_uses_factor_rows_across_sources(pager):
    value = memory(pager)
    first = value.learn_statistical("amber fox follows comet", source="document-a")
    second = value.learn_statistical("amber fox follows comet", source="document-b")
    assert first["assemblies_created"] == 1
    assert second["assemblies_created"] == 0
    assert first["assembly_id"] == second["assembly_id"]
    assert second["statistical_experiences"] == 2
    assert not second["raw_source_stored"]
    recalled = value.recall_vector(value.vector_for_text("amber fox follows comet"))[1]
    assert recalled[0]["assembly_id"] == first["assembly_id"]
    assert value.assemblies[0]["source_provenance"] == {"document-a": 1, "document-b": 1}


def test_contact_decay_changes_factor_authority_and_outer_rollback_restores_rng(pager):
    value = memory(pager)
    value.learn("amber fox follows comet")
    initial = {key: record["effective_weight"] for key, record in value.synapses.items()}
    with pytest.raises(InterruptedError):
        with value.learning():
            value.decay(.5)
            raise InterruptedError("cancelled consolidation")
    assert {key: record["effective_weight"] for key, record in value.synapses.items()} == initial
    rng_before = value.generator.get_state().clone()
    with pytest.raises(InterruptedError):
        with value.learning():
            value.decay(.5)
            raise InterruptedError("cancelled stochastic draw")
    assert torch.equal(rng_before, value.generator.get_state())
    value.decay(1.)
    assert all(record["effective_weight"] == 0 for record in value.synapses.values())
    assert all(record["activation"] == 0. for record in value.neurons.values())
    assert value._effective_recall_graph()[2] == 0


def test_metadata_records_exact_factor_layout_and_no_coefficient_shadow(pager):
    value = memory(pager)
    value.learn("amber fox follows comet")
    record = value.metadata()
    assert record["authoritative_memory"] == "native-paged-mini-littlebit-associative"
    assert record["canonicalPayloadBytes"] > 0
    assert record["meets030BpwTarget"] is False
    assert all("effective_weight" not in contact for contact in record["synapses"])
    assert all(owner["ranks"] == [1] and owner["rows"] == 1 for owner in record["owners"])


def test_caught_nested_failure_cannot_publish_an_incomplete_enclosing_operation(pager):
    value = memory(pager)
    with pytest.raises(RuntimeError, match="aborted"):
        with value.learning():
            value.learn("amber fox follows comet")
            value.growth_guard = lambda _: False
            with pytest.raises(RuntimeError, match="reserve"):
                value.learn("indigo whale navigates aurora")
    assert not value.neurons and not value.assemblies
    assert pager.status()["registeredPackedOwners"] == 0
