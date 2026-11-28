"""Canonical memory topology restores only against native factor streams."""
import json
from types import SimpleNamespace

import pytest
import torch

from test_mini_substrate import pager
from omni_core.mini_checkpoint_context import _mini_checkpoint_scope
from omni_core.mini_substrate import construct_mini_substrate, mini_substrate_owners


def encoded(memory):
    from omni_core.mini_substrate_checkpoint import encode_mini_memory_topology
    with memory._operation, memory.pager._lock:
        return encode_mini_memory_topology(memory)


def test_canonical_topology_rejects_pending_and_requires_deferred_scope(pager):
    from omni_core.mini_substrate_checkpoint import prepare_mini_memory_restore
    memory = construct_mini_substrate(pager, 32)
    raw = encoded(memory)
    assert type(raw) is bytes
    with pytest.raises(RuntimeError, match="checkpoint"):
        prepare_mini_memory_restore(pager, raw, dimensions=32, seed=7)
    with memory.learning():
        with pytest.raises(RuntimeError, match="pending|learning"):
            encoded(memory)


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(dimensions=True),
    lambda d: d["vectorLocations"][0].__setitem__(1, 99),
    lambda d: d["assemblyAliases"].append(d["assemblyAliases"][0]),
    lambda d: d["synapses"][0].update(effective_weight=1),
    lambda d: d["synapses"][0].update(source_id="missing"),
    lambda d: d["owners"][0].update(columns=99),
    lambda d: d["owners"][0].update(dtype="float32"),
    lambda d: d["neurons"][0].update(activation=float("nan")),
    lambda d: d["neurons"][0].update(neuron_id="wrong-alias"),
    lambda d: d["synapses"][0].update(source_id=[]),
    lambda d: d["assemblies"][0].update(concept_ids=[]),
    lambda d: d["contactLocations"][0].__setitem__(2, 1),
    lambda d: d["vectorLocations"][0].__setitem__(2, True),
    lambda d: d.update(rngStateHex="00"),
    lambda d: d["attention"]["activeNeuronIds"].append("absent"),
    lambda d: d["owners"][0].update(revision=True),
    lambda d: d["owners"].pop(),
])
def test_malformed_topology_rejected_before_native_allocation(pager, mutation):
    from omni_core.mini_substrate_checkpoint import prepare_mini_memory_restore
    memory = construct_mini_substrate(pager, 32)
    memory.learn("amber fox follows comet")
    payload = json.loads(encoded(memory))
    for _, owner in reversed(mini_substrate_owners(memory)):
        pager.retire(owner)
    mutation(payload)
    raw = json.dumps(payload).encode()
    with _mini_checkpoint_scope(pager):
        with pytest.raises(ValueError):
            prepare_mini_memory_restore(pager, raw, dimensions=32, seed=7)
    assert not pager._owners


def test_native_stream_roundtrip_preserves_rng_aliases_metadata_and_learning(pager, tmp_path):
    from omni_core.bounded_tensor_io import BoundedTensorFile
    from omni_core.mini_decoder_checkpoint import _CHECKPOINT_KEY, _ModuleCheckpointSource, _save_module_checkpoint
    from omni_core.mini_substrate_checkpoint import prepare_mini_memory_restore, validate_mini_memory_restored
    memory = construct_mini_substrate(pager, 32)
    result = memory.learn_statistical("amber fox follows comet", source="fixture")
    memory.learn_statistical("amber fox follows comet", source="fixture-b")
    memory.recall_vector(memory.vector_for_text("amber fox"))
    topology = encoded(memory)
    before = {key: row.clone() for key, row in memory.neuron_vectors.items()}
    rng = memory.generator.get_state().clone()
    owners = tuple(owner for _, owner in mini_substrate_owners(memory))
    path = tmp_path / "memory.safetensors"
    _save_module_checkpoint(memory.module_root, owners, pager, path, format_name="test-memory", plan_hash="fixture")
    for owner in reversed(owners):
        pager.retire(owner)
    with pager._lock, _mini_checkpoint_scope(pager):
        restored = prepare_mini_memory_restore(pager, topology, dimensions=32, seed=7)
        assert all(owner._publication is None for _, owner in mini_substrate_owners(restored))
        source = _ModuleCheckpointSource(_CHECKPOINT_KEY, SimpleNamespace(record_sha256="fixture"), pager,
            BoundedTensorFile(path), format_name="test-memory")
        with pager.construction(from_checkpoint=True):
            source.install(restored.module_root, tuple(owner for _, owner in mini_substrate_owners(restored)))
        validate_mini_memory_restored(restored, topology)
        changed_revision = json.loads(topology)
        changed_revision["owners"][0]["revision"] += 1
        with pytest.raises(ValueError, match="revision"):
            validate_mini_memory_restored(restored, json.dumps(changed_revision).encode())
    assert encoded(restored) == topology
    assert torch.equal(restored.generator.get_state(), rng)
    assert all(torch.equal(row, restored.neuron_vectors[key]) for key, row in before.items())
    assert result["assembly_id"] in restored.assembly_vectors
    restored.learn_statistical("amber fox follows comet", source="fixture-c")
    assert restored.assemblies[0]["statistical_experiences"] == 3
    with pytest.raises(ValueError, match="revision|topology"):
        validate_mini_memory_restored(restored, topology)


def test_failed_deferred_owner_birth_cleans_its_exact_namespace(pager, monkeypatch):
    from omni_core import mini_substrate_checkpoint as checkpoint
    memory = construct_mini_substrate(pager, 32)
    memory.learn("amber fox follows comet")
    topology = encoded(memory)
    for _, owner in reversed(mini_substrate_owners(memory)):
        pager.retire(owner)
    unrelated = construct_mini_substrate(pager, 32, name="unrelated")
    unrelated.learn("silver whale")
    initial = set(pager._owners)
    constructor = checkpoint.MiniPagedProjection
    calls = []

    def fail_after_second_birth(*args, **kwargs):
        result = constructor(*args, **kwargs)
        calls.append(result)
        if len(calls) == 2:
            raise OSError("fixture lost deferred owner acknowledgement")
        return result

    monkeypatch.setattr(checkpoint, "MiniPagedProjection", fail_after_second_birth)
    with _mini_checkpoint_scope(pager):
        with pytest.raises(OSError, match="lost deferred"):
            checkpoint.prepare_mini_memory_restore(pager, topology, dimensions=32, seed=7)
    assert set(pager._owners) == initial
    assert unrelated.recall_vector(unrelated.vector_for_text("silver whale"))[1]


@pytest.mark.parametrize("raw", [b'{"format":1,"format":2}', b'[]', b'null', b'bad', b'{}'])
def test_noncanonical_or_legacy_documents_are_not_trusted(pager, raw):
    from omni_core.mini_substrate_checkpoint import prepare_mini_memory_restore
    with _mini_checkpoint_scope(pager):
        with pytest.raises(ValueError):
            prepare_mini_memory_restore(pager, raw, dimensions=32, seed=7)
    assert not pager._owners


def test_exact_empty_component_and_nondefault_native_namespace_restore(pager):
    from omni_core.mini_substrate_checkpoint import prepare_mini_memory_restore, validate_mini_memory_restored
    memory = construct_mini_substrate(pager, 32, name="private.memory")
    topology = encoded(memory)
    with _mini_checkpoint_scope(pager):
        restored = prepare_mini_memory_restore(pager, topology, dimensions=32, seed=7)
        validate_mini_memory_restored(restored, topology)
    assert encoded(restored) == topology
    assert not mini_substrate_owners(restored)


def test_dictionary_shortcuts_and_selected_seed_mismatch_are_rejected(pager):
    from omni_core.mini_substrate_checkpoint import prepare_mini_memory_restore
    memory = construct_mini_substrate(pager, 32)
    topology = encoded(memory)
    with _mini_checkpoint_scope(pager):
        with pytest.raises(ValueError, match="bytes"):
            prepare_mini_memory_restore(pager, json.loads(topology), dimensions=32, seed=7)
        with pytest.raises(ValueError, match="seed"):
            prepare_mini_memory_restore(pager, topology, dimensions=32, seed=8)
    assert not pager._owners
