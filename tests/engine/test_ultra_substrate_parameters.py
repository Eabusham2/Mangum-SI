"""Learned parameter protocol is separate from full memory/trace snapshots."""
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_substrate_parameter_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
U = importlib.import_module(PACKAGE + ".ultra_substrate")
P = importlib.import_module(PACKAGE + ".ultra_substrate_paging")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


def digest(owner):
    with owner._learned_phase() as capability:
        before = owner._parameter_signature(capability)
        pieces = list(owner._iter_parameter_chunks(capability=capability, chunk_bytes=17))
        assert all(type(piece) is bytes and len(piece) <= 17 for piece in pieces)
        assert before == owner._parameter_signature(capability)
        return hashlib.sha256(b"".join(pieces)).hexdigest()


class Cases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-parameters-inert-"); self.addCleanup(self.temp.cleanup)
        self.owner = U.UltraNeuralSubstrate(16, 19, owner_id="fixture:parameters"); self.addCleanup(self.owner.close)
        self.owner.learn("small circuit connects the blue signal")

    def test_native_activity_controls_and_attempt_counters_do_not_change_parameter_digest(self):
        owner = self.owner; before = digest(owner)
        for record in owner.synapses.values():
            record.update(uses=record["uses"] + 10, eligibility=.4, stability=.8, plasticity=.7, last_updated_at=99.)
        for key, (matrix, counter, lease) in tuple(owner.neuron_vectors._entries.items()):
            owner.neuron_vectors._entries[key] = matrix, counter + 4, lease
        for record in owner.neurons.values(): record.update(activation=.9, uncertainty=.1, last_activated_at=99.)
        for record in owner.assemblies: record.update(source="different", source_provenance={"different": 8}, rehearsals=99, created_at=123)
        self.assertEqual(digest(owner), before)

    def test_actual_native_learning_changes_the_learned_parameter_digest(self):
        owner = self.owner; before = digest(owner)
        owner.learn("small circuit connects the blue signal")
        self.assertNotEqual(digest(owner), before)

    def test_owned_composition_arrays_and_direct_model_writes_are_fenced_before_admission(self):
        owner = self.owner; record = owner.assemblies[0]
        with owner._learned_phase() as capability:
            with self.assertRaises(AttributeError): record["neuron_ids"].append("illegal")
            with self.assertRaises(RuntimeError): record["neuron_ids"] = ["illegal"]
            with self.assertRaises(RuntimeError): owner.learn("illegal")
            with self.assertRaises(RuntimeError): next(iter(owner.synapses.values()))["connection_strength"] = 2
            with self.assertRaises(RuntimeError): owner.neuron_vectors[next(iter(owner.neuron_vectors))] = torch.ones(16)
            self.assertTrue(list(owner._iter_parameter_chunks(capability=capability)))

    def test_raw_topology_replacement_is_detected_and_capability_cannot_be_reused(self):
        owner = self.owner; record = owner.assemblies[0]; original = record["neuron_ids"]
        with owner._learned_phase() as capability:
            stream = owner._iter_parameter_chunks(capability=capability, chunk_bytes=17)
            next(stream)
            dict.__setitem__(record, "neuron_ids", ("raw replacement",))
            with self.assertRaisesRegex(RuntimeError, "raw learned state/topology"):
                list(stream)
            dict.__setitem__(record, "neuron_ids", original)
        with self.assertRaises(RuntimeError): list(owner._iter_parameter_chunks(capability=capability))

    def test_resident_and_owner_bound_sqlite_vectors_have_same_parameter_bytes(self):
        owner = self.owner; before = digest(owner)
        signature = owner.generation_signature()
        binding = dict(format="omni-ultra-metadata-source", version=1, owner=owner.owner_id,
            profile=owner.SCHEMA, kind="live", source={"session": "inert"}, signature=hashlib.sha256(repr(signature).encode()).hexdigest(),
            contentSha256="0" * 64, counts={"neurons": len(owner.neurons), "assemblies": len(owner.assemblies), "vectors": len(owner.neuron_vectors), "synapses": len(owner.synapses)})
        cache = P.UltraMetadataCache(Path(self.temp.name).resolve(), owner.owner_id, 16, 19, binding)
        self.addCleanup(cache.close)
        for key in owner.neuron_vectors:
            cache.vectors.import_state(*owner.neuron_vectors.export_state(keys=[key]))
        previous = owner.neuron_vectors
        owner.neuron_vectors = cache.vectors; owner.assembly_vectors.backing = cache.vectors
        self.assertEqual(digest(owner), before)
        owner.neuron_vectors = previous; owner.assembly_vectors.backing = previous

    def test_failed_caller_admission_leaves_source_and_phase_resumable(self):
        owner = self.owner; before = digest(owner)
        def denied(_size, _label):
            with self.assertRaises(RuntimeError): owner.learn("cannot mutate inside denied admission")
            raise RuntimeError("inert diagnostic refusal")
        with self.assertRaisesRegex(RuntimeError, "diagnostic refusal"):
            with owner._learned_phase(): T.ResourceHooks(denied).acquire(8192, "checksum")
        self.assertFalse(owner._busy); self.assertEqual(digest(owner), before)


if __name__ == "__main__": unittest.main()
