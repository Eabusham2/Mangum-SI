"""Actual tiny native memory activity; no app brain or dataset training."""
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_attention_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
U = importlib.import_module(PACKAGE + ".ultra_substrate")
A = importlib.import_module(PACKAGE + ".ultra_substrate_activity")
P = importlib.import_module(PACKAGE + ".ultra_substrate_paging")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
H = importlib.import_module(PACKAGE + ".ultra_temporal")


class Cases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-attention-"); self.addCleanup(self.temp.cleanup)
        self.owners, self.held, self.sequence, self.refuse = [], {}, 0, False
        self.addCleanup(self.cleanup)
    def cleanup(self):
        self.refuse = False
        for owner in self.owners: owner.retry_cleanup(); owner.close()
        self.assertEqual(self.held, {})
    def reserve(self, size, purpose):
        if self.refuse and purpose == "Ultra resident attention identity": raise MemoryError("inert attention refusal")
        self.sequence += 1; self.held[self.sequence] = (size, purpose); return self.sequence
    def owner(self):
        owner = U.UltraNeuralSubstrate(16, 19, owner_id="fixture:attention",
            resources=H.ResourceHooks(self.reserve, lambda token: self.held.pop(token)))
        self.owners.append(owner); owner.learn("small signal connects blue light", source="fixture")
        return owner
    def page(self, owner): P.migrate_ultra_substrate_to_paged(owner, Path(self.temp.name))
    def state(self, owner): return owner._activity().header(), b"".join(owner._activity().parts())

    def test_actual_native_marks_use_admitted_resident_memberships(self):
        owner = self.owner()
        self.assertIs(type(owner._attention), A.UltraAttentionOverlay)
        self.assertGreater(len(owner.attention_active_neuron_ids), 0)
        self.assertTrue(any(purpose == "Ultra resident attention identity" for size, purpose in self.held.values()))
        before = self.state(owner)
        with self.assertRaisesRegex(ValueError, "endpoint"): owner.mark_attention_neuron("missing")
        self.assertEqual(self.state(owner), before)

    def test_resident_replacement_refusal_preserves_original_memberships_and_charges(self):
        owner = self.owner(); before, held = self.state(owner), dict(self.held)
        self.refuse = True
        with self.assertRaisesRegex(MemoryError, "attention refusal"):
            owner.configure_attention_overlay(2, dict(format="omni-substrate-attention-overlay", formatVersion=1,
                epoch=2, legacyRawActive=False, activeNeuronIds=list(owner.neurons), recalledAssemblyIds=[], eligibleSynapseIds=[]))
        self.refuse = False
        self.assertEqual(self.state(owner), before); self.assertEqual(self.held, held)

    def test_paged_overlay_has_no_resident_membership_mirror_and_epoch_clear_preserves_reader(self):
        owner = self.owner(); before = self.state(owner)
        self.page(owner)
        activity = owner._activity()
        self.assertIsNone(activity._root); self.assertIs(activity.cache, owner._paged_authority.cache)
        self.assertEqual(self.state(owner), before)
        self.assertFalse(any(purpose == "Ultra resident attention identity" for size, purpose in self.held.values()))
        reader = owner.pin_metadata_reader(); self.addCleanup(reader.close)
        header = reader.attention_header(); identifiers = list(reader.attention_ids("neuron"))
        cleared = owner.clear_attention_activity(3)
        self.assertEqual(cleared["activatedNeurons"], header["counts"]["neuron"])
        self.assertEqual(owner.attention_epoch, 3); self.assertEqual(len(owner.attention_active_neuron_ids), 0)
        self.assertEqual(reader.attention_header(), header)
        self.assertEqual(list(reader.attention_ids("neuron")), identifiers)
        owner.mark_attention_neuron(next(iter(owner.neurons)))
        self.assertEqual(len(owner.attention_active_neuron_ids), 1)

    def test_store_streams_attention_without_materializing_native_metadata_lists(self):
        owner = self.owner(); self.page(owner); expected = self.state(owner)
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "store", owner.owner_id, chunk_bytes=64)
        self.addCleanup(store.close)
        with patch.object(owner, "attention_overlay_metadata", side_effect=AssertionError("whole native list export forbidden")):
            pointer = owner.save(store, 5)
        restored = U.UltraNeuralSubstrate.load(store, pointer, paged_cache_parent=Path(self.temp.name) / "restored")
        self.owners.append(restored)
        self.assertEqual(self.state(restored), expected)
        restored.learn("blue light connects again", source="fixture")
        self.assertGreater(len(restored.attention_eligible_synapse_ids), 0)

    def test_staged_paged_replacement_failure_after_first_window_never_publishes(self):
        owner = self.owner()
        for index in range(129):
            identifier = "fixture-node-%03d" % index
            owner.neurons[identifier] = dict(id=identifier, activation=0., uncertainty=.5, exposures=1)
            owner.neuron_vectors[identifier] = torch.ones(16)
        self.page(owner); before = self.state(owner)
        activity = owner._activity()
        members = [("neuron", "fixture-node-%03d" % index) for index in range(129)] + [("neuron", "missing")]
        header = dict(format=A.FORMAT, version=A.VERSION, epoch=7, legacyRawActive=False,
            counts=dict(neuron=130, assembly=0, synapse=0))
        with self.assertRaisesRegex(ValueError, "endpoint"): activity.restore(header, members)
        self.assertEqual(self.state(owner), before); self.assertFalse(activity._pending)
        with activity.cache.transaction() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(DISTINCT generation) FROM ultra_attention_ids").fetchone()[0], 1)

    def test_direct_memberships_are_fenced_with_learned_parameter_observer(self):
        owner = self.owner()
        for paged in (False, True):
            if paged: self.page(owner)
            with owner._learned_phase():
                with self.assertRaises(RuntimeError): owner.attention_active_neuron_ids.clear()
                with self.assertRaises(RuntimeError): owner.mark_attention_neuron(next(iter(owner.neurons)))


if __name__ == "__main__": unittest.main()
