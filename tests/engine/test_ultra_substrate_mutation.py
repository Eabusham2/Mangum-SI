"""Real tiny native memory/root rollback; no brain/model ctor or training."""
from __future__ import annotations

import importlib
import unittest
from unittest.mock import patch

from . import test_ultra_native_brain_host as fixture


torch = fixture.torch
P = importlib.import_module(fixture.PACKAGE + ".ultra_substrate_paging")
U = importlib.import_module(fixture.PACKAGE + ".ultra_substrate_mutation")


class UltraSubstrateMutationCases(unittest.TestCase):
    setUp = fixture.UltraNativeBrainHostTests.setUp
    host = fixture.UltraNativeBrainHostTests.host
    source = fixture.UltraNativeBrainHostTests.source

    def cleanup(self):
        try:
            for snapshot in reversed(getattr(self, "snapshots", ())):
                if not (snapshot.accepted or snapshot.recovery_restored): snapshot.restore()
                snapshot.retry_cleanup(); snapshot.close()
        finally: fixture.UltraNativeBrainHostTests.cleanup(self)

    def memory(self):
        self.snapshots = []
        host = self.host(); root = host.build(lambda: self.source(host))
        memory = root.memory
        for position, key in enumerate(("a", "b")):
            memory.neurons[key] = dict(id=key, neuron_id=key, region="semantic", activation=.4, uncertainty=.5, exposures=1)
            memory.neuron_vectors[key] = torch.tensor([1., 0., -1., 1.] * 4)
            memory.assemblies.append(dict(id=key, fingerprint="inert-" + key, assembly_neuron_id=key,
                neuron_ids=[], kind="text", source="fixture", source_provenance={"inert": 1}, created_at=position, rehearsals=1))
        contact = dict(id="removed", source_id="a", target_id="b", kind="associates", effective_weight=1,
            connection_strength=26, eligibility=.25, plasticity=1., stability=.5, uses=2, last_updated_at=0.)
        memory.synapses["removed"] = contact
        del memory.synapses["removed"]
        contact = {**contact, "id": "kept", "connection_strength": 25}
        memory.synapses["kept"] = contact
        P.migrate_ultra_substrate_to_paged(memory, self.directory / "memory", reserve_spill=host.resources.reserve_spill)
        memory.mark_attention_neuron("a"); memory.mark_attention_assembly("a"); memory.mark_attention_synapse("kept")
        return host, root, memory

    def capture(self, host, memory):
        snapshot = U.UltraSubstrateMutationSnapshot.capture(memory, self.directory / "beforeimages",
            reserve_spill=host.resources.reserve_spill)
        self.snapshots.append(snapshot)
        return snapshot

    def dirty(self, memory):
        memory.neurons.edit_by_id("a", lambda value: value.update(activation=.9, exposures=8))
        memory.neuron_vectors["a"] = -torch.ones(16)
        memory.synapses["kept"]["connection_strength"] = 3
        memory.synapses["kept"]["uses"] += 7
        memory.clear_attention_activity(1)
        memory.growth_events += 1; memory.state_revision += 5

    def test_one_pointer_prepaid_restore_keeps_canonical_aliases_slots_and_attention_without_admission(self):
        host, root, memory = self.memory()
        callback = lambda: root.memory.neuron_vectors.row_payload("a")
        before, payload = P._full_digest(memory), callback()
        slot, next_slot, attention = memory.synapses.slot("kept"), memory.synapses.next_slot, memory._activity().signature()
        old_reader = memory.pin_metadata_reader(); self.addCleanup(old_reader.close)
        snapshot = self.capture(host, memory)
        self.dirty(memory)
        with patch.object(type(memory.resources), "acquire", side_effect=AssertionError("recovery requested new RAM")), \
                patch.object(host.resources.policy, "reserve_spill", side_effect=AssertionError("recovery requested new disk")):
            snapshot.restore()
        self.assertTrue(snapshot.recovery_restored)
        self.assertIs(root.memory, memory)
        self.assertEqual(P._full_digest(memory), before)
        self.assertEqual(callback(), payload)
        self.assertEqual(memory.synapses.slot("kept"), slot)
        self.assertEqual(memory.synapses.next_slot, next_slot)
        self.assertEqual(memory._activity().signature(), attention)
        self.assertEqual(old_reader.neuron("a")["activation"], .4)
        old_reader.close()

    def test_failed_beforeimage_admission_never_mutates_or_detaches_live_source(self):
        host, root, memory = self.memory()
        before, bundle = P._full_digest(memory), memory._paged_authority
        acquire = type(memory.resources).acquire
        def deny(resources, size, purpose):
            if "beforeimage" in purpose: raise MemoryError("inert beforeimage quota refusal")
            return acquire(resources, size, purpose)
        with patch.object(type(memory.resources), "acquire", new=deny):
            with self.assertRaises((MemoryError, RuntimeError)): self.capture(host, memory)
        self.assertIs(memory._paged_authority, bundle)
        self.assertEqual(P._full_digest(memory), before)
        self.assertIs(root.memory, memory)

    def test_committed_cleanup_failure_retains_dirty_bundle_and_retry_owner(self):
        host, _root, memory = self.memory()
        before = P._full_digest(memory)
        snapshot = self.capture(host, memory)
        self.dirty(memory)
        dirty = memory._paged_authority
        release = type(dirty).release
        def fail(value):
            if value is dirty: raise OSError("inert dirty bundle release fault")
            return release(value)
        with patch.object(type(dirty), "release", new=fail):
            with self.assertRaises(U.UltraSubstrateMutationCleanupError) as raised: snapshot.restore()
        self.assertTrue(snapshot.recovery_restored)
        self.assertTrue(raised.exception.recovery_committed)
        self.assertIs(raised.exception.retirement_owner, snapshot)
        self.assertTrue(memory._retired)
        snapshot.retry_cleanup()
        self.assertEqual(P._full_digest(memory), before)
        self.assertFalse(memory._retired)

    def test_unresolved_beforeimage_cannot_be_discarded_and_accept_keeps_real_changed_state(self):
        host, _root, memory = self.memory()
        before = P._full_digest(memory)
        snapshot = self.capture(host, memory)
        self.dirty(memory)
        with self.assertRaises(U.UltraSubstrateMutationRecoveryRequired): snapshot.close()
        self.assertIs(memory._ultra_mutation_recovery_owner, snapshot)
        with self.assertRaises(RuntimeError): memory.clear_attention_activity(2)
        snapshot.restore(); snapshot.close()
        self.assertEqual(P._full_digest(memory), before)
        second = self.capture(host, memory)
        self.dirty(memory)
        changed = P._full_digest(memory)
        second.accept()
        self.assertTrue(second.accepted)
        self.assertTrue(second.closed)
        self.assertEqual(P._full_digest(memory), changed)
        self.assertNotEqual(changed, before)


if __name__ == "__main__": unittest.main()
