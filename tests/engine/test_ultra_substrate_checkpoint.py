"""Tiny actual memory owners and Store/SQLite files; never an app brain."""
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_held_memory_checkpoint_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
M = importlib.import_module(PACKAGE + ".ultra_substrate")
P = importlib.import_module(PACKAGE + ".ultra_substrate_paging")
C = importlib.import_module(PACKAGE + ".ultra_paged_connections")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
H = importlib.import_module(PACKAGE + ".ultra_temporal")


class Cases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-held-memory-"); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.held, self.calls, self.sequence = {}, [], 0
        self.reserve_action, self.release_action = None, None
        def reserve(size, purpose):
            self.calls.append(("reserve", size, purpose))
            if self.reserve_action is not None: self.reserve_action(size, purpose)
            self.sequence += 1; self.held[self.sequence] = (size, purpose); return self.sequence
        def release(token):
            self.calls.append(("release", token))
            if self.release_action is not None: self.release_action(token)
            self.held.pop(token)
        self.resources = H.ResourceHooks(reserve, release)
        self.owners, self.pools, self.stores = [], [], []
        self.addCleanup(self.cleanup)
    def cleanup(self):
        self.reserve_action = self.release_action = None
        for owner in self.owners: owner.retry_cleanup(); owner.close()
        for pool in self.pools: pool.collect(); pool.close()
        for store in self.stores: store.close()
        self.assertFalse(self.held)
    def memory(self, *, paged=False, pool=False):
        shared = None
        if pool:
            shared = C.UltraPagePool(self.root / ("pool-%d" % len(self.pools)), "fixture:memory",
                page_bytes=64, cache_bytes=128, resources=self.resources)
            self.pools.append(shared)
        owner = M.UltraNeuralSubstrate(16, 19, owner_id="fixture:memory", resources=self.resources, pool=shared)
        self.owners.append(owner)
        owner.learn("alpha beta gamma", source="fixture")
        if paged: P.migrate_ultra_substrate_to_paged(owner, self.root)
        return owner
    def store(self):
        store = S.UltraStateStore(self.root / ("state-%d" % len(self.stores)), "fixture:memory")
        self.stores.append(store); return store

    def test_resident_held_save_and_callback_free_validator_cover_controls_and_attention(self):
        owner, store = self.memory(), self.store()
        def checksum():
            with owner._learned_phase() as capability: return owner._parameter_signature(capability)
        before = P._full_digest(owner)
        with owner.save_boundary(_before_fence=checksum) as boundary:
            self.assertIsInstance(boundary.before_fence_result, str)
            for operation in (owner.close, lambda: owner.learn("blocked", source="fixture"),
                    lambda: owner.neuron_vectors.__setitem__("blocked", [1.] * 16),
                    lambda: owner.mark_attention_neuron(next(iter(owner.neurons))),
                    lambda: owner.assemblies.append(dict(owner.assemblies[0]))):
                with self.assertRaises(RuntimeError): operation()
            pointer = boundary.save(store, 1)
            count = len(self.calls)
            self.assertTrue(boundary.validate()); self.assertEqual(len(self.calls), count)
            boundary.mark_committed()
        restored = M.UltraNeuralSubstrate.load(store, pointer, resources=self.resources)
        self.owners.append(restored)
        self.assertEqual(P._full_digest(restored), before)

    def test_paged_held_save_pins_generation_and_final_validation_invokes_no_hooks(self):
        owner, store = self.memory(paged=True, pool=True), self.store()
        cache, pool = owner._paged_authority.cache, owner.pool
        original_pins = pool._pin_count
        with owner.save_boundary() as boundary:
            self.assertGreater(pool._pin_count, original_pins)
            self.assertEqual(len(cache._readers), 1)
            with self.assertRaises(RuntimeError): cache.neurons.edit_by_id(next(iter(owner.neurons)), lambda row: row.update(activation=.9))
            pointer = boundary.save(store, 1)
            self.calls.clear()
            self.assertTrue(boundary.validate()); self.assertEqual(self.calls, [])
        self.assertEqual(pool._pin_count, original_pins); self.assertFalse(cache._readers)
        restored = M.UltraNeuralSubstrate.load(store, pointer, resources=self.resources,
            pool=pool, paged_cache_parent=self.root)
        self.owners.append(restored)
        self.assertEqual(P._full_digest(restored), P._full_digest(owner))

    def test_pre_fence_observation_may_use_its_own_phase_but_cannot_mutate_raw_activity(self):
        owner = self.memory()
        identifier = next(iter(owner.neurons))
        def change(): owner.neurons[identifier]["activation"] += .125
        with self.assertRaisesRegex(RuntimeError, "pre-fence"):
            with owner.save_boundary(_before_fence=change): self.fail("must not enter")
        self.assertFalse(owner._busy); self.assertIsNone(owner._parameter_capability)
        owner.learn("still owned", source="fixture")

    def test_raw_record_mutation_without_revision_bump_is_rejected(self):
        owner = self.memory()
        with owner.save_boundary() as boundary:
            node = owner.neurons[next(iter(owner.neurons))]
            revision = owner.state_revision
            node["activation"] += .125
            self.assertEqual(owner.state_revision, revision)
            with self.assertRaisesRegex(RuntimeError, "bytes changed"): boundary.validate()

    def test_last_file_callback_raw_mutation_preserves_previous_component_pointer(self):
        owner, store = self.memory(), self.store()
        previous = owner.save(store, 1)
        original = store._write_file
        def changed(directory, name, data, owned=None):
            result = original(directory, name, data, owned)
            if name.startswith("current-"):
                owner.neurons[next(iter(owner.neurons))]["activation"] += .125
            return result
        with owner.save_boundary() as boundary, patch.object(store, "_write_file", side_effect=changed):
            with self.assertRaisesRegex(RuntimeError, "bytes changed"): boundary.save(store, 2)
        self.assertEqual(store.current_pointer(), previous)

    def test_admission_refusal_or_raw_mutation_has_no_lost_reader_or_window_lease(self):
        for mutate in (False, True):
            owner = self.memory(paged=True, pool=True)
            cache, pool = owner._paged_authority.cache, owner.pool
            before, pins = dict(self.held), pool._pin_count
            def action(size, purpose):
                if "held complete memory checkpoint" in purpose:
                    if not mutate: raise MemoryError("inert held window refusal")
                    cache._connection.execute("UPDATE paged_neuron_records SET record_sha256='raw-change' WHERE sequence=1")
            self.reserve_action = action
            try:
                with self.assertRaises((MemoryError, RuntimeError)):
                    with owner.save_boundary(): self.fail("must refuse")
            finally: self.reserve_action = None
            self.assertEqual(self.held, before); self.assertEqual(pool._pin_count, pins)
            self.assertFalse(cache._readers); self.assertFalse(owner._busy)

    def test_cleanup_failure_keeps_charge_and_reports_global_commit_phase(self):
        for committed in (False, True):
            owner = self.memory()
            boundary = owner.save_boundary(); boundary.__enter__()
            if committed: boundary.mark_committed()
            failed = [False]
            def action(token):
                if "held complete memory checkpoint" in self.held[token][1] and not failed[0]:
                    failed[0] = True; raise OSError("inert held lease release fault")
            self.release_action = action
            with self.assertRaises(M.UltraSubstrateCleanupError) as caught: boundary.__exit__(None, None, None)
            self.assertEqual(caught.exception.committed, committed)
            self.assertIs(caught.exception.retirement_owner, owner)
            self.assertTrue(owner._retired); self.assertFalse(owner._busy)
            self.release_action = None; owner.retry_cleanup(); self.assertFalse(owner._retired)

    def test_paged_raw_metadata_and_backing_bytes_are_rejected_without_decoding_corpus(self):
        owner = self.memory(paged=True, pool=True)
        with owner.save_boundary() as boundary:
            cache = owner._paged_authority.cache
            cache._connection.execute("UPDATE paged_neuron_records SET record_sha256='raw-change' WHERE sequence=1")
            with self.assertRaisesRegex(RuntimeError, "bytes changed"): boundary.validate()
        other = self.memory(pool=True)
        with other.save_boundary() as boundary:
            matrix = next(iter(other.synapses._blocks.values())).matrix
            page = next(page for stream in matrix._streams.values() for page in stream.pages)
            path = page.blob.store.root / page.blob.pointer.generation / "blobs" / (page.digest + ".bin")
            with path.open("r+b") as handle:
                first = handle.read(1); handle.seek(0); handle.write(bytes((first[0] ^ 1,)))
            with self.assertRaisesRegex(ValueError, "page chunk|page bytes"): boundary.validate()


if __name__ == "__main__": unittest.main()
