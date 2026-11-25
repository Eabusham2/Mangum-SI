"""Tiny actual memory substrates and disk checkpoints, never an app brain."""
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_substrate_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
U = importlib.import_module(PACKAGE + ".ultra_substrate")
V = importlib.import_module(PACKAGE + ".vsa")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
C = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".paged_recall_graph")
T = importlib.import_module(PACKAGE + ".paged_recurrent_spreading")
I = importlib.import_module(PACKAGE + ".paged_vector_scoring")
PC = importlib.import_module(PACKAGE + ".ultra_paged_connections")
H = importlib.import_module(PACKAGE + ".ultra_temporal")


class Cases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-substrate-inert-")
        self.addCleanup(self.temp.cleanup); self.owners = []; self.addCleanup(self.cleanup)
    def cleanup(self):
        for owner in self.owners: owner.retry_cleanup(); owner.close()
    def owner(self):
        value = U.UltraNeuralSubstrate(16, 19, owner_id="fixture:memory"); self.owners.append(value); return value
    def populate(self, value):
        for key in ("a", "b"):
            value.neurons[key] = {"id": key, "activation": 0.4, "last_fired_at": 2., "exposures": 1}
            value.neuron_vectors[key] = torch.ones(16)
        value.synapses["a>b:associates"] = dict(id="a>b:associates", source_id="a", target_id="b", kind="associates",
            effective_weight=1, connection_strength=26, parallel_count=1, uses=3, stability=0.1, eligibility=0.3, plasticity=1., last_updated_at=4.)
        value.synapses["a>b:associates#contact=1"] = dict(id="a>b:associates#contact=1", source_id="a", target_id="b", kind="associates",
            effective_weight=-1, connection_strength=25, uses=2, stability=.2, eligibility=.1, plasticity=1., last_updated_at=4.)
        matrix = C.UltraConnectionMatrix.from_values(1, 16, [1] * 16, [26] * 16)
        value.neuron_vectors.set_matrix("a", matrix.with_parallel_contacts([C.UltraContact(0, 0, -1, 23)]), updates=9)

    def test_actual_graph_strength_saturates_at26_before_independent_repeat(self):
        value = self.owner(); self.populate(value)
        record = value.synapses["a>b:associates#contact=1"]
        record["effective_weight"], record["connection_strength"] = 1, 25
        value._strengthen_synapse("a", "b", 5., kind="associates", amount=1.)
        self.assertEqual(record["connection_strength"], 26)
        self.assertEqual(value.synapses["a>b:associates"]["parallel_count"], 1)
        value._strengthen_synapse("a", "b", 6., kind="associates", amount=1.)
        self.assertEqual(value.synapses["a>b:associates"]["parallel_count"], 2)
        self.assertEqual(value.synapses["a>b:associates#contact=2"]["connection_strength"], 1)
        fields = list(value.inspect_synapses())
        self.assertEqual(fields[0]["effectiveContribution"], 26)
        self.assertEqual(fields[2]["parallelOrdinal"], 2)

    def test_default_substrate_still_saturates_at16_and_uses_native_vectors(self):
        old = V.NeuralSubstrate(16, 19)
        old._strengthen_synapse("a", "b", 1., kind="x", amount=1.)
        old.synapses["a>b:x"]["connection_strength"] = 16
        old._strengthen_synapse("a", "b", 2., kind="x", amount=1.)
        self.assertEqual(old.synapses["a>b:x"]["parallel_count"], 1)
        self.assertIs(type(old.neuron_vectors), V.PackedTernaryVectors)

    def test_streamed_disk_restore_closes_graph_rows_controls_and_ids(self):
        value = self.owner(); self.populate(value)
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "store", value.owner_id, chunk_bytes=64)
        pointer = value.save(store, 1)
        restored = U.UltraNeuralSubstrate.load(store, pointer); self.owners.append(restored)
        self.assertEqual(list(restored.synapses.items()), list(value.synapses.items()))
        self.assertEqual(restored.neuron_vectors.row_payload("a"), value.neuron_vectors.row_payload("a"))
        self.assertEqual(restored.neuron_vectors.update_count("a"), 9)
        self.assertEqual(list(restored.iter_learned_chunks()), list(value.iter_learned_chunks()))
        store.close()

    def test_vector_sqlite_transition_keeps_actual26bytes_and_scorer(self):
        value = self.owner(); self.populate(value)
        before = value.neuron_vectors.row_payload("a")
        value.enable_paged_vectors(Path(self.temp.name) / "working.sqlite3", shard_rows=1)
        self.assertIs(type(value.neuron_vectors), U.UltraPagedVsaVectors)
        self.assertEqual(value.neuron_vectors.row_payload("a"), before)
        prepared = I.prepare_exact_paged_similarity(value.neuron_vectors, torch.ones(16), page_size=1)
        self.assertEqual(prepared.summary.rows_seen, 2)
        self.assertEqual(len(list(prepared.iter_matches())), 2)
        with self.assertRaisesRegex(ValueError, "profile-aware"): value.enable_paged_assemblies(None)

    def test_real_derived_disk_graph_and_spreading_accept26_not_native16(self):
        directory = Path(self.temp.name)
        graph = P.PagedRecallGraph(directory, reserve=lambda *_: True, strength_levels=26)
        graph.load([("p", "a", "b", 26), ("q", "a", "b", -25)], node_exists=lambda _: True, synapse_revision=0, neuron_revision=0)
        self.assertEqual(graph.connection.execute("SELECT count FROM incoming WHERE node_id='b'").fetchone()[0], 51)
        state = T.PagedRecurrentState(directory, strength_levels=26); state.use_graph(graph)
        self.assertEqual(state.eligible_edges, 2); state.close(); graph.close()
        native = P.PagedRecallGraph(directory, reserve=lambda *_: True)
        try:
            with self.assertRaises(ValueError): native.load([("p", "a", "b", 26)], node_exists=lambda _: True, synapse_revision=0, neuron_revision=0)
        finally: native.close()

    def test_learned_fingerprint_ignores_temporary_neuron_firing(self):
        value = self.owner(); self.populate(value)
        before = b"".join(value.iter_learned_chunks(chunk_bytes=17))
        value.neurons["a"]["activation"] = .9; value.neurons["a"]["last_fired_at"] = 99.
        self.assertEqual(b"".join(value.iter_learned_chunks(chunk_bytes=17)), before)
        value.synapses["a>b:associates"]["connection_strength"] = 25
        self.assertNotEqual(b"".join(value.iter_learned_chunks(chunk_bytes=17)), before)

    def test_full_snapshot_preserves_stable_graph_holes_and_unused_allocated_block(self):
        value = self.owner(); self.populate(value)
        extra = dict(value.synapses["a>b:associates"])
        extra.update(id="b>a:extra", source_id="b", target_id="a"); extra.pop("parallel_count")
        value.synapses.set_at_slot(extra["id"], extra, slot=256)
        del value.synapses[extra["id"]]
        self.assertEqual(value.synapses.next_slot, 257)
        before = b"".join(value.iter_learned_chunks(chunk_bytes=17))
        self.assertTrue(all(len(chunk) <= 17 for chunk in value.iter_learned_chunks(chunk_bytes=17)))
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "holes", value.owner_id, chunk_bytes=64)
        pointer = value.save(store, 2)
        restored = U.UltraNeuralSubstrate.load(store, pointer); self.owners.append(restored)
        self.assertEqual(restored.synapses.next_slot, 257)
        self.assertEqual(restored.synapses.allocated_blocks(), (0, 1))
        self.assertEqual(b"".join(restored.iter_learned_chunks(chunk_bytes=17)), before)
        store.close()

    def test_actual_same_pool_packed_graph_survives_streamed_checkpoint(self):
        pool = PC.UltraPagePool(Path(self.temp.name).resolve() / "pool", "fixture:memory", page_bytes=32)
        self.addCleanup(pool.close)
        value = U.UltraNeuralSubstrate(16, 19, owner_id="fixture:memory", pool=pool); self.owners.append(value)
        self.populate(value)
        self.assertEqual(value.synapses.inventory()["storage"], "paged")
        self.assertIs(type(value.synapses._blocks[0].matrix), PC.UltraPagedConnectionMatrix)
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "paged", value.owner_id, chunk_bytes=64)
        pointer = value.save(store, 1)
        restored = U.UltraNeuralSubstrate.load(store, pointer, pool=pool); self.owners.append(restored)
        self.assertEqual(list(value.synapses.items()), list(restored.synapses.items()))
        self.assertEqual(value.synapses.inventory(), restored.synapses.inventory())
        restored.close(); value.close(); pool.collect(); store.close()

    def test_vector_sqlite_offload_retires_resident_rows_without_leaking_reservations(self):
        held, sequence = {}, [0]
        def reserve(size, label):
            sequence[0] += 1; held[sequence[0]] = (size, label); return sequence[0]
        def release(token): del held[token]
        value = U.UltraNeuralSubstrate(16, 19, owner_id="fixture:memory", resources=H.ResourceHooks(reserve, release))
        self.owners.append(value); self.populate(value)
        self.assertTrue(any("authoritative row" in label for _size, label in held.values()))
        value.enable_paged_vectors(Path(self.temp.name) / "allocated.sqlite3")
        self.assertFalse(any("authoritative row" in label for _size, label in held.values()))
        value.close(); self.assertEqual(held, {})

    def test_store_admission_callback_cannot_start_model_activity_or_close_owner(self):
        value = self.owner(); self.populate(value)
        from contextlib import contextmanager
        attempts, active = [], [False]
        @contextmanager
        def reserve(_size, _purpose):
            if active[0]:
                for operation in (lambda: value.learn("no mutation"), value.close):
                    try: operation()
                    except RuntimeError: attempts.append("blocked")
                    else: self.fail("snapshot callback reentered model activity")
            yield
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "callbacks", value.owner_id, chunk_bytes=64, reserve=reserve)
        before = value.generation_signature()
        active[0] = True
        value.save(store, 1)
        active[0] = False
        self.assertTrue(attempts); self.assertEqual(before, value.generation_signature())
        store.close()

    def test_malformed_count_restore_discards_only_candidate_and_all_its_reservations(self):
        value = self.owner(); self.populate(value)
        state = value._capture(64); state["counts"]["synapses"] += 1
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "invalid", value.owner_id, chunk_bytes=64)
        store.save(state, 1)
        held, sequence = {}, [0]
        def reserve(size, label):
            sequence[0] += 1; held[sequence[0]] = size; return sequence[0]
        def release(token): del held[token]
        before = value.generation_signature()
        with self.assertRaisesRegex(ValueError, "count"):
            U.UltraNeuralSubstrate.load(store, resources=H.ResourceHooks(reserve, release))
        self.assertEqual(held, {}); self.assertEqual(value.generation_signature(), before)
        store.close()

    def test_normal_native_learning_updates_actual_packed_graph_and_resumes(self):
        value = self.owner()
        value.learn("red light follows the blue signal")
        self.assertTrue(value.neurons); self.assertTrue(value.synapses)
        self.assertTrue(all(not {"effective_weight", "connection_strength"}.intersection(meta)
            for block in value.synapses._blocks.values() for meta in block.records.values()))
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "learned", value.owner_id, chunk_bytes=256)
        pointer = value.save(store, 1)
        restored = U.UltraNeuralSubstrate.load(store, pointer); self.owners.append(restored)
        value.learn("red light follows the blue signal")
        restored.learn("red light follows the blue signal")
        self.assertEqual([dict(record) | {"last_updated_at": 0} for record in value.synapses.values()],
            [dict(record) | {"last_updated_at": 0} for record in restored.synapses.values()])
        self.assertEqual(list(value.neuron_vectors), list(restored.neuron_vectors))
        self.assertEqual([value.neuron_vectors.row_payload(key) for key in value.neuron_vectors],
            [restored.neuron_vectors.row_payload(key) for key in restored.neuron_vectors])
        store.close()


if __name__ == "__main__": unittest.main()
