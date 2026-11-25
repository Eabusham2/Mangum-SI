"""Actual packed graph record views and temporary same-pool disk pages."""
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_graph_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
G = importlib.import_module(PACKAGE + ".ultra_substrate_graph")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Ledger:
    def __init__(self): self.held, self.serial, self.deny, self.probe, self.fail = {}, 0, False, None, False
    def reserve(self, size, purpose):
        if self.probe: self.probe()
        if self.deny and "graph block" in purpose: raise RuntimeError("inert refusal")
        self.serial += 1; self.held[self.serial] = size; return self.serial
    def release(self, token):
        if self.fail: self.fail = False; raise RuntimeError("failure-atomic release")
        del self.held[token]
    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


def record(identifier, strength=1, sign=1):
    return dict(id=identifier, source_id="a", target_id="b", kind="associates", effective_weight=sign,
        connection_strength=strength, eligibility=0., plasticity=1., stability=0., uses=0, last_updated_at=1.)


class Cases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-livegraph-inert-"); self.addCleanup(self.temp.cleanup)
        self.ledger, self.graphs, self.pools = Ledger(), [], []; self.addCleanup(self.cleanup)
    def cleanup(self):
        self.ledger.deny = self.ledger.fail = False; self.ledger.probe = None
        for graph in self.graphs: graph.retry_cleanup(); graph.close()
        for pool in self.pools: pool.retry_cleanup(); pool.close()
        self.assertEqual(self.ledger.held, {})
    def graph(self, paged=False):
        pool = None
        if paged:
            pool = P.UltraPagePool(Path(self.temp.name).resolve() / ("pool-" + str(len(self.pools))), "fixture:graph",
                page_bytes=32, resources=self.ledger.hooks()); self.pools.append(pool)
        graph = G.UltraPackedSynapses(resources=self.ledger.hooks(), pool=pool, block_contacts=8)
        self.graphs.append(graph); return graph

    def test_every26level_is_actual_packed_state_not_record_master(self):
        for paged in (False, True):
            graph = self.graph(paged)
            for strength in range(1, 27): graph[str(strength)] = record(str(strength), strength, -1)
            self.assertEqual([graph[str(i)]["connection_strength"] for i in range(1, 27)], list(range(1, 27)))
            for index, block in graph._blocks.items():
                self.assertTrue(all(not G._LEARNED.intersection(metadata) for metadata in block.records.values()))
                for position, metadata in block.records.items():
                    lane = block.matrix.contact(0, position)
                    self.assertEqual(lane.sign, -1); self.assertEqual(lane.strength, int(metadata["id"]))
            inventory = graph.inventory()
            self.assertEqual(inventory["packedLearnedBytes"], sum(inventory[key] for key in ("packedSignBytes", "packedStrengthBytes", "packedResistanceBytes")))
            self.assertFalse(inventory["unpackedLearnedMaster"])

    def test_record_views_mutate_only_canonical_bits_and_keep_old_paged_readers(self):
        graph = self.graph(True); graph["x"] = record("x", 26)
        old = graph._blocks[0].matrix.pin(); self.addCleanup(old.close)
        proxy = graph["x"]
        proxy["connection_strength"] = 25; proxy["effective_weight"] = -1; proxy["uses"] += 1
        self.assertEqual(dict(proxy), record("x", 25, -1) | {"uses": 1})
        self.assertEqual(old.contact(0, 0).strength, 26); self.assertEqual(old.contact(0, 0).sign, 1)
        self.assertEqual(graph._blocks[0].matrix.contact(0, 0).strength, 25)

    def test_slots_and_independent_ids_never_recycle_and_stale_proxy_cannot_edit_new_one(self):
        graph = self.graph(); graph["p"] = record("p", 26); graph["q"] = record("q", 25, -1)
        proxy, qslot = graph["p"], graph.slot("q")
        del graph["p"]; graph["p"] = record("p", 2)
        self.assertEqual(graph.slot("q"), qslot); self.assertEqual(graph.slot("p"), 2)
        with self.assertRaises(KeyError): proxy["connection_strength"] = 3
        self.assertEqual(graph["p"]["connection_strength"], 2)
        graph.clear(); self.assertEqual(graph.next_slot, 3)

    def test_resource_refusal_and_reentry_leave_identity_and_bits_unchanged(self):
        graph = self.graph(); graph["p"] = record("p", 26)
        before = b"".join(graph.iter_packed_chunks()), graph.next_slot, graph.graph_revision
        self.ledger.deny = True
        with self.assertRaisesRegex(RuntimeError, "refusal"): graph["q"] = record("q")
        with self.assertRaisesRegex(RuntimeError, "refusal"): graph["p"]["connection_strength"] = 25
        self.assertEqual((b"".join(graph.iter_packed_chunks()), graph.next_slot, graph.graph_revision), before)
        self.ledger.deny = False; self.ledger.probe = lambda: graph.__setitem__("q", record("q"))
        with self.assertRaisesRegex(RuntimeError, "reentered"): graph["p"]["connection_strength"] = 24
        self.ledger.probe = None; self.assertEqual(graph.next_slot, 1)

    def test_cleanup_failure_reports_committed_bits_and_keeps_charge_for_retry(self):
        graph = self.graph(); graph["p"] = record("p", 26)
        before = len(self.ledger.held); self.ledger.fail = True
        with self.assertRaises(G.UltraGraphCleanupError) as raised: graph["p"]["connection_strength"] = 25
        self.assertTrue(raised.exception.committed); self.assertIs(raised.exception.retirement_owner, graph)
        self.assertEqual(graph["p"]["connection_strength"], 25); self.assertGreater(len(self.ledger.held), before)
        with self.assertRaisesRegex(RuntimeError, "cleanup"): graph["q"] = record("q")
        graph.retry_cleanup(); self.assertEqual(len(self.ledger.held), before)

    def test_native_controls_change_state_revision_but_not_graph_firing_revision(self):
        graph = self.graph(); graph["p"] = record("p")
        changes = []; graph._recall_graph_observer = lambda identifier, revision: changes.append((identifier, revision))
        graph["p"]["eligibility"] = .5
        self.assertEqual(changes, []); self.assertEqual(graph.state_revision, 2); self.assertEqual(graph.graph_revision, 1)
        graph["p"]["connection_strength"] = 2
        self.assertEqual(changes, [("p", 2)])

    def test_strict_invalid_fields_or_slot_rewind_preserve_all_authority(self):
        graph = self.graph(); graph["p"] = record("p")
        before = b"".join(graph.iter_packed_chunks())
        for key, value in (("connection_strength", 27), ("effective_weight", .5), ("id", "different"), ("latent_weight", .2), ("uses", -1)):
            with self.assertRaises(ValueError): graph["p"][key] = value
        with self.assertRaises(ValueError): graph.set_at_slot("q", record("q"), slot=0)
        self.assertEqual(b"".join(graph.iter_packed_chunks()), before)

    def test_restore_geometry_reserves_all_missing_blocks_before_publish(self):
        graph = self.graph(); graph["p"] = record("p")
        before = graph.next_slot, graph.allocated_blocks(), b"".join(graph.iter_packed_chunks())
        self.ledger.deny = True
        with self.assertRaisesRegex(RuntimeError, "refusal"):
            graph.restore_geometry(next_slot=24, allocated_blocks=[0, 1, 2])
        self.assertEqual((graph.next_slot, graph.allocated_blocks(), b"".join(graph.iter_packed_chunks())), before)
        self.ledger.deny = False
        graph.restore_geometry(next_slot=24, allocated_blocks=[0, 1, 2])
        self.assertEqual(graph.next_slot, 24); self.assertEqual(graph.allocated_blocks(), (0, 1, 2))

    def test_final_slot_has_explicit_exhaustion_sentinel_not_wraparound(self):
        graph = self.graph(); graph.set_at_slot("last", record("last", 26), slot=(1 << 63) - 1)
        self.assertEqual(graph.next_slot, 1 << 63)
        with self.assertRaises(ValueError): graph["overflow"] = record("overflow")
        self.assertEqual(graph["last"]["connection_strength"], 26)
        graph.restore_geometry(next_slot=1 << 63, allocated_blocks=list(graph.allocated_blocks()))


if __name__ == "__main__": unittest.main()
