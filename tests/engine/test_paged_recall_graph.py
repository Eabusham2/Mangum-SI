"""Constructor-free source/index math checks; no brain/model execution."""

import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from omni_core.paged_assembly_index import PagedAssemblyIndex
from omni_core.paged_neuron_metadata import PagedNeuronMetadata
from omni_core.paged_recall_graph import PagedRecallGraph
from omni_core.paged_recurrent_spreading import PagedRecurrentState
from omni_core import paged_merkle_kv as merkle_kv
from omni_core.vsa import NeuralSubstrate, _RevisionedSynapses


class PagedRecallGraphTests(unittest.TestCase):
    def test_merkle_value_map_matches_literal_and_rejects_corrupted_root(self):
        merkle_kv._text_runtime.initialize_at_worker_startup()
        values = {f"pending-β-{i}": sha256(str(i).encode()).hexdigest() for i in range(24)}
        with closing(sqlite3.connect(self.directory / "value-map.sqlite3")) as connection:
            mapping = merkle_kv.SqliteMerkleMap("pending")
            mapping.ensure_schema(connection)
            root = mapping.empty()
            for key, digest in values.items():
                root = mapping.put(connection, root, key, digest)
            result = tuple(mapping.iter_items(connection, root))
            with mock.patch.object(merkle_kv, "_TEXT_READY", False):
                self.assertEqual(tuple(mapping.iter_items(connection, root)), result)
                self.assertEqual(mapping.get(connection, root, "pending-β-13"), values["pending-β-13"])
            self.assertEqual(dict(result), values)

            stop = InterruptedError("stop at the original binary-prefix check")
            node_code = merkle_kv.SqliteMerkleMap._node.__code__
            previous_profile = sys.getprofile()

            def profile(frame, event, function):
                if frame.f_code is node_code and event == "c_call" and function is any:
                    raise stop

            def select_callback(statement):
                if "FROM authenticated_merkle_nodes WHERE namespace=" in statement:
                    sys.setprofile(profile)

            connection.set_trace_callback(select_callback)
            try:
                with self.assertRaises(InterruptedError) as caught:
                    mapping.get(connection, root, "pending-β-13")
                self.assertIs(caught.exception, stop)
            finally:
                sys.setprofile(previous_profile)
                connection.set_trace_callback(None)

            connection.execute("UPDATE authenticated_merkle_nodes SET node_sha256=? WHERE namespace=? AND prefix=?",
                               ("f" * 63 + "Q", mapping.namespace, root.prefix))
            with self.assertRaisesRegex(ValueError, "node is missing or invalid"):
                mapping.get(connection, root, "pending-β-13")

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="omni-graph-index-storage-")
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.nodes = PagedNeuronMetadata(self.directory / "nodes.sqlite3")
        for identifier in ("a", "b", "c"):
            self.nodes[identifier] = {"id": identifier, "activation": 0.5, "uncertainty": 0.2}
        self.edges = _RevisionedSynapses({
            "ab": {"id": "ab", "source_id": "a", "target_id": "b", "effective_weight": 1},
            "cb": {"id": "cb", "source_id": "c", "target_id": "b", "effective_weight": -1},
            "missing": {"id": "missing", "source_id": "a", "target_id": "missing", "effective_weight": 1},
        })
        self.graph = PagedRecallGraph(self.directory, reserve=lambda *_args: True)
        self.addCleanup(self.graph.close)
        self.graph.load(((key, row["source_id"], row["target_id"], row["effective_weight"])
                         for key, row in self.edges.items()), node_exists=lambda key: key in self.nodes,
                        synapse_revision=self.edges.graph_revision, neuron_revision=self.nodes.graph_revision)
        self.edges._recall_graph_observer = self.graph.queue_change
        self.nodes._recall_graph_observer = self.graph.queue_membership_change

    def eligible(self):
        return list(self.graph.connection.execute("SELECT source_id,target_id,level FROM edges ORDER BY ordinal"))

    def test_sign_endpoint_and_delete_deltas_never_scan_the_source_graph(self):
        self.edges["ab"]["effective_weight"] = -1
        self.edges["cb"]["target_id"] = "c"
        del self.edges["missing"]
        with mock.patch.object(self.edges, "items", side_effect=AssertionError("full source scan")), \
             mock.patch.object(self.edges, "values", side_effect=AssertionError("full source scan")):
            self.assertTrue(self.graph.refresh(self.edges, self.nodes))
        self.assertEqual(self.eligible(), [("a", "b", -1), ("c", "c", -1)])
        self.assertEqual(self.graph.eligible_edges, 2)
        self.assertEqual(self.graph.inhibitory_edges, 2)
        self.assertEqual(dict(self.graph.connection.execute("SELECT * FROM incoming")), {"b": 1, "c": 1})

    def test_membership_add_remove_updates_all_and_only_incident_signs(self):
        self.nodes["missing"] = {"id": "missing"}
        self.assertTrue(self.graph.refresh(self.edges, self.nodes))
        self.assertEqual(self.graph.eligible_edges, 3)
        del self.nodes["b"]
        self.assertTrue(self.graph.refresh(self.edges, self.nodes))
        self.assertEqual(self.eligible(), [("a", "missing", 1)])
        self.assertEqual(self.graph.eligible_edges, 1)
        self.nodes["b"] = {"id": "b"}
        self.assertTrue(self.graph.refresh(self.edges, self.nodes))
        self.assertEqual(self.graph.eligible_edges, 3)

    def test_missing_authenticated_delta_or_missed_revision_requires_rebuild(self):
        self.edges["ab"]["effective_weight"] = -1
        self.graph.connection.execute("DELETE FROM authenticated_merkle_nodes")
        self.graph.connection.commit()
        self.assertFalse(self.graph.refresh(self.edges, self.nodes))
        self.assertTrue(self.graph.invalid)

    def test_source_mutation_survives_optional_cache_reserve_failure(self):
        self.graph.reserve = lambda *_args: False
        self.edges["ab"]["effective_weight"] = -1
        self.assertEqual(self.edges["ab"]["effective_weight"], -1)
        self.assertTrue(self.graph.invalid)
        self.assertFalse(self.graph.refresh(self.edges, self.nodes))

    def test_stop_during_refresh_rolls_back_partial_graph_without_requesting_rebuild(self):
        before = self.eligible()
        self.edges["ab"]["effective_weight"] = -1
        self.edges["cb"]["effective_weight"] = 1
        calls = []
        stop = InterruptedError("Stop during a second actual recall delta")
        def reserve(_size, purpose):
            if purpose == "recall graph edge delta":
                calls.append(None)
                if len(calls) == 2:
                    raise stop
            return True
        self.graph.reserve = reserve
        with self.assertRaises(InterruptedError) as caught:
            self.graph.refresh(self.edges, self.nodes)
        self.assertIs(caught.exception, stop)
        self.assertEqual(len(calls), 2)
        self.assertTrue(self.graph.invalid)
        self.assertEqual(self.eligible(), before)
        self.assertEqual(self.edges["ab"]["effective_weight"], -1)
        self.assertEqual(self.edges["cb"]["effective_weight"], 1)

    def test_lost_rollback_ack_does_not_replace_the_original_stop(self):
        self.edges["ab"]["effective_weight"] = -1
        actual = self.graph.connection
        fault = OSError("fixture rollback refusal")
        stop = InterruptedError("original recall Stop")
        class ConnectionView:
            def __getattr__(self, key): return getattr(actual, key)
            def rollback(self): raise fault
        def reserve(_size, purpose):
            if purpose == "recall graph edge delta":
                raise stop
            return True
        self.graph.reserve = reserve
        self.graph.connection = ConnectionView()
        try:
            with self.assertRaises(InterruptedError) as caught:
                self.graph.refresh(self.edges, self.nodes)
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.cleanup_error, fault)
            self.assertIs(stop.cleanup_retirement_owner, self.graph)
            self.assertTrue(self.graph.invalid)
        finally:
            self.graph.connection = actual
            actual.rollback()

    def test_frontier_uses_actual_read_only_index_and_exact_fan_in(self):
        state = PagedRecurrentState(self.directory)
        self.addCleanup(state.close)
        state.use_graph(self.graph)
        state.load_seeds([("a", 0.9), ("c", 0.4)])
        state.settle(slots=1, adaptive_floor=0.05)
        self.assertAlmostEqual(state.activation("b"), 0.13, places=12)
        with self.assertRaisesRegex(Exception, "readonly"):
            state.connection.execute("DELETE FROM graph_index.raw_edges")


class OrdinaryRecallAdmissionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="omni-ordinary-recall-admission-")
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.admissions = []

        def reserve(size, purpose):
            self.admissions.append((size, purpose))
            return True

        index = PagedAssemblyIndex(self.directory / "assemblies.sqlite3", disk_reserve=reserve)
        nodes = PagedNeuronMetadata(self.directory / "nodes.sqlite3")
        nodes["a"] = {"id": "a"}
        nodes["b"] = {"id": "b"}
        self.source = object.__new__(NeuralSubstrate)
        self.source.assemblies = SimpleNamespace(index=index)
        self.source.neurons = nodes
        self.source.synapses = _RevisionedSynapses({
            "ab": {"id": "ab", "source_id": "a", "target_id": "b", "effective_weight": 1},
            "ba": {"id": "ba", "source_id": "b", "target_id": "a", "effective_weight": -1},
        })

        def remove_graph():
            current = getattr(self.source, "_paged_recall_graph", None)
            if current is not None:
                current[1].close()

        self.addCleanup(remove_graph)

    @staticmethod
    def rows(graph):
        return list(graph.connection.execute("SELECT edge_id,level FROM raw_edges ORDER BY ordinal"))

    def test_refresh_and_mutation_journal_do_not_use_a_completed_request_stop(self):
        retired_stop = InterruptedError("the first request was stopped")
        retire = False
        first_polls, second_polls = [], []

        def first_cancelled():
            first_polls.append(None)
            if retire:
                raise retired_stop
            return False

        def second_cancelled():
            second_polls.append(None)
            return False

        graph = self.source._prepare_paged_recall_graph(cancelled=first_cancelled)
        self.addCleanup(graph.close)
        self.source.synapses["ab"]["effective_weight"] = -1
        first_count = len(first_polls)
        retire = True
        reused = self.source._prepare_paged_recall_graph(cancelled=second_cancelled)
        self.assertIs(reused, graph)
        self.assertEqual(len(first_polls), first_count)
        self.assertEqual(len(second_polls), 1)
        self.assertEqual(self.rows(graph), [("ab", -1), ("ba", -1)])

        # An edit after recall still reserves against the graph's own disk
        # authority, but must not poll either request's completed Stop.
        self.admissions.clear()
        self.source.synapses["ba"]["effective_weight"] = 1
        self.assertIn("recall graph change journal", [purpose for _, purpose in self.admissions])
        self.assertEqual(len(second_polls), 1)
        self.assertEqual(len(first_polls), first_count)
        self.assertFalse(graph.invalid)
        self.assertIs(self.source._prepare_paged_recall_graph(), graph)
        self.assertEqual(self.rows(graph), [("ab", -1), ("ba", 1)])

    def test_current_stop_rolls_back_an_actual_refresh_and_allows_a_fresh_recall(self):
        graph = self.source._prepare_paged_recall_graph(cancelled=lambda: False)
        self.addCleanup(graph.close)
        old_path = graph.path
        old_rows = self.rows(graph)
        self.source.synapses["ab"]["effective_weight"] = -1
        self.source.synapses["ba"]["effective_weight"] = 1
        polls = []
        stop = InterruptedError("Stop in the second request, during its second SQLite delta")

        def second_cancelled():
            polls.append(None)
            if len(polls) == 2:
                raise stop
            return False

        with self.assertRaises(InterruptedError) as caught:
            self.source._prepare_paged_recall_graph(cancelled=second_cancelled)
        self.assertIs(caught.exception, stop)
        self.assertEqual(len(polls), 2)
        self.assertTrue(graph.invalid)
        self.assertEqual(self.rows(graph), old_rows)
        self.assertEqual(self.source.synapses["ab"]["effective_weight"], -1)
        self.assertEqual(self.source.synapses["ba"]["effective_weight"], 1)
        self.assertEqual(self.source._paged_recall_graph[1].path, old_path)

        rebuilt = self.source._prepare_paged_recall_graph(cancelled=lambda: False)
        self.addCleanup(rebuilt.close)
        self.assertIsNot(rebuilt, graph)
        self.assertEqual(self.rows(rebuilt), [("ab", -1), ("ba", 1)])
        rebuilt.close()
        graph.close()
        self.assertFalse(old_path.exists())
        self.assertFalse(rebuilt.path.exists())


if __name__ == "__main__":
    unittest.main()
