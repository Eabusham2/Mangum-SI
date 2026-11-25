"""Real tiny owned SQL files and allocation receipts, not a brain workload."""
import importlib
import threading
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_owned_sql_scratch_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
P = importlib.import_module(PACKAGE + ".ultra_substrate_paging")
Q = importlib.import_module(PACKAGE + ".ultra_sql_scratch")
H = importlib.import_module(PACKAGE + ".ultra_temporal")
G = importlib.import_module(PACKAGE + ".paged_recall_graph")
F = importlib.import_module(PACKAGE + ".paged_recurrent_spreading")
I = importlib.import_module(PACKAGE + ".paged_idle_selection")
W = importlib.import_module(PACKAGE + ".paged_assembly_view")
V = importlib.import_module(PACKAGE + ".paged_assembly_vector_view")


class Cases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-sql-owned-"); self.addCleanup(self.temp.cleanup)
        self.held, self.sequence, self.fail = {}, 0, False
        def reserve(size, purpose):
            self.sequence += 1; self.held[self.sequence] = (size, purpose); return self.sequence
        def release(token):
            if self.fail:
                self.fail = False; raise OSError("inert scratch release fault")
            self.held.pop(token)
        binding = dict(format="omni-ultra-metadata-source", version=1, owner="fixture:scratch",
            profile="ultra-neural-substrate-1", kind="live", source={"session": "fixture"}, signature="fixture",
            contentSha256="0" * 64, counts=dict(neurons=0, vectors=0, assemblies=0, synapses=0))
        self.cache = P.UltraMetadataCache(Path(self.temp.name).resolve(), "fixture:scratch", 16, 19, binding,
            resources=H.ResourceHooks(reserve, release))
        self.addCleanup(self.cleanup)
    def cleanup(self):
        self.fail = False
        self.cache.retry_cleanup(); self.cache.close()
        self.assertEqual(self.held, {})
    def scratch(self):
        owner = self.cache.create_scratch("recurrent-frontier")
        owner.connection.execute("CREATE TABLE sample(id INTEGER PRIMARY KEY,value TEXT)")
        owner.finish_initialization()
        return owner

    def test_exclusive_file_lifetime_and_pin_survive_parent_retirement(self):
        owner = self.scratch(); pin = owner.pin()
        owner.admit_write(65536, "inert row")
        owner.connection.execute("INSERT INTO sample VALUES(1,'retained')"); owner.connection.commit()
        self.assertFalse(self.cache.close())
        self.assertEqual(owner.connection.execute("SELECT value FROM sample").fetchone()[0], "retained")
        self.assertTrue(owner.path.exists())
        pin.release(); self.assertTrue(owner._closed); self.assertTrue(self.cache._closed)

    def test_native_shared_ledger_accounts_each_actual_file_and_retires_it(self):
        module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        ledger = module.SharedResourceLedger(Path(self.temp.name) / "ledger.sqlite3")
        ledger.register_owner("fixture:scratch", 32 * 1024 * 1024)
        self.cache.reserve_spill = lambda size, purpose: ledger.reserve("fixture:scratch", "spill", size)
        owner = self.scratch(); owner.admit_write(65536, "fixture append")
        owner.connection.execute("INSERT INTO sample VALUES(1,?)", ("x" * 8192,)); owner.commit()
        self.assertEqual(ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], owner.path.stat().st_blocks * 512)
        owner.close(); ledger.reconcile_owner("fixture:scratch")
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_failed_release_after_file_unlink_has_retryable_exact_owner(self):
        owner = self.scratch(); self.fail = True
        with self.assertRaises(Q.UltraScratchCleanupError) as caught: owner.close()
        self.assertIs(caught.exception.retirement_owner, owner)
        self.assertTrue(self.held); self.assertFalse(owner._closed)
        owner.retry_cleanup(); self.assertTrue(owner._closed)
        self.assertFalse(owner.directory.exists())

    def test_unknown_file_blocks_cleanup_without_removing_any_owned_file(self):
        owner = self.scratch(); addition = owner.directory / "caller-note.txt"
        addition.write_text("preserve fixture evidence")
        with self.assertRaises(ValueError): owner.close()
        self.assertEqual(addition.read_text(), "preserve fixture evidence"); self.assertTrue(owner.path.exists())
        addition.unlink(); owner.close()

    def test_dependency_pin_keeps_graph_file_until_frontier_retires(self):
        graph = self.cache.create_scratch("recall-graph"); graph.finish_initialization()
        frontier = self.scratch(); frontier.hold_dependency(graph.pin())
        result_pin = frontier.pin()
        self.assertFalse(graph.close()); self.assertFalse(frontier.close())
        self.assertTrue(graph.path.exists()); result_pin.release()
        self.assertTrue(frontier._closed); self.assertTrue(graph._closed)

    def test_post_commit_accounting_failure_keeps_owned_file_and_retry(self):
        owner = self.scratch(); owner.admit_write(65536, "fixture pending")
        owner.connection.execute("INSERT INTO sample VALUES(1,'value')")
        original = owner._commit_files
        with patch.object(owner, "_commit_files", side_effect=OSError("inert post-commit file fault")):
            with self.assertRaises(Q.UltraScratchCleanupError): owner.commit()
        self.assertEqual(owner.connection.execute("SELECT value FROM sample").fetchone()[0], "value")
        owner.retry_cleanup(); owner.close()

    def test_failed_reader_release_stays_owned_even_if_caller_drops_its_pin(self):
        owner = self.scratch(); pin = owner.pin()
        self.fail = True
        with self.assertRaises(Q.UltraScratchCleanupError) as caught: pin.release()
        self.assertIs(caught.exception.retirement_owner, owner)
        self.assertEqual(owner._pins, 1); self.assertTrue(owner._closing_pins)
        owner.retry_cleanup()
        self.assertEqual(owner._pins, 0); self.assertFalse(owner._closing_pins)
        owner.close()

    def test_sql_cancellation_reports_original_error_during_execute_and_cursor_steps(self):
        owner = self.scratch()
        statement = "WITH RECURSIVE records(n) AS (VALUES(0) UNION ALL SELECT n+1 FROM records WHERE n<200000) "
        owner.set_cancelled(lambda: True)
        with self.assertRaises(InterruptedError): owner.connection.execute(statement + "SELECT SUM(n) FROM records").fetchone()
        owner.set_cancelled(None)
        self.assertEqual(owner.connection.execute("SELECT COUNT(*) FROM sample").fetchone()[0], 0)
        cursor = owner.connection.execute(statement + "SELECT n FROM records")
        owner.set_cancelled(lambda: True)
        with self.assertRaises(InterruptedError): cursor.fetchall()
        owner.set_cancelled(None)
        self.assertEqual(list(owner.connection.execute("SELECT 1")), [(1,)])
        owner.close()

    def test_progress_callback_and_other_source_admissions_cannot_reenter_owned_files(self):
        owner = self.scratch()
        source = types.SimpleNamespace(_lock=threading.RLock(), _admitting=False)
        self.cache.attention = types.SimpleNamespace(source=source)
        pin = owner.pin(); attempts = []
        def check():
            for operation in (owner.close, owner.pin, pin.release, owner.retry_cleanup,
                    lambda: owner.admit_write(4096, "forbidden callback"), self.cache.close,
                    self.cache.retry_cleanup, self.cache.pin_reader,
                    lambda: self.cache.create_scratch("idle-query"),
                    lambda: owner.connection.execute("DELETE FROM sample")):
                with self.assertRaises(RuntimeError): operation()
                attempts.append(True)
            return False
        owner.set_cancelled(Q._SourceCancellation(source, check))
        owner.connection.execute("WITH RECURSIVE r(n) AS (VALUES(0) UNION ALL SELECT n+1 FROM r WHERE n<1500) SELECT SUM(n) FROM r").fetchone()
        self.assertGreater(len(attempts), 0)
        source._admitting = True
        try:
            for operation in (owner.close, owner.pin, pin.release, owner.retry_cleanup,
                    lambda: owner.connection.execute("SELECT 1")):
                with self.assertRaises(RuntimeError): operation()
        finally: source._admitting = False
        owner.set_cancelled(None); pin.release(); owner.close()

    def test_owned_recurrent_contraction_matches_native_values_and_uses_no_temp_sort_plans(self):
        edges = [("first", "a", "x", 26), ("second", "b", "x", 1), ("third", "c", "x", -26),
            ("overlap", "x", "a", 3), ("inhibit", "x", "b", -2), ("parallel", "a", "x", -25),
            ("loop", "b", "c", 1)]
        identifiers = {value for edge in edges for value in edge[1:3]}
        native_graph = G.PagedRecallGraph(Path(self.temp.name) / "native", reserve=lambda *_: True, strength_levels=26)
        owned_graph = G.PagedRecallGraph(Path(self.temp.name) / "unused", reserve=lambda *_: True, strength_levels=26,
            scratch_owner_factory=self.cache.create_scratch)
        native = F.PagedRecurrentState(Path(self.temp.name) / "native", strength_levels=26)
        owned = F.PagedRecurrentState(Path(self.temp.name) / "unused", strength_levels=26,
            scratch_owner_factory=self.cache.create_scratch)
        try:
            for graph in (native_graph, owned_graph):
                graph.load(edges, node_exists=identifiers.__contains__, synapse_revision=0, neuron_revision=0)
            seeds = [("c", -1.), ("a", 1.), ("b", 1e-16)]
            for frontier, graph in ((native, native_graph), (owned, owned_graph)):
                frontier.use_graph(graph); frontier.load_seeds(seeds)
            statements = []
            owned.connection.set_trace_callback(statements.append)
            native.settle(slots=8, adaptive_floor=.01); owned.settle(slots=8, adaptive_floor=.01)
            owned.connection.set_trace_callback(None)
            self.assertEqual(list(owned.iter_activation()), list(native.iter_activation()))
            for field in ("rounds", "convergence_delta", "active_count", "inhibitory_signals", "suppressed_seeds"):
                self.assertEqual(getattr(owned, field), getattr(native, field), field)
            selects = set(statement for statement in statements if statement.lstrip().upper().startswith(("SELECT", "INSERT")))
            selects.add("SELECT node_id,value FROM activation ORDER BY value DESC,node_id")
            for statement in selects:
                plan = owned.connection.execute("EXPLAIN QUERY PLAN " + statement, (0,) * statement.count("?")).fetchall()
                self.assertFalse(any("TEMP" in row[3].upper() for row in plan), (statement, plan))
        finally:
            owned.close(); native.close(); owned_graph.close(); native_graph.close()

    def test_owned_graph_refresh_preserves_sql_progress_stop_and_retires_escrow(self):
        module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        ledger = module.SharedResourceLedger(Path(self.temp.name) / "recall-stop-ledger.sqlite3")
        ledger.register_owner("fixture:scratch", 32 * 1024 * 1024)
        self.cache.reserve_spill = lambda size, purpose: ledger.reserve("fixture:scratch", "spill", size)
        graph = G.PagedRecallGraph(Path(self.temp.name) / "unused", reserve=lambda *_: True, strength_levels=26,
                                  scratch_owner_factory=self.cache.create_scratch)
        owner = graph._file_owner
        stop = InterruptedError("physical SQLite progress Stop during graph refresh")
        events = []
        def cancel():
            events.append(True)
            if len(events) == 1:
                raise stop
            return False
        try:
            graph.load([("edge", "a", "b", 1)], node_exists=lambda _name: True,
                       synapse_revision=0, neuron_revision=0)
            graph.queue_membership_change(("a",), 1)
            self.assertFalse(graph.invalid)
            owner.set_cancelled(cancel)
            # Keep the real handler and SQLite, but force frequent callbacks
            # in this one-edge fixture rather than relying on a large graph.
            owner.connection.set_progress_handler(owner._progress, 1)
            with self.assertRaises(InterruptedError) as caught:
                graph.refresh(types.SimpleNamespace(graph_revision=0), types.SimpleNamespace(graph_revision=1))
            self.assertIs(caught.exception, stop)
            self.assertTrue(graph.invalid)
            self.assertTrue(events)
        finally:
            owner.set_cancelled(None)
            graph.close()
        self.assertFalse(graph.path.exists())
        ledger.reconcile_owner("fixture:scratch")
        self.assertEqual(ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_owned_recalled_result_is_usable_after_primary_cache_retirement(self):
        state = F.PagedRecurrentState(Path(self.temp.name) / "unused", strength_levels=26,
            scratch_owner_factory=self.cache.create_scratch)
        state.append_recalled(dict(assembly_id="fixture", score=.5, neuron_ids=["a", "b"]))
        result = state.recalled(); self.addCleanup(result.close)
        state.close(); self.assertFalse(self.cache.close())
        self.assertEqual(result[0]["neuron_ids"], ["a", "b"])
        self.assertEqual(result[:], [dict(assembly_id="fixture", score=.5, neuron_ids=["a", "b"])])
        result.close(); self.assertTrue(self.cache._closed)

    def test_owned_idle_ranking_uses_indexed_order_and_matches_all_eligible_rows(self):
        class Shell: pass
        memory = Shell(); cache = self.cache
        memory.assemblies, memory.neurons, memory.neuron_vectors = W.PagedAssemblyView(cache.index), cache.neurons, cache.vectors
        memory.assembly_vectors = V.PagedAssemblyVectorView(cache.index, cache.vectors)
        memory.attention_legacy_raw_active, memory.attention_active_neuron_ids = True, set()
        for number in range(260):
            identifier = "fixture-%04d" % number
            cache.neurons[identifier] = dict(id=identifier, activation=(number % 9) / 9., uncertainty=(number % 5) / 5., exposures=number % 11)
            cache.vectors.append_row_payload(identifier, cache.vectors._initial_payload(b"\xaa" * 4, 16))
            memory.assemblies.append(dict(id=identifier, fingerprint=identifier, neuron_ids=[], importance=(number % 13) / 13., rehearsals=number % 7))
        selector = I.PagedIdleSelector(memory); self.addCleanup(selector.close)
        statements = []; selector.connection.set_trace_callback(statements.append)
        actual = [row["id"] for row in selector.select(9)]
        selector.connection.set_trace_callback(None)
        def score(row):
            node = cache.neurons[row["id"]]
            return node["activation"] * .35 + row["importance"] * .30 + node["uncertainty"] * .20 + 1. / (1. + row["rehearsals"]) * .15
        records = list(memory.assemblies)
        expected = [record["id"] for _, record in sorted(enumerate(records), key=lambda item: (-score(item[1]), item[0]))[:9]]
        self.assertEqual(actual, expected)
        for statement in set(value for value in statements if value.lstrip().upper().startswith(("SELECT", "INSERT"))):
            plan = selector.connection.execute("EXPLAIN QUERY PLAN " + statement, (0,) * statement.count("?")).fetchall()
            self.assertFalse(any("TEMP" in row[3].upper() for row in plan), (statement, plan))


if __name__ == "__main__": unittest.main()
