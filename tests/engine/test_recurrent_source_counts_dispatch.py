"""Ordinary SQLite frontiers and their real local quotas; no model or training."""
from pathlib import Path
import random
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from omni_core.offload import ResourcePolicy
from omni_core.paged_recall_graph import PagedRecallGraph
from omni_core.paged_recurrent_spreading import PagedRecurrentState
from omni_core.shared_resource_ledger import SharedResourceLedger


class RecallSourceCountDispatchCases(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="ordinary-count-reader-"))).resolve()
        self.quota = SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = ResourcePolicy(self.root, execution_device="cpu", include_accelerator_memory=False,
            shared_ledger=self.quota, shared_resource_owner_id="recurrent-counts", shared_storage_pool_bytes=16 << 20,
            device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": True,
                "autoIncreaseStorage": False, "storageDirectories": []})
        status = self.policy.status(fresh_memory_sample=True)
        if status.get("memoryPressure") or not status.get("ramAdmissionVerified"):
            self.skipTest("real native RAM admission unavailable")
        self.graph = PagedRecallGraph(self.root, reserve=self.check)
        self.addCleanup(self.graph.close)
        rng = random.Random(57841)
        self.nodes = tuple("n%03d" % i for i in range(12))
        self.membership = set(self.nodes)
        edges = [("edge%d" % i, rng.choice(self.nodes), rng.choice(self.nodes + ("absent",)),
                  rng.choice((-16, -1, 3, 8))) for i in range(100)]
        self.first = edges[0]
        self.graph.load(edges, node_exists=self.membership.__contains__, synapse_revision=1, neuron_revision=2)
        self.seeds = (("n000", -.6), ("n003", .7), ("n004", -0.0), ("n005", 1e-12))

    def check(self, size, label):
        self.policy.require_disk(size, label)
        return True

    def state(self, reserve=None):
        state = PagedRecurrentState(self.root, reserve=reserve if reserve is not None else self.check)
        self.addCleanup(state.close)
        state.use_graph(self.graph)
        state.load_seeds(self.seeds)
        return state

    @staticmethod
    def proof(state):
        return ([(name, struct.pack("<d", value)) for name, value in state.iter_activation()],
            struct.pack("<d", state.convergence_delta), state.rounds, state.inhibitory_signals,
            state.active_count, state.eligible_edges, state.inhibitory_edges, state.suppressed_seeds)

    def run_counted(self, state):
        state.settle(slots=6, adaptive_floor=.075, _source_counts_policy=self.policy)
        self.assertGreater(state.count_round_reads, 0)
        self.assertIsNone(state._count_reader)
        self.assertIsNone(self.graph._counts_borrower)
        self.assertIn("graph_index", [row[1] for row in state._connection.execute("PRAGMA database_list")])
        self.assertNotIn("omni_recall_counts", [row[1] for row in state._connection.execute("PRAGMA database_list")])

    def test_owned_reader_keeps_float_bits_round_count_and_original_reservations(self):
        admission = {"base": [], "counts": []}
        def logging(key):
            def reserve(size, label):
                admission[key].append((size, label))
                return self.check(size, label)
            return reserve
        literal, optimized = self.state(logging("base")), self.state(logging("counts"))
        literal.settle(slots=6, adaptive_floor=.075)
        self.assertIsNone(self.graph._source_counts)
        self.run_counted(optimized)
        self.assertEqual(self.proof(literal), self.proof(optimized))
        self.assertEqual(admission["base"], admission["counts"])
        self.assertGreater(self.quota.status()["physicalSpillUsageBytes"], 0)
        path = self.graph._source_counts.path
        self.assertTrue(path.exists())
        literal.close(); optimized.close(); self.graph.close()
        self.assertFalse(path.exists())
        self.assertEqual(self.quota.status()["physicalSpillUsageBytes"], 0)

    def test_real_source_change_discards_old_count_backing_before_next_borrow(self):
        one = self.state()
        self.run_counted(one); one.close()
        prior = self.graph._source_counts
        path = prior.path
        identity, source, target, weight = self.first
        self.graph._replace(identity, source, target, -weight, node_exists=self.membership.__contains__)
        self.graph._connection.commit()  # Normal private graph write, not an external handle borrow.
        self.assertFalse(prior.valid(self.graph))
        literal, another = self.state(), self.state()
        literal.settle(slots=6, adaptive_floor=.075)
        self.run_counted(another)
        self.assertIsNot(self.graph._source_counts, prior)
        self.assertFalse(path.exists())
        self.assertEqual(self.proof(literal), self.proof(another))

    def test_late_existing_capacity_callback_can_expose_original_sql_and_forces_fallback(self):
        baseline = self.state()
        baseline.settle(slots=6, adaptive_floor=.075)
        statements = []
        def reserve(size, label):
            if label == "recurrent settling disk round" and not statements:
                observed.connection.set_trace_callback(statements.append)
            return self.check(size, label)
        observed = self.state(reserve)
        observed.settle(slots=6, adaptive_floor=.075, _source_counts_policy=self.policy)
        self.assertEqual(observed.count_round_reads, 1)  # Only the lookup before that callback.
        self.assertTrue(any("a.value*e.level<0" in query for query in statements))
        self.assertEqual(self.proof(baseline), self.proof(observed))
        self.assertIsNone(self.graph._counts_borrower)

    def test_round_stop_survives_count_retirement_without_retrying_original_round(self):
        count, stop = [], InterruptedError("original recall reserve stopped")
        def reserve(size, label):
            if label == "recurrent settling disk round": count.append(size); raise stop
            return self.check(size, label)
        state = self.state(reserve)
        with self.assertRaises(InterruptedError) as error:
            state.settle(slots=6, adaptive_floor=.075, _source_counts_policy=self.policy)
        self.assertIs(error.exception, stop)
        self.assertEqual(len(count), 1)
        self.assertEqual(state.rounds, 0)
        self.assertEqual(state.count_round_reads, 1)
        self.assertIsNone(state._count_reader)
        self.assertIsNone(self.graph._counts_borrower)

    def test_automatic_candidate_never_builds_below_the_real_outgoing_floor(self):
        from omni_core.recall_source_counts import AUTO_OUTGOING_FLOOR
        literal, maybe = self.state(), self.state()
        literal.settle(slots=6, adaptive_floor=.075)
        maybe.settle(slots=6, adaptive_floor=.075, _source_counts_policy=self.policy,
            _automatic_outgoing_floor=AUTO_OUTGOING_FLOOR)
        self.assertEqual(self.proof(literal), self.proof(maybe))
        self.assertEqual(maybe.count_round_reads, 0)
        self.assertIsNone(self.graph._source_counts)
        self.assertIsNone(maybe._count_reader)

    def test_readonly_count_attachment_does_not_change_actual_float_drive_opcode_program(self):
        from omni_core.paged_recurrent_spreading import _OrdinaryCountReader
        state = self.state()
        # Check the SQL constant the ordinary loop actually executes, not a
        # text duplicate that could drift away from the production query.
        sql, = (item for item in state._settle_ordinary.__code__.co_consts
            if isinstance(item, str) and item.startswith("INSERT INTO drives SELECT"))
        before = state._connection.execute("EXPLAIN " + sql).fetchall()
        reader = state._count_reader = _OrdinaryCountReader(state, self.graph, self.policy, automatic=False)
        try:
            self.assertTrue(reader.open(stopped=None))
            self.assertEqual(state._connection.execute("EXPLAIN " + sql).fetchall(), before)
        finally:
            state._retire_count_reader()

    def test_failed_reader_ram_ack_is_retained_for_explicit_retry_after_detach(self):
        failures, restore = [], []
        refusal = OSError("ordinary reader lease release refused")
        def reserve(size, label):
            if label == "recurrent settling disk round" and not restore:
                lease = state._count_reader.ram
                restore.append((lease, lease.release))
                def reject(): failures.append(1); raise refusal
                lease.release = reject
            return self.check(size, label)
        state = self.state(reserve)
        try:
            with self.assertRaises(OSError) as error:
                state.settle(slots=6, adaptive_floor=.075, _source_counts_policy=self.policy)
            self.assertIs(error.exception, refusal)
            self.assertEqual(failures, [1])
            self.assertIsNone(self.graph._counts_borrower)
            self.assertFalse(state._count_reader.attached)
            self.assertIs(state._count_reader.ram, restore[0][0])
        finally:
            for lease, release in restore: lease.release = release
        state.close()
        self.assertTrue(state.closed)
        self.assertIsNone(state._count_reader)

    def test_substrate_shutdown_keeps_exact_graph_if_count_backing_release_fails(self):
        from omni_core.recall_source_counts import OrdinaryRecallSourceCountsCleanupError
        from omni_core.vsa import NeuralSubstrate
        state = self.state()
        self.run_counted(state)
        counted = self.graph._source_counts
        disk = counted._disk
        undo = disk.backing_closed
        expected = OSError("actual count-file release interrupted")
        authored = ((id(self.graph),), self.graph)
        host = SimpleNamespace(neurons=SimpleNamespace(), synapses=SimpleNamespace(),
            _last_recall_paged_state=state, _paged_recall_graph=authored)
        def fail(): raise expected
        disk.backing_closed = fail
        try:
            with self.assertRaises(OrdinaryRecallSourceCountsCleanupError) as refused:
                NeuralSubstrate.release_paged_recall_scratch(host)
            self.assertIs(refused.exception.retirement_owner, counted)
            self.assertIs(refused.exception.cleanup_error, expected)
            self.assertIsNone(host._last_recall_paged_state)
            self.assertIs(host._paged_recall_graph, authored)
        finally: disk.backing_closed = undo
        NeuralSubstrate.release_paged_recall_scratch(host)
        self.assertIsNone(host._paged_recall_graph)
        self.assertEqual(self.quota.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__": unittest.main()
