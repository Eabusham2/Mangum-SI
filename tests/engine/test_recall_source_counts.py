"""Real SQLite/resource ownership checks, with no brain or training."""
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

from omni_core.offload import ResourcePolicy
from omni_core.paged_recall_graph import PagedRecallGraph
from omni_core.recall_source_counts import OrdinaryRecallSourceCountsCleanupError, build_ordinary_source_counts
from omni_core.shared_resource_ledger import SharedResourceLedger


class OrdinaryRecallSourceCountsTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory(prefix="omni-ordinary-source-counts-")
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.graph = PagedRecallGraph(self.root, reserve=lambda *_: True)
        self.addCleanup(self.graph.close)
        edges = tuple((f"edge-{idx}", "a", "b", -1 if idx % 3 else 2) for idx in range(516))
        self.graph.load((*edges, ("self", "b", "b", 2), ("missing", "a", "x", -1)),
            node_exists={"a", "b"}.__contains__, synapse_revision=1, neuron_revision=2)

    def policy(self, maximum=2 * 1024 * 1024):
        ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        policy = ResourcePolicy(self.root, shared_resource_owner_id="ordinary-counts-fixture",
            shared_storage_pool_bytes=maximum, shared_ledger=ledger, include_accelerator_memory=False,
            execution_device="cpu")
        status = policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"] or status["diskPressure"]:
            self.skipTest("host cannot verify the bounded real fixture")
        return policy, ledger

    def test_counts_are_exact_and_separately_charged_until_close(self):
        policy, ledger = self.policy()
        before = self.graph.path.stat()
        owner = build_ordinary_source_counts(self.graph, policy)
        self.assertIsNotNone(owner)
        self.addCleanup(owner.close)
        self.assertTrue(owner.valid(self.graph))
        self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertEqual(ledger.status()["pendingSpillBytes"], 0)
        connection = sqlite3.connect(owner.path.as_uri() + "?mode=ro", uri=True)
        try:
            self.assertEqual(connection.execute("SELECT * FROM exact_outgoing ORDER BY source_id").fetchall(),
                [("a", 172, 344), ("b", 1, 0)])
        finally:
            connection.close()
        after = self.graph.path.stat()
        self.assertEqual((before.st_ino, before.st_size, before.st_mtime_ns),
                         (after.st_ino, after.st_size, after.st_mtime_ns))
        owner.close()
        self.assertFalse(owner.path.exists())
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertFalse(owner.valid(self.graph))

    def test_resource_refusal_keeps_the_original_graph_and_leaves_no_optional_file(self):
        policy, ledger = self.policy(maximum=4096)
        self.assertIsNone(build_ordinary_source_counts(self.graph, policy))
        self.assertFalse(tuple(self.graph.path.parent.glob(".source-counts-*")))
        self.assertFalse(self.graph.invalid)
        self.assertEqual(self.graph.eligible_edges, 517)
        status = ledger.status()
        self.assertEqual((status["physicalSpillUsageBytes"], status["pendingSpillBytes"]), (0, 0))

    def test_completed_counter_cannot_follow_a_new_epoch_or_a_handle_escape(self):
        policy, _ledger = self.policy()
        owner = build_ordinary_source_counts(self.graph, policy)
        self.assertIsNotNone(owner)
        self.addCleanup(owner.close)
        self.graph.queue_change("edge-5", 2)
        self.assertFalse(owner.valid(self.graph))
        self.assertIsNone(build_ordinary_source_counts(self.graph, policy))
        # Even an otherwise equivalent revision may no longer admit the fast
        # proof once a raw application/observer handle escaped.
        self.graph.connection
        self.assertIsNone(build_ordinary_source_counts(self.graph, policy))

    def test_uncommitted_graph_is_never_a_sidecar_source_even_when_totals_match(self):
        policy, ledger = self.policy()
        self.graph._replace("edge-0", "b", "a", 2, node_exists={"a", "b"}.__contains__)
        self.assertTrue(self.graph._connection.in_transaction)
        self.assertEqual(self.graph.eligible_edges, 517)
        self.assertEqual(self.graph.inhibitory_edges, 344)
        self.assertIsNone(build_ordinary_source_counts(self.graph, policy))
        self.assertFalse(tuple(self.graph.path.parent.glob(".source-counts-*")))
        self.assertEqual(ledger.status()["pendingSpillBytes"], 0)

    def test_stop_inside_sqlite_progress_is_not_mistaken_for_optional_refusal(self):
        policy, ledger = self.policy()
        stop = InterruptedError("original recall Stop")
        observed = []
        def stopped():
            if sys._getframe(2).f_code.co_name == "progress":
                observed.append(True)
                raise stop
            return False
        with self.assertRaises(InterruptedError) as caught:
            build_ordinary_source_counts(self.graph, policy, stopped=stopped)
        self.assertIs(caught.exception, stop)
        self.assertEqual(observed, [True])
        self.assertFalse(tuple(self.graph.path.parent.glob(".source-counts-*")))
        self.assertFalse(self.graph.invalid)
        status = ledger.status()
        self.assertEqual((status["physicalSpillUsageBytes"], status["pendingSpillBytes"]), (0, 0))

    def test_lost_native_close_ack_keeps_the_same_retirement_lease(self):
        policy, ledger = self.policy()
        owner = build_ordinary_source_counts(self.graph, policy)
        self.assertIsNotNone(owner)
        self.addCleanup(owner.close)
        failure = OSError("mock refusal to acknowledge exact backing close")
        with patch.object(ledger, "backing_closed", side_effect=failure):
            with self.assertRaises(OrdinaryRecallSourceCountsCleanupError) as caught:
                owner.close()
            self.assertIs(caught.exception.retirement_owner, owner)
            self.assertIs(caught.exception.cleanup_error, failure)
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertFalse(owner.path.exists())
        self.assertFalse(owner.valid(self.graph))
        owner.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_void_native_close_without_ledger_retirement_is_not_an_ack(self):
        policy, ledger = self.policy()
        owner = build_ordinary_source_counts(self.graph, policy)
        self.assertIsNotNone(owner)
        disk = owner._disk
        self.addCleanup(owner.close)
        with patch.object(ledger, "backing_closed", return_value=None):
            with self.assertRaises(OrdinaryRecallSourceCountsCleanupError) as caught:
                owner.close()
            self.assertIs(caught.exception.retirement_owner, owner)
            self.assertIs(owner._disk, disk)
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
        owner.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_lost_rmdir_ack_retries_only_the_actual_directory_and_quota(self):
        policy, ledger = self.policy()
        owner = build_ordinary_source_counts(self.graph, policy)
        self.assertIsNotNone(owner)
        self.addCleanup(owner.close)
        directory = owner.path.parent
        failure = OSError("mock lost acknowledgement after original rmdir")
        original = Path.rmdir
        def rmdir(path):
            original(path)
            if path == directory:
                raise failure
        with patch.object(Path, "rmdir", new=rmdir):
            with self.assertRaises(OrdinaryRecallSourceCountsCleanupError) as caught:
                owner.close()
        self.assertIs(caught.exception.retirement_owner, owner)
        self.assertIs(caught.exception.cleanup_error, failure)
        self.assertFalse(directory.exists())
        self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
        owner.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__":
    unittest.main()
