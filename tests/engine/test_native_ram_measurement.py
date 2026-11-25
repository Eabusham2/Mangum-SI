"""Actual policy/Store trace controls, no native model or brain checkpoint."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from omni_core import brain as B, model as M, offload as O
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.ultra_host_resources import UltraHostResources
from omni_core.ultra_state_store import UltraStateStore
from native_ram_measurement import NativeRamMeasurement, NativeRamMeasurementDeferred, NativeRamFamilyGuardExceeded


class ActualRamMeasurementCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        for owner in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("no full constructor")))
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="native-ram-trace-"))).resolve()
        self.ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation", execution_device="cpu",
            ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB, shared_resource_owner_id="actual-ram-trace",
            shared_storage_pool_bytes=64 * O.MIB, shared_ledger=self.ledger)
        self.policy._adaptive_disk_reserve = lambda _total: O.GIB
        self.assertIsNone(self.policy.reading_provider)
        self.trace = NativeRamMeasurement(self.policy, self.root / "ram-trace.jsonl")
        self.stack.callback(self.trace.close)
        self.targets = (self.policy.reserve_ram.__func__, self.policy.status.__func__)

    def profile(self, operation):
        original = sys.getprofile()
        sys.setprofile(self.trace.observe)
        try: return operation()
        finally: sys.setprofile(original)

    def rows(self):
        self.trace.close()
        self.assertEqual((self.policy.reserve_ram.__func__, self.policy.status.__func__), self.targets)
        return [json.loads(line) for line in (self.root / "ram-trace.jsonl").read_text().splitlines()]

    def test_actual_store_preflight_and_every_real_reserve_status_are_measured_without_replacement(self):
        resources = UltraHostResources(self.policy); self.stack.callback(resources.close)
        store = UltraStateStore(self.root / "numeric-store", "numeric-data-only", metadata_budget_bytes=65536,
            payload_budget_bytes=65536, chunk_bytes=4096, reserve=resources.reserve_ram,
            reserve_spill=resources.reserve_spill)
        self.stack.callback(store.close)
        pointer = self.profile(lambda: store.save({"kind": "inert numeric data", "n": 2, "raw": b"abc"}, 0))
        self.assertEqual(store.load(pointer, lazy=False), {"kind": "inert numeric data", "n": 2, "raw": b"abc"})
        rows = self.rows()
        estimates = [row for row in rows if row["event"] == "actual-store-preflight-return"]
        self.assertEqual(len(estimates), 1)
        expected = estimates[0]["actualEstimateBytes"] * 32 + 4096 + 4096
        self.assertEqual(estimates[0]["encodingRequestBytes"], expected)
        aggregate = rows[-1]
        self.assertEqual(aggregate["event"], "measurement-final-aggregate")
        self.assertGreaterEqual(aggregate["counters"]["actualLeaseReturns"], 1)
        self.assertEqual(aggregate["counters"]["pressureStatusReturns"], 0)
        self.assertGreaterEqual(aggregate["statusScalarMaxima"]["estimatedRamBytes"], expected)
        self.assertGreaterEqual(aggregate["quotaScalarMaxima"]["ramEscrowBytes"], 262144)

    def test_actual_selected_ceiling_refusal_preserves_original_status_and_no_lease(self):
        self.ledger.set_ram_ceiling(0)  # real explicit test selection, no invented OS reading
        with self.assertRaises(O.NeuralStateResourcePause) as caught:
            self.profile(lambda: self.policy.reserve_ram(4096, "controlled known pre-admission refusal"))
        self.assertIs(caught.exception.status["memoryPressure"], True)
        rows = self.rows()
        requests = [row for row in rows if row["event"] == "actual-reserve-ram-return"]
        self.assertEqual(len(requests), 1)
        self.assertFalse(requests[0]["returnedActualLease"])
        self.assertIs(requests[0]["status"]["memoryPressure"], True)
        self.assertEqual(requests[0]["status"]["systemRamBudgetBytes"], 0)
        self.assertEqual(requests[0]["status"]["sharedQuota"]["globalRamCeilingBytes"], 0)
        self.assertEqual(requests[0]["requestedBytes"], 4096)


class AggregatedRamMeasurementCases(unittest.TestCase):
    """NEW actual-policy controls for bounded aggregation and safe deferral."""
    def setUp(self):
        self.fixture = ActualRamMeasurementCases("test_actual_selected_ceiling_refusal_preserves_original_status_and_no_lease")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.policy, self.trace, self.ledger, self.root = (self.fixture.policy, self.fixture.trace,
            self.fixture.ledger, self.fixture.root)

    def test_thousands_of_actual_status_calls_and_real_leases_keep_exact_aggregates_within_same_window(self):
        observed = []
        expected_estimated = expected_projected = expected_escrow = 0
        leases = []
        def operation():
            nonlocal expected_estimated, expected_projected, expected_escrow
            for estimate in range(5000):
                status = self.policy.status(estimated_ram_bytes=estimate)
                expected_estimated = max(expected_estimated, status["estimatedRamBytes"])
                expected_projected = max(expected_projected, status["projectedGlobalMemoryBytes"])
                expected_escrow = max(expected_escrow, status["sharedQuota"]["ramEscrowBytes"])
            for estimate in (1024, 2048, 3072):
                lease = self.policy.reserve_ram(estimate, "actual small aggregate control")
                leases.append(lease)
                observed.append(lease.status)
        try: self.fixture.profile(operation)
        finally:
            for lease in leases: lease.release()
        for status in observed:
            expected_estimated = max(expected_estimated, status["estimatedRamBytes"])
            expected_projected = max(expected_projected, status["projectedGlobalMemoryBytes"])
            expected_escrow = max(expected_escrow, status["sharedQuota"]["ramEscrowBytes"])
        aggregate = self.trace.aggregate()
        self.assertEqual(aggregate["counters"], {"statusReturns": 5003, "statusNonRecordReturns": 0,
            "reserveReturns": 3, "actualLeaseReturns": 3, "noLeaseReturns": 0, "pressureStatusReturns": 0,
            "largeReserveReturns": 0, "storePreflightReturns": 0, "storeSaveCalls": 0})
        self.assertEqual(aggregate["observedEvents"], 5006)
        self.assertEqual(aggregate["statusScalarMaxima"]["estimatedRamBytes"], expected_estimated)
        self.assertEqual(aggregate["statusScalarMaxima"]["projectedGlobalMemoryBytes"], expected_projected)
        self.assertEqual(aggregate["quotaScalarMaxima"]["ramEscrowBytes"], expected_escrow)
        rows = self.fixture.rows()
        self.assertEqual(rows[-1]["counters"], aggregate["counters"])
        self.assertLess(self.trace.bytes, 256 * 1024)
        self.assertLess(self.trace.bytes, self.trace.maximum_bytes)
        self.assertFalse(any(row["event"] == "actual-reserve-ram-return" for row in rows))
        self.assertIn("every authentic status/reserve counted", rows[0]["coverage"])

    def _return_fault_control(self, *, exhausted):
        import sqlite3
        store = UltraStateStore(self.root / "must-not-save", "diagnostic-data-only",
            metadata_budget_bytes=65536, payload_budget_bytes=65536)
        self.fixture.stack.callback(store.close)
        original_store_entries = tuple(store.root.iterdir())
        before = self.ledger.status()["ramEscrowBytes"]
        diagnostic = OSError("controlled diagnostic write failure after authentic lease commit")
        if exhausted:
            self.trace.maximum_bytes = self.trace.bytes  # controlled diagnostic window, not OS/RCC capacity
            operation = lambda: self.fixture.profile(lambda: self.policy.reserve_ram(O.MIB, "known actual returned grant"))
            lease = operation()
        else:
            # Only the observer's owned writer fails. The authentic policy,
            # ledger, reserve targets and returned lease remain unchanged.
            with patch.object(self.trace, "write", side_effect=diagnostic):
                lease = self.fixture.profile(lambda: self.policy.reserve_ram(O.MIB, "known actual returned grant"))
        self.assertIsInstance(lease, O._PolicyResourceLease)
        self.assertIsNotNone(self.trace.diagnostic_error)
        if not exhausted: self.assertIs(self.trace.diagnostic_error, diagnostic)
        self.assertEqual(self.trace.diagnostic_site, "return")
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], before + O.MIB)
        with sqlite3.connect(self.ledger.path) as database:
            row = database.execute("SELECT bytes FROM leases WHERE token=?", (lease._lease.token,)).fetchone()
        self.assertEqual(row, (O.MIB,))
        counter_before = self.trace.aggregate()["counters"].copy()
        with self.assertRaises(NativeRamMeasurementDeferred) as caught:
            self.fixture.profile(lambda: self.policy.reserve_ram(4096, "must refuse before a second reserve body"))
        self.assertIs(caught.exception.retirement_owner, self.trace)
        self.assertIs(caught.exception.operation_error, self.trace.diagnostic_error)
        self.assertEqual(self.trace.aggregate()["counters"], counter_before)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], before + O.MIB)
        with self.assertRaises(NativeRamMeasurementDeferred):
            self.fixture.profile(lambda: store.save({"inert": "must not execute its save body"}, 0))
        self.assertEqual(tuple(store.root.iterdir()), original_store_entries)
        self.assertEqual(self.trace.aggregate()["counters"], counter_before)
        lease.release()  # THIS exact returned known owner, no guessed row deletion.
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], before)
        with self.assertRaises(NativeRamMeasurementDeferred): self.trace.close()
        self.assertTrue(self.trace.closed)  # known diagnostic resources closed; failure remains explicit
        self.assertIsNotNone(self.trace.diagnostic_error)

    def test_actual_return_write_failure_defers_without_losing_known_grant_until_next_safe_call(self):
        self._return_fault_control(exhausted=False)

    def test_actual_return_window_exhaustion_defers_without_losing_known_grant_until_next_safe_call(self):
        self._return_fault_control(exhausted=True)


class ReturnSafetyRamMeasurementCases(unittest.TestCase):
    """NEW whole-return and actual measured-family guard controls only."""
    def setUp(self):
        self.fixture = ActualRamMeasurementCases("test_actual_selected_ceiling_refusal_preserves_original_status_and_no_lease")
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.policy, self.trace = self.fixture.policy, self.fixture.trace

    def test_nonwrite_aggregation_memory_error_cannot_interrupt_actual_committed_lease_return(self):
        diagnostic = MemoryError("controlled unexpected scalar-aggregation failure")
        before = self.fixture.ledger.status()["ramEscrowBytes"]
        with patch.object(self.trace, "_status_maxima", side_effect=diagnostic):
            lease = self.fixture.profile(lambda: self.policy.reserve_ram(4096, "actual aggregation-fault grant"))
        self.assertIsInstance(lease, O._PolicyResourceLease)
        self.assertIs(self.trace.diagnostic_error, diagnostic)
        self.assertEqual(self.trace.diagnostic_site, "return-aggregation")
        self.assertEqual(self.fixture.ledger.status()["ramEscrowBytes"], before + 4096)
        with self.assertRaises(NativeRamMeasurementDeferred) as caught:
            self.fixture.profile(lambda: self.policy.reserve_ram(8192, "next pre-effect call must refuse"))
        self.assertIs(caught.exception.operation_error, diagnostic)
        self.assertEqual(self.fixture.ledger.status()["ramEscrowBytes"], before + 4096)
        lease.release()
        self.assertEqual(self.fixture.ledger.status()["ramEscrowBytes"], before)
        with self.assertRaises(NativeRamMeasurementDeferred): self.trace.close()

    def test_actual_process_family_reading_latches_guard_and_refuses_before_next_reserve_save(self):
        self.trace.close()
        self.trace = NativeRamMeasurement(self.policy, self.fixture.root / "actual-family-guard.jsonl",
            family_rss_limit_bytes=0)  # deliberately tiny fixture guard, NOT invented OS/RCC capacity
        self.fixture.stack.callback(self.trace.close)
        def profile(operation):
            previous = sys.getprofile(); sys.setprofile(self.trace.observe)
            try: return operation()
            finally: sys.setprofile(previous)
        self.assertIsNone(self.policy.reading_provider)
        before = self.fixture.ledger.status()["ramEscrowBytes"]
        lease = profile(lambda: self.policy.reserve_ram(4096, "actual family-observation grant"))
        self.assertIsInstance(lease, O._PolicyResourceLease)
        observation = self.trace.family_guard_observation
        self.assertIs(type(observation["actualManagedFamilyRssBytes"]), int)
        self.assertGreater(observation["actualManagedFamilyRssBytes"], 0)
        self.assertEqual(observation["actualManagedFamilyRssBytes"], lease.status["managedProcessMemoryBytes"])
        self.assertIs(lease.status["memoryPressure"], False)  # not relabelled as production quota pressure
        self.assertIsInstance(self.trace.diagnostic_error, NativeRamFamilyGuardExceeded)
        with self.assertRaises(NativeRamMeasurementDeferred):
            profile(lambda: self.policy.reserve_ram(8192, "must not execute next body"))
        store = UltraStateStore(self.fixture.root / "guarded-data-only", "guarded-data-only",
            metadata_budget_bytes=65536, payload_budget_bytes=65536)
        self.fixture.stack.callback(store.close)
        original_entries = tuple(store.root.iterdir())
        with self.assertRaises(NativeRamMeasurementDeferred):
            profile(lambda: store.save({"inert": "no source or model"}, 0))
        self.assertEqual(tuple(store.root.iterdir()), original_entries)
        self.assertEqual(self.fixture.ledger.status()["ramEscrowBytes"], before + 4096)
        lease.release()
        with self.assertRaises(NativeRamMeasurementDeferred): self.trace.close()
        rows = [json.loads(line) for line in (self.fixture.root / "actual-family-guard.jsonl").read_text().splitlines()]
        self.assertEqual([row["actualManagedFamilyRssBytes"] for row in rows
            if row["event"] == "actual-family-rss-limit-observed"], [observation["actualManagedFamilyRssBytes"]])
