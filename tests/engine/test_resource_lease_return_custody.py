"""Original RAM-return/Stop custody: stdlib + real SQLite, no neural engine."""
from __future__ import annotations

import ast
import copy
from contextlib import contextmanager
import importlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_lease_return_custody_components"
package = ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")
P = importlib.import_module(PACKAGE + ".exact_prefix_reuse")


def policy_definitions():
    tree = ast.parse((ROOT / "engine/omni_core/offload.py").read_text())
    chosen = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in {"NeuralStateResourcePause", "_PolicyResourceLease"}:
            chosen.append(copy.deepcopy(node))
        if isinstance(node, ast.ClassDef) and node.name == "ResourcePolicy":
            actual = copy.deepcopy(node)
            actual.body = [method for method in actual.body if isinstance(method, ast.FunctionDef)
                and method.name in {"reserve_ram", "reserve_spill", "_observed_memory_epoch"}]
            chosen.append(actual)
    namespace = {"__name__": PACKAGE + ".actual_policy", "__package__": PACKAGE,
        "sys": sys, "os": os, "time": time, "Path": Path, "SharedQuotaPause": L.SharedQuotaPause}
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *chosen],
        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "actual-resource-return-policy", "exec"), namespace)
    return namespace


N = policy_definitions()


class ResourceLeaseReturnCustodyCases(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="omni-resource-return-custody-")
        class Ledger(L.SharedResourceLedger):
            def reserve(ledger, *args, **kwargs):
                ledger.reserve_calls += 1
                if ledger.stop_at == ledger.reserve_calls: raise ledger.stop
                actual = super().reserve(*args, **kwargs)
                ledger.issued.append(actual)
                return actual
        self.ledger = Ledger(Path(self.directory.name) / "quota.sqlite3", process_alive=lambda _pid: True)
        self.ledger.reserve_calls, self.ledger.issued, self.ledger.stop_at = 0, [], None
        self.ledger.register_owner("original", 64 * 1024 * 1024)
        self.policy = object.__new__(N["ResourcePolicy"])
        self.policy.shared_resource_owner_id = "original"
        self.policy.shared_ledger, self.policy.shared_storage_pool_bytes = self.ledger, 64 * 1024 * 1024
        status = {"memoryPressure": False, "systemRamBudgetBytes": 64 * 1024 * 1024,
            "admissionResidentMemoryBytes": 0, "ramAdmissionVerified": True,
            "separateOwnerMemoryAccounting": False, "managedMemorySampleStartedNs": 1}
        self.policy.status = lambda **_options: dict(status)
        self.policy.require_disk = lambda *_args: dict(status)
    def tearDown(self): self.directory.cleanup()
    def escrow(self): return self.ledger.status()["ramEscrowBytes"]
    def test_transient_unknown_measurement_reobserves_before_issuing_exactly_one_lease(self):
        ready, calls, waits, clock = self.policy.status(), [], [], [0.]
        def status(**options):
            calls.append(options)
            return {**ready, "memoryPressure": len(calls) == 1, "ramAdmissionVerified": len(calls) != 1,
                "managedMemoryRetryable": len(calls) == 1}
        def wait(seconds): waits.append(seconds); clock[0] += seconds
        self.policy.status = status
        with patch.dict(N, {"time": SimpleNamespace(monotonic=lambda: clock[0], sleep=wait)}):
            lease = self.policy.reserve_ram(4096, "inert preallocation")
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call["fresh_memory_sample"] and call["estimated_ram_bytes"] == 4096 for call in calls))
        self.assertEqual(waits, [.05])
        self.assertEqual(self.ledger.reserve_calls, 1)
        self.assertEqual(len(self.ledger.issued), 1)
        self.assertEqual(self.escrow(), 4096)
        lease.release()
        self.assertEqual(self.escrow(), 0)
    def test_persistent_unknown_invalid_and_verified_cap_pressure_never_issue_a_lease(self):
        ready = self.policy.status()
        for verified, retryable, expected_calls in ((False, True, 4), (False, False, 1), (True, True, 1)):
            with self.subTest(verified=verified, retryable=retryable):
                calls, waits, clock = [], [], [0.]
                def status(**options):
                    calls.append(options)
                    return {**ready, "memoryPressure": True, "ramAdmissionVerified": verified, "managedMemoryRetryable": retryable}
                def wait(seconds): waits.append(seconds); clock[0] += seconds
                self.policy.status = status
                with patch.dict(N, {"time": SimpleNamespace(monotonic=lambda: clock[0], sleep=wait)}):
                    with self.assertRaises(N["NeuralStateResourcePause"]) as failed: self.policy.reserve_ram(4096)
                self.assertEqual(len(calls), expected_calls)
                self.assertEqual(len(waits), expected_calls - 1)
                self.assertEqual(self.ledger.reserve_calls, 0)
                self.assertEqual(self.escrow(), 0)
                if not verified and retryable:
                    self.assertIn("measurement re-observation exhausted", str(failed.exception))
                    self.assertEqual(failed.exception.status["measurementRetryAttempts"], 4)
                    self.assertEqual(failed.exception.status["measurementRetryBudgetMs"], 250)
    def test_measurement_retry_deadline_and_atomic_ledger_refusal_cannot_grant(self):
        ready, calls, clock = self.policy.status(), [], [0.]
        def status(**options):
            calls.append(options)
            if len(calls) > 1: clock[0] += .3
            return {**ready, "memoryPressure": len(calls) == 1, "ramAdmissionVerified": len(calls) != 1,
                "managedMemoryRetryable": len(calls) == 1}
        self.policy.status = status
        with patch.dict(N, {"time": SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda delay: clock.__setitem__(0, clock[0] + delay))}):
            with self.assertRaises(N["NeuralStateResourcePause"]) as failed: self.policy.reserve_ram(4096)
        self.assertIn("measurement re-observation exhausted", str(failed.exception))
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.ledger.reserve_calls, 0)
        self.policy.status = lambda **_options: ready
        with self.assertRaises(N["NeuralStateResourcePause"]): self.policy.reserve_ram(128 * 1024 * 1024)
        self.assertEqual(self.ledger.issued, [])
        self.assertEqual(self.escrow(), 0)
    def test_policy_wrapper_allocation_fails_before_any_original_ram_lease_can_issue(self):
        def failed(*_args): raise MemoryError("wrapper allocation before original reserve")
        with patch.dict(N, {"_PolicyResourceLease": failed}):
            metadata = P._PrefixCodeMetadata(None)
            with self.assertRaises(MemoryError): metadata.admit(self.policy, 2 * 1024 * 1024)
            metadata.close()
        self.assertEqual(self.ledger.reserve_calls, 0)
        self.assertEqual(self.ledger.issued, [])
        self.assertEqual(self.escrow(), 0)
    def test_policy_wrapper_allocation_also_precedes_original_spill_reservation(self):
        def failed(*_args): raise MemoryError("wrapper allocation before spill reserve")
        with patch.dict(N, {"_PolicyResourceLease": failed}):
            with self.assertRaises(MemoryError): self.policy.reserve_spill(4096)
        self.assertEqual(self.ledger.reserve_calls, 0)
    def test_actual_shared_lease_allocation_failure_precedes_sqlite_token_publication(self):
        def failed(*_args): raise MemoryError("original SharedAllocationLease allocation")
        with patch.object(L, "SharedAllocationLease", failed):
            with self.assertRaises(MemoryError): self.policy.reserve_ram(4096)
        self.assertEqual(self.ledger.issued, [])
        self.assertEqual(self.escrow(), 0)
    def test_normal_return_and_failed_release_keep_the_same_actual_lease_and_charge(self):
        metadata = P._PrefixCodeMetadata(None); metadata.admit(self.policy, 2 * 1024 * 1024)
        self.assertIs(metadata.lease._lease, self.ledger.issued[0])
        self.assertIs(metadata.extra_lease._lease, self.ledger.issued[1])
        actual, wrapper = self.ledger.issued[1], metadata.extra_lease
        original = actual.release
        def failed(): raise OSError("original RAM release ACK lost")
        actual.release = failed
        with self.assertRaisesRegex(OSError, "ACK lost"): metadata.close()
        self.assertIs(metadata.extra_lease, wrapper)
        self.assertIs(metadata.extra_lease._lease, actual)
        self.assertEqual(self.escrow(), 2 * 1024 * 1024)
        actual.release = original; metadata.close()
        self.assertIsNone(metadata.lease); self.assertIsNone(metadata.extra_lease)
        # Allocated residency stays charged until a fresh verified sample,
        # rather than pretending a release ACK proves physical RSS vanished.
        self.ledger.status(observed_ns=time.time_ns() + 1_000_000, verified=True)
        self.assertEqual(self.escrow(), 0)
    def test_uncertain_commit_ack_is_not_reinterpreted_as_permission_to_release(self):
        actuals, releases = [], []
        constructor, transaction = L.SharedAllocationLease, self.ledger._transaction
        def allocated(*args):
            actual = constructor(*args)
            original = actual.release
            def release(): releases.append(actual); return original()
            actual.release = release; actuals.append(actual)
            return actual
        @contextmanager
        def commit_then_lose_ack():
            with transaction() as db: yield db
            raise OSError("commit acknowledgement unavailable")
        with patch.object(L, "SharedAllocationLease", allocated), patch.object(self.ledger, "_transaction", commit_then_lose_ack):
            with self.assertRaisesRegex(OSError, "acknowledgement"): self.policy.reserve_ram(4096)
        self.assertEqual(len(actuals), 1)
        self.assertEqual(releases, [])
        self.assertEqual(self.escrow(), 4096)
        actuals[0].release()  # Explicit fixture-owned pending-token cleanup.
    def test_original_stop_survives_simultaneous_admission_stop_and_release_error(self):
        stop, cleanup = InterruptedError("original admission Stop"), OSError("original lease release ACK lost")
        self.ledger.stop_at, self.ledger.stop = 2, stop
        original_reserve = self.ledger.reserve
        originals = []
        def reserve(*args, **kwargs):
            result = original_reserve(*args, **kwargs)
            originals.append(result.release)
            def failed(): raise cleanup
            result.release = failed
            return result
        self.ledger.reserve = reserve
        holder = P.PrefixCodeMetadataOwner(self.policy)
        with holder.activate():
            with self.assertRaises(InterruptedError) as caught:
                holder.instrumentation_clear((), (), (self.test_original_stop_survives_simultaneous_admission_stop_and_release_error.__code__,))
        self.assertIs(caught.exception, stop)
        self.assertIs(stop.cleanup_error, cleanup)
        self.assertEqual(self.ledger.reserve_calls, 2)
        self.assertEqual(len(self.ledger.issued), 1)
        retained = self.policy._exact_prefix_code_retirements[0]
        self.assertIs(retained.lease._lease, self.ledger.issued[0])
        self.assertIs(stop.retirement_owner, retained)
        self.assertEqual(self.escrow(), 1024 * 1024)
        self.ledger.issued[0].release = originals[0]
        holder.close()
        retry = P.PrefixCodeMetadataOwner(self.policy); retry.close()
        self.assertEqual(self.policy._exact_prefix_code_retirements, [])
        self.ledger.status(observed_ns=time.time_ns() + 1_000_000, verified=True)
        self.assertEqual(self.escrow(), 0)
    def test_optional_ram_finally_keeps_body_stop_when_requested_retirement_loses_ack(self):
        holder = P.PrefixCodeMetadataOwner(self.policy)
        metadata = P._PrefixCodeMetadata(None); metadata.admit(self.policy, 1024 * 1024)
        holder.code_metadata = metadata
        actual, stop, cleanup = self.ledger.issued[0], InterruptedError("original optional RAM Stop"), OSError("retirement ACK lost")
        release, reserve = actual.release, self.policy.reserve_ram
        def failed_release(): raise cleanup
        actual.release = failed_release
        def stopped_reserve(*_args):
            self.assertTrue(P._OPTIONAL_WORK.get())
            holder.reclaim_requested = True
            raise stop
        self.policy.reserve_ram = stopped_reserve
        try:
            with holder.activate():
                with self.assertRaises(InterruptedError) as caught: P.optional_ram(self.policy, 1, "one original optional operation")
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.cleanup_error, cleanup)
            self.assertIs(stop.cleanup_error.retirement_owner, metadata)
            self.assertIs(self.policy._exact_prefix_code_retirements[0].lease._lease, actual)
            self.assertEqual(self.ledger.reserve_calls, 1)
            self.assertEqual(self.escrow(), 1024 * 1024)
        finally:
            actual.release, self.policy.reserve_ram = release, reserve
            holder.close()
            retry = P.PrefixCodeMetadataOwner(self.policy); retry.close()
    def test_four_mib_graph_pre_admits_each_page_and_retains_stop_custody_at_the_bound(self):
        C = importlib.import_module(PACKAGE + ".prefix_code_closure")
        holder = P.PrefixCodeMetadataOwner(self.policy)
        metadata = P._PrefixCodeMetadata(None); metadata.admit(self.policy, 2 * 1024 * 1024)
        holder.code_metadata = metadata
        closure = C._Closure(metadata_limit=2 * 1024 * 1024,
            expand=lambda amount: P._admit_code_metadata(metadata, self.policy, amount))
        closure.charge(3 * 1024 * 1024 + 100)
        self.assertEqual(closure.metadata_limit, 4 * 1024 * 1024)
        self.assertEqual(metadata.total_admitted_bytes, 4 * 1024 * 1024)
        self.assertEqual(len(self.ledger.issued), 4)
        with self.assertRaisesRegex(ValueError, "admitted envelope"): closure.charge(1024 * 1024)
        self.assertEqual(len(self.ledger.issued), 4)
        self.assertEqual(metadata.total_admitted_bytes, 4 * 1024 * 1024)
        actual, stop, cleanup = self.ledger.issued[-1], InterruptedError("Stop at graph limit"), OSError("graph-page release ACK lost")
        original = actual.release
        def failed(): raise cleanup
        actual.release = failed
        try:
            try: raise stop
            except InterruptedError as operation:
                P._retire_code_metadata_preserving_stop(holder, operation)
                raise
        except InterruptedError as caught: self.assertIs(caught, stop)
        self.assertIs(stop.cleanup_error, cleanup)
        self.assertIs(stop.retirement_owner, metadata)
        self.assertIs(metadata.children[-1].lease._lease, actual)
        self.assertEqual(self.escrow(), 4 * 1024 * 1024)
        actual.release = original
        holder.close(); retry = P.PrefixCodeMetadataOwner(self.policy); retry.close()


if __name__ == "__main__": unittest.main()
