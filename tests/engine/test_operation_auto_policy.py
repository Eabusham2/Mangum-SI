"""NEW inert perception policy cases. No Torch, model, Load or device work."""
from __future__ import annotations

import copy
import importlib
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path

PACKAGE = "owned_perception_auto_fixture"
package = types.ModuleType(PACKAGE)
package.__path__ = [str((Path(__file__).resolve().parents[2] / "engine") / "omni_core")]
sys.modules[PACKAGE] = package
AUTO = importlib.import_module(PACKAGE + ".operation_auto_policy")
WHOLE = importlib.import_module(PACKAGE + ".whole_path_execution")


def sqlite_plan_reservations(test):
    """Real allocated RAM leases, with the test directory outliving the policy."""
    ledger_type = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedResourceLedger
    root = tempfile.TemporaryDirectory(prefix="omni-auto-plan-")
    test.addCleanup(root.cleanup)
    ledger = ledger_type(Path(root.name) / "quota.sqlite3")
    budget = 2 * 1024 * 1024
    ledger.register_owner("owned", budget)
    issued = []
    def reserve(size):
        lease = ledger.reserve("owned", "ram", size, ram_budget_bytes=budget, observed_ram_bytes=0, verified=True)
        issued.append(lease)
        return lease
    return ledger, issued, reserve


@contextmanager
def lose_first_plan_release_ack(ledger, policy):
    release, attempts = ledger.release, []
    fault = OSError("lost acknowledgement after stale plan release")
    def lost(token):
        attempts.append((token, policy._active))
        release(token)
        if len(attempts) == 1: raise fault
    ledger.release = lost
    try: yield fault, attempts
    finally: ledger.release = release


class Clock:
    now = 100
    def __call__(self): return self.now


class Lease:
    def __init__(self, ops): self.ops, self.closed = ops, False; ops.leases.append(self)
    def mark_allocated(self, size): self.size = size
    def release(self): self.closed = True


class Output:
    def __init__(self, values): self.value, self.contract = list(values), WHOLE.digest(values); self.closed = self.taken = False
    def take(self): self.taken = True; return list(self.value)
    def close(self): self.closed = True


class Ops:
    def __init__(self):
        self.clock, self.epoch, self.policy = Clock(), 1, "1" * 64
        self.rows, self.calls, self.outputs, self.leases = [], [], [], []
        self.current, self.other = self.candidate("cpu", "native-cpu", "a"), self.candidate("mps", "native-metal", "b")
        self.on_candidate = self.on_supported = self.failure = None
        self.eligible_now, self.mismatch, self.release_count, self.retired, self.plan_capacity = True, False, 0, 0, None
        self.counter = dict.fromkeys(WHOLE.COUNTERS, 0)
    @staticmethod
    def candidate(device, mode, letter):
        return {"executionDevice": device, "deviceId": letter, "memoryGroupId": "ram:system", "backendMode": mode,
            "asyncDevices": [] if device == "cpu" else [device], "supported": True, "fallbackAcknowledged": False, "planSha256": letter * 64}
    def quiescent(self): pass
    def supported(self):
        if self.on_supported: self.on_supported()
        return True, "inert", False
    def work_kinds(self): return list(AUTO.WORK_KINDS)
    def candidates(self, acknowledge): return self.current, [self.current, self.other]
    def hardware_binding(self, session, topology=None):
        return {"ownerSessionId": session, "policySha256": self.policy, "topologySha256": "2" * 64,
            "registrySha256": "3" * 64, "budgetSha256": "4" * 64, "homeExecutionDevice": "cpu"}
    def state(self, session):
        return {"kind": "live-owner-epochs", "bindingSha256": WHOLE.digest(self.epoch), "ownerSessionId": session,
            "complete": True, "ownerVersions": {"actual-selected-packed-owner": self.epoch}}
    def eligible(self, *_args): return self.eligible_now
    def parent_cancelled(self): return False
    def capture_operation(self, hub, modality, tensor, session, review):
        identity = {"ownerId": "owned", "ownerSessionId": session, "workKind": "native.perception." + modality + "-embedding",
            "stageCoverage": list(AUTO.STAGES), "workloadSha256": WHOLE.digest(tensor), "geometrySha256": WHOLE.digest(len(tensor)),
            "samplingContractSha256": "5" * 64, "policySha256": self.policy, "topologySha256": "2" * 64, "budgetSha256": "4" * 64,
            "cache": {"heat": "warm", "logicalStateSha256": "6" * 64, "backendInitialization": "warm"}, "nativeState": self.state(session)}
        return {"values": list(tensor), "identity": identity, "stratumKey": WHOLE.digest([modality, len(tensor)])}
    def unchanged(self, operation, session): return operation["identity"]["nativeState"] == self.state(session)
    def operation_state(self, operation, session): return self.state(session)
    def pure_scope(self, stopped): return nullcontext()
    def calibration_reservation(self, *_args): return nullcontext()
    @contextmanager
    def observation_resources(self, candidate, sha):
        first = [True]
        def reading():
            value = {"budgetSha256": sha, "admissionComplete": True, "pressureObserved": False,
                "physicalGroups": {"ram:system": {"ceilingBytes": 1024, "observedPeakBytes": 64,
                    "peakObservation": "operation-start" if first[0] else "sampled-full-operation"}}}
            first[0] = False
            return value
        yield reading
    def synchronize(self, devices): return list(devices)
    def counters(self): return dict(self.counter)
    def execute(self, candidate, operation, observer, flags):
        self.calls.append((candidate["executionDevice"], list(operation["values"]), observer is not None))
        self.clock.now += 100 if candidate == self.current else 10
        self.counter["activationTransferBytes"] += 8
        if self.failure: raise self.failure
        if observer is not None:
            for stage in AUTO.STAGES: observer.stage_completed(stage)
        values = [value * 2 for value in operation["values"]]
        if self.mismatch and candidate == self.other: values[0] += 1
        output = Output(values); self.outputs.append(output)
        if self.on_candidate: self.on_candidate(candidate)
        return output
    def exact_output(self, reference, trial): return reference.contract == trial.contract
    def output_descriptor(self, output): return {"size": len(output.value)}
    def check_output(self, output, descriptor):
        if self.output_descriptor(output) != descriptor: raise RuntimeError("output geometry changed")
    def reserve_plan(self, size):
        live = sum(not lease.closed for lease in self.leases)
        if self.plan_capacity is not None and live >= self.plan_capacity: raise RuntimeError("actual fixture RAM pressure")
        return Lease(self)
    def auto_allowed(self, candidate): return True
    def release_operation(self, operation): self.release_count += 1
    def retire_observations(self): self.retired += 1
    def append_receipt(self, job, row): self.rows.append((job, copy.deepcopy(row)))
    def receipts(self, job): return (row["observation"] for key, row in self.rows if key == job and row["phase"] == "measured")
    def receipt_head(self, job):
        head, count = "0" * 64, 0
        for row in self.receipts(job): head, count = WHOLE.digest([head, row["receiptSha256"]]), count + 1
        return head, count


class PerceptionAutoPolicyCases(unittest.TestCase):
    def fixture(self, *, arm=True):
        ops = Ops(); policy = AUTO.OperationAutoPolicy("owned", ops, recorder=WHOLE.WholePathRecorder(clock_ns=ops.clock))
        self.addCleanup(policy.close)
        review = policy.prepare()
        if arm: policy.arm(operation_id="exact-main-policy", reviewed=review["binding"])
        return policy, ops, review

    def consume(self, policy, values, *, normal=None):
        calls = []
        def ordinary(): calls.append("normal"); return ["ordinary", *values]
        result = policy.consume(None, "image", values, normal or ordinary)
        return result, calls

    def test_real_new_input_uses_qualified_operator_not_an_old_embedding_or_token_proof(self):
        policy, ops, _review = self.fixture()
        value, calls = self.consume(policy, [2, 3])
        self.assertEqual((value, calls), ([4, 6], [])); self.assertEqual(len(ops.calls), 11)
        plan = policy.plans()["plans"][0]
        self.assertEqual(len(plan["id"]), 64)
        self.assertEqual(plan["qualifiedSamples"], 3)
        value, calls = self.consume(policy, [11, 12])
        self.assertEqual((value, calls), ([22, 24], []))
        self.assertEqual(ops.calls[-1], ("mps", [11, 12], False)); self.assertEqual(len(ops.calls), 12)
        self.assertFalse(plan["unseenInputOrFrontierWasPreviouslyMeasured"])
        self.assertFalse(plan["wholeBrainOrTrainingCovered"])
        self.assertTrue(all(output.closed for output in ops.outputs))
        reused = ops.rows[-1][1]
        self.assertTrue(reused["reuseIsInferenceForUnseenInput"]); self.assertFalse(reused["previousOutputWasReused"])

    def test_exact_mismatch_keeps_tested_ordinary_route_without_requalifying_each_frame(self):
        policy, ops, _review = self.fixture(); ops.mismatch = True
        value, calls = self.consume(policy, [2, 3])
        self.assertEqual((value, calls), ([4, 6], []))
        self.assertEqual(policy.plans()["plans"][0]["candidate"], ops.current)
        value, calls = self.consume(policy, [9, 10])
        self.assertEqual((value, calls), (["ordinary", 9, 10], ["normal"]))
        self.assertEqual(len(ops.calls), 11)

    def test_selected_learned_epoch_change_requalifies_but_stale_hardware_does_not_adopt(self):
        policy, ops, _review = self.fixture(); self.consume(policy, [2, 3])
        old = policy.plans()["plans"][0]["qualifiedNativeStateSha256"]
        ops.epoch += 1; self.consume(policy, [5, 6]); self.assertEqual(len(ops.calls), 22)
        self.assertNotEqual(old, policy.plans()["plans"][0]["qualifiedNativeStateSha256"])
        ops.policy = "9" * 64
        value, calls = self.consume(policy, [7, 8])
        self.assertEqual((value, calls), (["ordinary", 7, 8], ["normal"]))
        self.assertEqual(policy.status()["phase"], "failed-fallback")
        self.assertEqual(policy.plans()["total"], 0); self.assertTrue(all(lease.closed for lease in ops.leases))

    def test_stop_and_pressure_preserve_public_body_once_and_release_private_outputs(self):
        for cause in ("stop", "pressure"):
            with self.subTest(cause=cause):
                policy, ops, _review = self.fixture()
                if cause == "stop": ops.on_candidate = lambda _candidate: policy.stop(operation_id="exact-main-policy")
                else: ops.failure = RuntimeError("fixture resource reserve refused")
                value, calls = self.consume(policy, [2, 3])
                self.assertEqual((value, calls), (["ordinary", 2, 3], ["normal"]))
                self.assertTrue(all(output.closed for output in ops.outputs))
                self.assertEqual(ops.release_count, 1)
                self.assertEqual(policy.status()["qualifiedPlanCount"], 0)
                self.assertFalse(policy.status()["globalPlacementChanged"])

    def test_genuine_original_error_is_not_replayed_and_unsafe_restore_cannot_fall_through(self):
        policy, ops, _review = self.fixture(); ops.mismatch = True; self.consume(policy, [1, 2])
        calls = []
        def broken(): calls.append("original"); raise ValueError("genuine public operation error")
        with self.assertRaisesRegex(ValueError, "genuine public"): self.consume(policy, [3, 4], normal=broken)
        self.assertEqual(calls, ["original"])
        other, callbacks, _review = self.fixture(); callbacks.failure = AUTO.OperationAutoRestoreRequired("fixture exact restore failed")
        normal = []
        with self.assertRaises(AUTO.OperationAutoRestoreRequired): self.consume(other, [3], normal=lambda: normal.append("unsafe-body"))
        self.assertEqual(normal, [])

    def test_prepare_ticket_stop_exact_queued_arm_and_active_policy_refusal(self):
        policy, ops, review = self.fixture(arm=False)
        policy.stop(operation_id="old-unrelated-id")
        self.assertEqual(policy.status()["phase"], "prepared")
        policy.stop(operation_id="new-main-id")
        self.assertEqual(policy.arm(operation_id="new-main-id", reviewed=review["binding"])["phase"], "cancelled")
        policy.release_stopped(operation_id="new-main-id")
        ops.on_supported = lambda: policy.stop()
        with self.assertRaises(InterruptedError): policy.prepare()
        self.assertEqual(policy.status()["phase"], "cancelled")
        ops.on_supported = None; review = policy.prepare(); policy.arm(operation_id="replacement", reviewed=review["binding"])
        with self.assertRaisesRegex(RuntimeError, "Stop the current"): policy.prepare()
        policy.stop(operation_id="old-unrelated-id")
        self.assertEqual(policy.status()["phase"], "awaiting-operation")

    def test_pages_bind_owner_revision_filter_and_physical_metadata_pressure_evicts_derived_only(self):
        policy, ops, _review = self.fixture()
        for length in range(1, 36): self.consume(policy, [1] * length)
        page = policy.plans(); self.assertEqual(len(page["plans"]), 32); self.assertEqual(page["total"], 35)
        self.assertEqual(len(policy.plans(after=page["nextAfter"])["plans"]), 3)
        other, _callbacks, _ = self.fixture()
        with self.assertRaises(ValueError): other.plans(after=page["nextAfter"])
        with self.assertRaises(ValueError): policy.plans(after=page["nextAfter"][:-1] + "x")
        self.consume(policy, [2] * 36)
        with self.assertRaises(ValueError): policy.plans(after=page["nextAfter"])
        ops.plan_capacity = 36; self.consume(policy, [3] * 37)
        self.assertEqual(policy.plans()["total"], 36)
        self.assertTrue(ops.leases[0].closed)
        with self.assertRaises(ValueError): policy.plans(limit=129)

    def test_ineligible_live_boundary_never_runs_private_body_or_changes_normal_input(self):
        policy, ops, _review = self.fixture(); ops.eligible_now = False
        values = [8, 9]; value, calls = self.consume(policy, values)
        self.assertEqual((value, calls), (["ordinary", 8, 9], ["normal"]))
        self.assertEqual(values, [8, 9]); self.assertEqual(ops.calls, []); self.assertEqual(policy.plans()["total"], 0)
        self.assertIn("opaque-or-unfenced-connected-text-recall-recurrent", policy.status()["unsupportedRoutes"])

    def test_no_plan_metadata_room_falls_back_once_instead_of_repeating_an_unstorable_pool(self):
        policy, ops, _review = self.fixture(); ops.plan_capacity = 0
        value, calls = self.consume(policy, [7, 8])
        self.assertEqual((value, calls), (["ordinary", 7, 8], ["normal"]))
        self.assertEqual(policy.status()["phase"], "failed-fallback")
        before = len(ops.calls); self.consume(policy, [9, 10]); self.assertEqual(len(ops.calls), before)

    def test_plan_admission_stop_does_not_evict_or_retry_an_existing_plan(self):
        policy, ops, review = self.fixture()
        self.consume(policy, [2, 4])
        active = list(policy._plans.items())
        self.assertEqual(len(active), 1)
        revision = policy._revision
        original = InterruptedError("original Stop at plan admission")
        admissions = []
        def refuse(size):
            admissions.append(size)
            raise original
        ops.reserve_plan = refuse
        operation = ops.capture_operation(None, "image", [1, 2, 3], policy.owner_session, review)
        with self.assertRaises(InterruptedError) as caught:
            policy._store_plan(operation["stratumKey"], operation, ops.other, None, ("0" * 64, 0),
                               descriptor={"size": 3})
        self.assertIs(caught.exception, original)
        self.assertEqual(len(admissions), 1)
        self.assertEqual(list(policy._plans.items()), active)
        self.assertEqual(policy._revision, revision)
        self.assertFalse(active[0][1]["lease"].closed)

    def test_stopped_plan_retirement_preserves_exact_unacknowledged_sqlite_leases(self):
        ledger_type = importlib.import_module(PACKAGE + ".shared_resource_ledger").SharedResourceLedger
        root = tempfile.TemporaryDirectory(prefix="omni-auto-plan-ack-")
        self.addCleanup(root.cleanup)
        ledger = ledger_type(Path(root.name) / "quota.sqlite3")
        budget = 2 * 1024 * 1024
        ledger.register_owner("owned", budget)
        policy, ops, _review = self.fixture()
        issued = []
        def reserve(size):
            allocation = ledger.reserve("owned", "ram", size, ram_budget_bytes=budget,
                                        observed_ram_bytes=0, verified=True)
            issued.append(allocation)
            return allocation
        ops.reserve_plan = reserve
        self.consume(policy, [3])
        self.consume(policy, [4, 5])
        self.consume(policy, [6, 7, 8])
        first, unacknowledged, later = issued
        escrow = ledger.status()["ramEscrowBytes"]
        self.assertGreater(escrow, 0)
        stop = policy.stop(operation_id="exact-main-policy")
        self.assertTrue(stop["cancellationRequested"])
        calls, actual_release = [], ledger.release
        fault = OSError("injected lost acknowledgement after the actual release")
        def release(token):
            calls.append(token)
            actual_release(token)
            if len(calls) == 2: raise fault
        ledger.release = release
        try:
            with self.assertRaises(OSError) as caught:
                policy.release_stopped(operation_id="exact-main-policy")
            self.assertIs(caught.exception, fault)
            self.assertIs(fault.retirement_owner, policy)
            self.assertEqual(policy.plans()["total"], 0)
            self.assertTrue(policy._needs_release)
            self.assertEqual([plan["lease"] for plan in policy._retiring_plans], [unacknowledged, later])
            # Allocated RAM remains charged until the next verified residency
            # sample, even after an acknowledged release call.
            with ledger._transaction() as connection:
                self.assertCountEqual(connection.execute("SELECT token,state FROM leases").fetchall(),
                                      [(allocation.token, "allocated") for allocation in issued])
            policy.release_stopped(operation_id="exact-main-policy")
            self.assertEqual(calls, [first.token, unacknowledged.token, unacknowledged.token, later.token])
            self.assertEqual(policy._retiring_plans, [])
            self.assertFalse(policy._needs_release)
            self.assertEqual(ledger.status()["ramEscrowBytes"], escrow)
            self.assertEqual(ledger.status(observed_ns=ledger.now_ns(), verified=True)["ramEscrowBytes"], 0)
        finally:
            ledger.release = actual_release

    def sqlite_plan_fixture(self):
        ledger, issued, reserve = sqlite_plan_reservations(self)
        policy, ops, review = self.fixture()
        ops.reserve_plan = reserve
        return policy, ops, review, ledger, issued

    def assert_allocated_plans_retire_on_sample(self, ledger, issued):
        with ledger._transaction() as connection:
            self.assertCountEqual(connection.execute("SELECT token,state FROM leases").fetchall(),
                                  [(lease.token, "allocated") for lease in issued])
        self.assertEqual(ledger.status(observed_ns=ledger.now_ns(), verified=True)["ramEscrowBytes"], 0)

    def test_stale_perception_plan_release_ack_is_retried_without_requalifying_or_replay(self):
        policy, ops, _review, ledger, issued = self.sqlite_plan_fixture()
        self.assertEqual(self.consume(policy, [2, 3]), ([4, 6], []))
        old, = issued
        ops.epoch += 1  # Same operation stratum, different learned state.
        with lose_first_plan_release_ack(ledger, policy) as (fault, attempts):
            self.assertEqual(self.consume(policy, [5, 6]), (["ordinary", 5, 6], ["normal"]))
        self.assertEqual(attempts, [(old.token, True), (old.token, False)])
        self.assertIs(fault.retirement_owner, policy)
        self.assertEqual((policy.plans()["total"], len(ops.calls), len(issued)), (0, 11, 1))
        self.assertFalse(policy._retiring_plans)
        self.assert_allocated_plans_retire_on_sample(ledger, issued)

    def test_individual_capacity_eviction_retries_only_the_failed_ack_in_the_active_call(self):
        policy, ops, _, ledger, issued = self.sqlite_plan_fixture()
        self.consume(policy, [3]); self.consume(policy, [4, 5])
        first, failed = issued
        plans = list(policy._plans.values())
        attempts, admissions = [], []
        def pressure(size):
            admissions.append(size)
            raise OSError("injected plan admission pressure")
        ops.reserve_plan = pressure
        release = ledger.release
        fault = OSError("injected lost eviction release acknowledgement")
        def release_once(token):
            attempts.append((token, policy._active))
            release(token)
            if token == failed.token and policy._active:
                self.assertFalse(policy._plans)
                self.assertEqual(len(policy._retiring_plans), 1)
                self.assertIs(policy._retiring_plans[0], plans[1])
                self.assertTrue(policy._releasing_plans)
                policy.stop(operation_id="exact-main-policy")
                with self.assertRaisesRegex(RuntimeError, "awaits its stopped serial boundary"):
                    policy.release_stopped(operation_id="exact-main-policy")
                raise fault
        ledger.release = release_once
        try:
            result, called = self.consume(policy, [6, 7, 8])
            self.assertEqual((result, called), (["ordinary", 6, 7, 8], ["normal"]))
            self.assertEqual(len(admissions), 2)
            self.assertEqual(attempts, [(first.token, True), (failed.token, True), (failed.token, False)])
            self.assertIs(fault.retirement_owner, policy)
            self.assertEqual(policy.status()["phase"], "cancelled")
            self.assertFalse(policy._retiring_plans); self.assertFalse(policy._needs_release)
            self.assert_allocated_plans_retire_on_sample(ledger, issued)
        finally: ledger.release = release

    def test_replacement_retires_only_old_plan_and_refuses_reentrant_serial_cleanup(self):
        policy, ops, review, ledger, issued = self.sqlite_plan_fixture()
        self.consume(policy, [3]); self.consume(policy, [4, 5])
        first, retained = issued
        (key, old), (other_key, other) = list(policy._plans.items())
        operation = ops.capture_operation(None, "image", [6], policy.owner_session, review)
        attempts, release = [], ledger.release
        original_stop = InterruptedError("actual Stop at the old plan release")
        def lost(token):
            attempts.append(token)
            release(token)
            if len(attempts) == 1:
                self.assertEqual(list(policy._plans), [other_key, key])
                self.assertIs(policy._plans[other_key], other)
                self.assertIs(policy._plans[key]["lease"], issued[2])
                self.assertIs(policy._last, policy._plans[key]["public"])
                self.assertEqual(len(policy._retiring_plans), 1)
                self.assertIs(policy._retiring_plans[0], old)
                policy.stop(operation_id="exact-main-policy")
                with self.assertRaisesRegex(RuntimeError, "already owns the stopped serial boundary"):
                    policy.release_stopped(operation_id="exact-main-policy")
                raise original_stop
        ledger.release = lost
        try:
            with self.assertRaises(InterruptedError) as caught:
                policy._store_plan(key, operation, ops.other, None, ("0" * 64, 0), descriptor={"size": 1})
            self.assertIs(caught.exception, original_stop)
            self.assertIs(original_stop.retirement_owner, policy)
            self.assertEqual(attempts, [first.token]); self.assertTrue(policy._needs_release)
            self.assertFalse(policy._releasing_plans)
            self.assertIs(policy._retiring_plans[0], old)
            policy.release_stopped(operation_id="exact-main-policy")
            self.assertEqual(attempts, [first.token, first.token, retained.token, issued[2].token])
            self.assertFalse(policy._retiring_plans); self.assertFalse(policy._needs_release)
            self.assert_allocated_plans_retire_on_sample(ledger, issued)
        finally: ledger.release = release

    def test_failed_mark_keeps_exact_unpublished_lease_and_preserves_stop_over_cleanup(self):
        for committed, is_stop in ((False, True), (True, True), (True, False)):
            with self.subTest(committed=committed, is_stop=is_stop):
                policy, ops, review, ledger, issued = self.sqlite_plan_fixture()
                revision = policy._revision
                operation = ops.capture_operation(None, "image", [6], policy.owner_session, review)
                release, commit = ledger.release, ledger.commit_ram
                original = (InterruptedError if is_stop else ValueError)("original failed mark")
                cleanup = OSError("injected failed release of unpublished lease")
                attempts = []
                def fail_mark(token, size):
                    self.assertFalse(policy._plans); self.assertFalse(policy._retiring_plans)
                    self.assertEqual(token, issued[0].token)
                    if committed: commit(token, size)
                    raise original
                def fail_release(token):
                    attempts.append(token)
                    if len(attempts) == 1:
                        self.assertFalse(policy._plans)
                        self.assertIs(policy._retiring_plans[0]["lease"], issued[0])
                        if committed: release(token)
                        raise cleanup
                    release(token)
                ledger.release, ledger.commit_ram = fail_release, fail_mark
                try:
                    expected = original if is_stop else cleanup
                    with self.assertRaises(type(expected)) as caught:
                        policy._store_plan(operation["stratumKey"], operation, ops.other, None, ("0" * 64, 0),
                                           descriptor={"size": 1})
                    self.assertIs(caught.exception, expected)
                    if is_stop: self.assertIs(original.cleanup_error, cleanup)
                    else: self.assertIs(cleanup.__context__, original)
                    self.assertIs(expected.retirement_owner, policy)
                    self.assertEqual(policy._revision, revision)
                    self.assertFalse(policy._plans); self.assertIsNone(policy._last)
                    self.assertFalse(policy._releasing_plans); self.assertTrue(policy._needs_release)
                    self.assertIs(policy._retiring_plans[0]["lease"], issued[0])
                    with ledger._transaction() as connection:
                        self.assertEqual(connection.execute("SELECT token,state FROM leases").fetchall(),
                                          [(issued[0].token, "allocated" if committed else "pending")])
                    policy.stop(operation_id="exact-main-policy")
                    policy.release_stopped(operation_id="exact-main-policy")
                    self.assertEqual(attempts, [issued[0].token, issued[0].token])
                    self.assertFalse(policy._retiring_plans); self.assertFalse(policy._needs_release)
                    if committed: self.assert_allocated_plans_retire_on_sample(ledger, issued)
                    else: self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
                finally: ledger.release, ledger.commit_ram = release, commit


if __name__ == "__main__": unittest.main()
