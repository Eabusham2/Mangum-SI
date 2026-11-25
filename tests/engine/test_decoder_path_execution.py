"""Isolated-prefill controller and tiny tensor proof; no model/Load execution."""
import copy
import importlib
import sys
import types
import unittest
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path

PACKAGE = "owned_decoder_execution_fixture"
package = types.ModuleType(PACKAGE)
package.__path__ = [str((Path(__file__).resolve().parents[2] / "engine") / "omni_core")]
sys.modules[PACKAGE] = package
PATH = importlib.import_module(PACKAGE + ".decoder_path_execution")
WHOLE = importlib.import_module(PACKAGE + ".whole_path_execution")


class FakeClock:
    now = 1_000
    def __call__(self): return self.now


class InertOps:
    relative_tolerance, absolute_tolerance = 2e-5, 1e-4
    def __init__(self):
        self.clock, self.epoch = FakeClock(), 1
        self.rows, self.calls = [], []
        self.callback = None
        self.allow_auto = True
        self.released, self.reference_calls = 0, 0
        self.current = self.plan("cpu", "native-cpu", "a")
        self.other = self.plan("mps", "native-metal", "b")
        self.counter = dict.fromkeys(WHOLE.COUNTERS, 0)
    def plan(self, device, mode, code):
        return {"executionDevice": device, "deviceId": code, "memoryGroupId": "ram:system",
            "backendMode": mode, "asyncDevices": [] if device == "cpu" else [device],
            "supported": True, "fallbackAcknowledged": False, "planSha256": code * 64}
    def supported(self): return True, "inert-owned-decoder"
    def quiescent(self): self.calls.append("quiescent")
    def retain_input(self, window, cue): return {"window": window, "cue": cue}
    def materialize_input(self, capture): return capture
    def release_input(self, capture): self.released += 1
    def retire_observation(self): pass
    def describe_input(self, capture): return {"inputShape": [1, 4], "cueShape": None}
    def native_state(self, session):
        return {"kind": "live-owner-epochs", "bindingSha256": WHOLE.digest(self.epoch),
            "ownerSessionId": session, "complete": True, "ownerVersions": {"fake-packed": self.epoch}}
    def binding(self, capture, session, capture_id, topology=None):
        return {"captureId": capture_id, "ownerSessionId": session, "policySha256": "1" * 64,
            "topologySha256": "2" * 64, "registrySha256": "3" * 64,
            "nativeStateSha256": WHOLE.digest(self.epoch), "workloadSha256": WHOLE.digest(capture),
            "geometrySha256": "4" * 64, "budgetSha256": "5" * 64}
    def candidates(self, acknowledge_cuda): return self.current, [self.current, self.other]
    def identity(self, binding, session, work_kind, stages):
        return {"ownerId": "owned", "ownerSessionId": session, "workKind": work_kind,
            "stageCoverage": list(stages), **{key: binding[key] for key in ("workloadSha256", "geometrySha256", "policySha256", "topologySha256", "budgetSha256")},
            "samplingContractSha256": "6" * 64, "cache": {"heat": "warm", "logicalStateSha256": "7" * 64,
                "backendInitialization": "warm"}, "nativeState": self.native_state(session)}
    def pure_scope(self, cancelled): return nullcontext()
    def calibration_reservation(self, samples, candidates): return nullcontext()
    def reference_output(self, capture, cancelled):
        self.reference_calls += 1
        return {"values": "same"}
    def output_contract(self, output): return WHOLE.digest(output["values"])
    def execute(self, candidate, capture, observation, cancelled):
        self.calls.append(candidate["executionDevice"])
        self.clock.now += 100 if candidate["executionDevice"] == "cpu" else 10
        self.counter["coreReadBytes"] += 16
        if observation:
            for stage in PATH.STAGES: observation.stage_completed(stage)
        if self.callback: self.callback(candidate)
        if cancelled.is_set(): raise InterruptedError("inert exact calibration stop")
        return {"values": "same"}
    def compare(self, reference, output):
        return {"equivalent": reference == output, "maximumAbsoluteLogitError": 0.0,
            "maximumAbsoluteStateError": 0.0, "actualLogitsSha256": "9" * 64,
            "actualOutputContractSha256": self.output_contract(output)}
    def release_output(self, output): pass
    def consumer_result(self, output):
        result = output["values"]
        self.release_output(output)
        return result
    @contextmanager
    def observation_resources(self, candidate, budget_sha):
        calls = {"n": 0}
        def reading():
            calls["n"] += 1
            return {"budgetSha256": budget_sha, "admissionComplete": True, "pressureObserved": False,
                "physicalGroups": {"ram:system": {"ceilingBytes": 1024, "observedPeakBytes": 100,
                    "peakObservation": "operation-start" if calls["n"] == 1 else "sampled-full-operation"}}}
        yield reading
    def synchronize(self, devices): return devices
    def counters(self): return dict(self.counter)
    def append_receipt(self, job, value):
        self.rows.append((job, copy.deepcopy(value)))
        return "receipt-" + str(len(self.rows))
    def receipts(self, job):
        return (value["observation"] for row_job, value in self.rows if row_job == job and value["phase"] == "measured")
    def admit_candidate(self, candidate): self.calls.append("admit:" + candidate["executionDevice"])
    def auto_allowed(self, candidate): return self.allow_auto
    def input_may_match(self, capture, window, cue): return len(window) == len(capture["window"])
    def matches_input(self, capture, window, cue): return capture == {"window": window, "cue": cue}


class DecoderExecutionFixtures(unittest.TestCase):
    def fixture(self):
        ops = InertOps()
        consumer = PATH.DecoderPathExecution("owned", ops, recorder=WHOLE.WholePathRecorder(clock_ns=ops.clock))
        self.addCleanup(consumer.close)
        consumer.capture_next()
        self.assertEqual(consumer.capture_call([1, 2, 3, 4], None, lambda: "normal-reply"), "normal-reply")
        review = consumer.prepare()
        return consumer, ops, review

    def test_actual_reachable_capture_compare_propose_apply_exact_operation_only(self):
        consumer, ops, review = self.fixture()
        result = consumer.calibrate(operation_id="main-call-1", reviewed=review["binding"])
        self.assertEqual(result["status"]["phase"], "proposal")
        self.assertEqual(result["proposal"]["candidate"]["executionDevice"], "mps")
        self.assertEqual(result["outputEquivalence"]["checked"], True)
        self.assertEqual(ops.reference_calls, 1)
        self.assertEqual(len([value for _job, value in ops.rows if value["phase"] == "warmup"]), 2)
        self.assertEqual(len([value for _job, value in ops.rows if value["phase"] == "measured"]), 6)
        for _job, value in ops.rows:
            self.assertEqual(value["operationId"], "main-call-1")
            self.assertNotIn("window", value)
        proposal = result["proposal"]
        status = consumer.apply(proposal_id=proposal["proposalId"], proposal_sha256=proposal["proposalSha256"])
        self.assertFalse(status["globalPlacementChanged"])
        self.assertFalse(status["retainedKvContinuationMeasured"])
        fallback = []
        self.assertEqual(consumer.execute_if_matching([1, 2, 3, 4], None, lambda: fallback.append(1)), "same")
        self.assertEqual(fallback, [])
        self.assertEqual(consumer.execute_if_matching([9], None, lambda: "original-placement"), "original-placement")
        self.assertEqual(consumer.status()["adoptedOperationCalls"], 1)
        with self.assertRaisesRegex(ValueError, "already-consumed"):
            consumer.apply(proposal_id=proposal["proposalId"], proposal_sha256=proposal["proposalSha256"])

    def test_capture_stop_race_preserves_exactly_one_normal_body_and_releases_borrow(self):
        ops = InertOps()
        consumer = PATH.DecoderPathExecution("owned", ops)
        self.addCleanup(consumer.close)
        consumer.capture_next()
        bodies = []
        def normal():
            bodies.append(1)
            consumer.stop()
            return "completed-normal-chat"
        self.assertEqual(consumer.capture_call([1], None, normal), "completed-normal-chat")
        self.assertEqual(bodies, [1])
        self.assertEqual(ops.released, 1)
        self.assertEqual(consumer.status()["phase"], "cancelled")

    def test_exact_queued_stop_refuses_only_that_calibration_without_running_reference(self):
        consumer, ops, review = self.fixture()
        consumer.stop(operation_id="queued-call")
        with self.assertRaises(InterruptedError):
            consumer.calibrate(operation_id="queued-call", reviewed=review["binding"])
        self.assertEqual(ops.reference_calls, 0)
        self.assertEqual(consumer.status()["phase"], "cancelled")
        other, other_ops, other_review = self.fixture()
        other.stop(operation_id="different-call")
        self.assertIsNotNone(other.calibrate(operation_id="actual-call", reviewed=other_review["binding"])["proposal"])

    def test_live_exact_stop_and_status_use_no_neural_callback_and_preserve_failed_receipt(self):
        consumer, ops, review = self.fixture()
        polls = []
        def stop(_candidate):
            polls.append(consumer.status()["phase"])
            consumer.stop(operation_id="unrelated-call")
            self.assertFalse(consumer.status()["cancellationRequested"])
            consumer.stop(operation_id="exact-call")
        ops.callback = stop
        with self.assertRaises(InterruptedError):
            consumer.calibrate(operation_id="exact-call", reviewed=review["binding"])
        self.assertEqual(polls, ["calibrating"])
        self.assertEqual(consumer.status()["phase"], "cancelled")
        self.assertEqual(ops.rows[0][1]["observation"]["status"], "cancelled")

    def test_changed_live_learned_epoch_never_adopts_or_passes_receipt(self):
        consumer, ops, review = self.fixture()
        ops.callback = lambda _candidate: setattr(ops, "epoch", ops.epoch + 1)
        with self.assertRaisesRegex(RuntimeError, "learned state"):
            consumer.calibrate(operation_id="epoch-change", reviewed=review["binding"])
        self.assertEqual(consumer.status()["phase"], "failed")
        row = ops.rows[0][1]["observation"]
        self.assertFalse(row["eligible"])
        self.assertIn("native-owner-fence-changed-during-operation", row["ineligibleReasons"])

    def test_real_output_mismatch_records_failure_and_does_not_silently_loosen_tolerance(self):
        consumer, ops, review = self.fixture()
        ops.compare = lambda _ref, _output: {"equivalent": False,
            "maximumAbsoluteLogitError": 1.0, "maximumAbsoluteStateError": 2.0}
        with self.assertRaisesRegex(RuntimeError, "float32 equivalence"):
            consumer.calibrate(operation_id="different-output", reviewed=review["binding"])
        self.assertEqual(consumer.status()["phase"], "failed")
        self.assertEqual(ops.rows[0][1]["observation"]["outputEquivalence"]["maximumAbsoluteStateError"], 2.0)
        self.assertIsNone(ops.rows[0][1]["observation"]["outputContractSha256"])

    def test_tolerance_only_match_never_issues_an_exact_lease(self):
        consumer, ops, review = self.fixture()
        literal_compare = ops.compare
        def compare(reference, output):
            result = literal_compare(reference, output)
            if ops.calls[-1] == "mps":
                result["actualOutputContractSha256"] = WHOLE.digest("one-bit-different")
            return result
        ops.compare = compare
        calibration = consumer.calibrate(operation_id="tolerance-only", reviewed=review["binding"])
        self.assertEqual(calibration["status"]["phase"], "prepared")
        failure = next(entry["observation"] for _job, entry in ops.rows
            if "observation" in entry and entry["observation"]["status"] == "failed")
        self.assertEqual(failure["status"], "failed")
        self.assertTrue(failure["outputEquivalence"]["equivalent"])
        self.assertFalse(failure["outputEquivalence"]["bitwiseEquivalent"])
        self.assertIsNone(failure["outputContractSha256"])
        self.assertIsNone(consumer.status()["proposal"])

    def test_non_exact_candidate_does_not_hide_faster_exact_plan_or_delete_its_own_prior_evidence(self):
        for rejects_on in (1, 4):
            with self.subTest(rejects_on=rejects_on):
                consumer, ops, _review = self.fixture()
                survivor = {**ops.plan("cuda:0", "explicit-cuda-cpu-tile", "c"), "fallbackAcknowledged": True}
                ops.candidates = lambda _ack: (ops.current, [ops.current, ops.other, survivor])
                review = consumer.prepare()
                original_compare = ops.compare
                attempts = 0
                def compare(reference, output):
                    nonlocal attempts
                    result = original_compare(reference, output)
                    if ops.calls[-1] == "mps":
                        attempts += 1
                        if attempts >= rejects_on:
                            result["actualOutputContractSha256"] = WHOLE.digest("wrong-rank-and-bytes")
                    return result
                ops.compare = compare
                calibration = consumer.calibrate(operation_id="keep-exact-alternative", reviewed=review["binding"])
                self.assertEqual(attempts, rejects_on)
                self.assertEqual(calibration["proposal"]["candidate"], survivor)
                rejected_rows = [entry["observation"] for _job, entry in ops.rows
                    if "observation" in entry and entry["observation"]["candidate"]["planSha256"] == ops.other["planSha256"]]
                self.assertEqual([row["status"] for row in rejected_rows], ["completed"] * (rejects_on - 1) + ["failed"])
                self.assertFalse(rejected_rows[-1]["eligible"])
                self.assertFalse(rejected_rows[-1]["outputEquivalence"]["bitwiseEquivalent"])
                selected = ops.rows[-1][1]
                self.assertEqual(selected["comparison"]["ignoredReceipts"], rejects_on - 1)  # Warmup isn't scored.
                self.assertIn(ops.other["planSha256"], selected["rejectedNumericalPlans"])
                proposal = calibration["proposal"]
                consumer.apply(proposal_id=proposal["proposalId"], proposal_sha256=proposal["proposalSha256"])
                self.assertEqual(consumer.execute_if_matching([1, 2, 3, 4], None, lambda: "ordinary"), "same")
                self.assertEqual(ops.calls[-1], survivor["executionDevice"])

    def test_mismatch_with_stop_or_native_completion_failure_is_not_candidate_only(self):
        for boundary in ("stop", "binding", "sync", "release"):
            with self.subTest(boundary=boundary):
                consumer, ops, _review = self.fixture()
                survivor = {**ops.plan("cuda:0", "explicit-cuda-cpu-tile", "c"), "fallbackAcknowledged": True}
                ops.candidates = lambda _ack: (ops.current, [ops.current, ops.other, survivor])
                review = consumer.prepare()
                original_compare = ops.compare
                stage_broken = False
                def compare(reference, output):
                    nonlocal stage_broken
                    result = original_compare(reference, output)
                    if ops.calls[-1] != "mps": return result
                    result["actualOutputContractSha256"] = WHOLE.digest("not-reference")
                    if boundary == "stop": consumer.stop(operation_id="mismatch-boundary")
                    if boundary == "binding": ops.epoch += 1
                    stage_broken = True
                    return result
                def synchronize(devices):
                    if stage_broken and boundary == "sync": raise OSError("completion refused")
                    return devices
                def release(_output):
                    nonlocal stage_broken
                    if stage_broken and boundary == "release":
                        stage_broken = False
                        raise OSError("release refused")
                ops.compare, ops.synchronize, ops.release_output = compare, synchronize, release
                expected = {"stop": (InterruptedError, "stopped"), "binding": (RuntimeError, "learned state"),
                    "sync": (RuntimeError, "native calibration boundary"), "release": (OSError, "release refused")}
                with self.assertRaisesRegex(*expected[boundary]):
                    consumer.calibrate(operation_id="mismatch-boundary", reviewed=review["binding"])
                self.assertNotIn("cuda:0", ops.calls)
                self.assertIsNone(consumer.status()["proposal"])

    def _applied_fixture(self):
        consumer, ops, review = self.fixture()
        proposal = consumer.calibrate(operation_id="verified-match", reviewed=review["binding"])["proposal"]
        consumer.apply(proposal_id=proposal["proposalId"], proposal_sha256=proposal["proposalSha256"])
        return consumer, ops

    def test_live_drift_or_checksum_pressure_retires_before_single_ordinary_fallback(self):
        for drift in ("result-changed", "no-checksum-budget"):
            with self.subTest(drift=drift):
                consumer, ops = self._applied_fixture()
                trace = []
                def execute(*_args):
                    trace.append("candidate")
                    return {"values": "different" if drift == "result-changed" else "same"}
                def checksum(output):
                    if drift == "no-checksum-budget": raise MemoryError("optional RAM refused")
                    return WHOLE.digest(output["values"])
                ops.execute, ops.output_contract = execute, checksum
                ops.release_output = lambda _output: trace.append("retire")
                def fallback():
                    trace.append("ordinary")
                    self.assertTrue(PATH._REPLAY.get())
                    return "ordinary"
                self.assertEqual(consumer.execute_if_matching([1, 2, 3, 4], None, fallback), "ordinary")
                self.assertEqual(trace, ["candidate", "retire", "ordinary"])
                self.assertIsNone(consumer._lease)
                self.assertEqual(consumer.status()["phase"], "prepared")
                self.assertEqual(consumer.status()["adoptedOperationCalls"], 0)

    def test_late_explicit_stop_wins_but_independent_hash_stop_still_propagates(self):
        for reason in ("binding", "retirement", "independent-stop"):
            with self.subTest(reason=reason):
                consumer, ops = self._applied_fixture()
                trace = []
                if reason == "binding":
                    original = ops.binding
                    def binding(*args, **kwargs):
                        result = original(*args, **kwargs)
                        if trace == ["verified"]: consumer.stop()
                        return result
                    ops.binding = binding
                elif reason == "retirement":
                    def retire(output):
                        ops.release_output(output)
                        consumer.stop()
                        return output["values"]
                    ops.consumer_result = retire
                marker = InterruptedError("actual request Stop in proof")
                def contract(output):
                    trace.append("verified")
                    if reason == "independent-stop": raise marker
                    return WHOLE.digest(output["values"])
                ops.output_contract = contract
                ops.release_output = lambda _output: trace.append("retired")
                def fallback():
                    trace.append("fallback")
                    return "ordinary"
                if reason == "independent-stop":
                    with self.assertRaises(InterruptedError) as caught:
                        consumer.execute_if_matching([1, 2, 3, 4], None, fallback)
                    self.assertIs(caught.exception, marker)
                    self.assertEqual(trace, ["verified", "retired"])
                else:
                    self.assertEqual(consumer.execute_if_matching([1, 2, 3, 4], None, fallback), "ordinary")
                    self.assertEqual(trace, ["verified", "retired", "fallback"])
                self.assertEqual(consumer.status()["adoptedOperationCalls"], 0)
                self.assertIsNone(consumer._lease)

    def test_replay_scope_exit_failure_retires_candidate_and_preserves_exact_stop_on_refused_cleanup(self):
        consumer, ops = self._applied_fixture()
        candidate = {"values": "same"}
        marker, refusal = InterruptedError("original scope Stop"), OSError("release not acknowledged")
        releases = []
        @contextmanager
        def scope(_cancel):
            yield
            raise marker
        def release(output):
            releases.append(output)
            if len(releases) == 1: raise refusal
        ops.execute = lambda *_args: candidate
        ops.pure_scope, ops.release_output = scope, release
        with self.assertRaises(InterruptedError) as stopped:
            consumer.execute_if_matching([1, 2, 3, 4], None, lambda: self.fail("real Stop cannot replay ordinary compute"))
        self.assertIs(stopped.exception, marker)
        self.assertIs(marker.cleanup_error, refusal)
        self.assertIs(marker.retirement_owner, candidate)
        self.assertEqual(releases, [candidate])
        self.assertFalse(PATH._REPLAY.get())
        self.assertIsNone(consumer._lease)
        self.assertEqual(consumer.status()["adoptedOperationCalls"], 0)
        ops.release_output(marker.retirement_owner)
        self.assertEqual(releases, [candidate, candidate])

    def test_actual_selection_stream_authenticates_rejected_rows_without_a_second_read(self):
        for tamper in ("drop", "invalid-checksum", "recomputed-checksum"):
            with self.subTest(tamper=tamper):
                consumer, ops, review = self.fixture()
                original_compare, original_receipts = ops.compare, ops.receipts
                measured_alternative = 0
                def compare(reference, output):
                    nonlocal measured_alternative
                    result = original_compare(reference, output)
                    if ops.calls[-1] == "mps":
                        measured_alternative += 1
                        if measured_alternative == 2:  # First measured row fails; warmup is intact.
                            result["actualOutputContractSha256"] = WHOLE.digest("not-reference")
                    return result
                reads = []
                def receipts(job):
                    reads.append(job)
                    for original in original_receipts(job):
                        if original["status"] != "failed":
                            yield original
                            continue
                        if tamper == "drop": continue
                        row = {**original, "totalNanoseconds": "1"}
                        if tamper == "recomputed-checksum":
                            row["receiptSha256"] = WHOLE.digest({key: value for key, value in row.items() if key != "receiptSha256"})
                        yield row
                ops.compare, ops.receipts = compare, receipts
                with self.assertRaisesRegex(RuntimeError, "custody"):
                    consumer.calibrate(operation_id="changed-evidence", reviewed=review["binding"])
                self.assertEqual(len(reads), 1)
                self.assertIsNone(consumer.status()["proposal"])

    def test_manual_policy_and_stale_input_do_not_become_a_global_auto_override(self):
        consumer, ops, review = self.fixture()
        proposal = consumer.calibrate(operation_id="manual-policy", reviewed=review["binding"])["proposal"]
        ops.allow_auto = False
        with self.assertRaisesRegex(RuntimeError, "policy"):
            consumer.apply(proposal_id=proposal["proposalId"], proposal_sha256=proposal["proposalSha256"])
        self.assertIsNone(consumer._lease)
        self.assertFalse(consumer.status()["globalPlacementChanged"])

    def test_new_cpu_compute_receipt_synchronizes_actual_metal_home_output_both_before_and_after(self):
        ops = InertOps()
        consumer = PATH.DecoderPathExecution("owned", ops)
        self.addCleanup(consumer.close)
        binding = ops.binding({"window": [1], "cue": None}, consumer.owner_session, "captured")
        identity = ops.identity(binding, consumer.owner_session, PATH.WORK_KIND, PATH.STAGES)
        plan = {**consumer._primitive(ops.current), "asyncDevices": ["mps"]}
        calls = []
        def synchronize(devices):
            calls.append(devices)
            ops.clock.now += 7
            return devices
        recorder = WHOLE.WholePathRecorder(clock_ns=ops.clock)
        with ops.observation_resources(ops.current, binding["budgetSha256"]) as readings:
            observation = recorder.begin(identity, plan, synchronize=synchronize, counters=ops.counters, resources=readings)
            for stage in PATH.STAGES: observation.stage_completed(stage)
            ops.clock.now += 10
            receipt = observation.finish(native_state_after=ops.native_state(consumer.owner_session), output_contract_sha256="8" * 64)
        self.assertTrue(receipt["eligible"])
        self.assertEqual(calls, [("mps",), ("mps",)])
        self.assertEqual(receipt["totalNanoseconds"], "17")
        self.assertEqual(receipt["priorWorkDrainExcludedNanoseconds"], "7")
        self.assertEqual(receipt["candidate"]["backendMode"], "native-cpu")

    def test_new_capture_admission_failure_does_not_retry_or_cancel_the_normal_body(self):
        ops = InertOps()
        consumer = PATH.DecoderPathExecution("owned", ops)
        self.addCleanup(consumer.close)
        consumer.capture_next()
        def refuse(_window, _cue): raise RuntimeError("inert resource pressure")
        ops.retain_input = refuse
        calls = []
        for _ in range(2):
            self.assertEqual(consumer.capture_call([1], None, lambda: calls.append(1) or "normal"), "normal")
        self.assertEqual(calls, [1, 1])
        self.assertEqual(consumer.status()["phase"], "failed")
        self.assertFalse(consumer.status()["cancellationRequested"])

    def test_new_serial_stop_cleanup_releases_input_and_cannot_retire_a_new_capture(self):
        consumer, ops, review = self.fixture()
        consumer.stop()
        self.assertEqual(ops.released, 0)  # No tensor cleanup on flags-only lane.
        consumer.release_stopped()
        self.assertEqual(ops.released, 1)
        self.assertIsNone(consumer.status()["captureId"])
        consumer.capture_next()
        with self.assertRaisesRegex(RuntimeError, "active/new"):
            consumer.release_stopped()
        self.assertEqual(consumer.status()["phase"], "awaiting-normal-input")

    def test_new_cancelled_calibration_releases_input_at_serial_completion(self):
        consumer, ops, review = self.fixture()
        ops.callback = lambda _candidate: consumer.stop(operation_id="cancel-and-release")
        with self.assertRaises(InterruptedError):
            consumer.calibrate(operation_id="cancel-and-release", reviewed=review["binding"])
        self.assertEqual(ops.released, 1)
        self.assertIsNone(consumer._capture)
        self.assertIsNone(consumer._review)


class NativeReadoutContractTests(unittest.TestCase):
    def test_actual_sqlite_readout_evidence_rejects_only_the_inexact_plan_in_one_read(self):
        from tempfile import TemporaryDirectory
        import json
        import torch
        native = importlib.import_module(PACKAGE + ".decoder_execution_native")
        offload = importlib.import_module(PACKAGE + ".offload")
        persistence = importlib.import_module(PACKAGE + ".persistence")
        class Owner: pass
        with TemporaryDirectory(prefix="omni-exact-calibration-evidence-") as directory:
            owner = Owner()
            owner.brain_id = "exact-calibration-evidence-fixture"
            owner.resource_policy = offload.ResourcePolicy(Path(directory), execution_device="cpu", disk_reserve_bytes=0,
                shared_resource_owner_id=owner.brain_id, shared_storage_pool_bytes=32 * offload.MIB)
            with closing(persistence.EventLog(Path(directory) / "events.sqlite3", owner.brain_id)) as owner.events:
                real = native.NativeDecoderExecutionOps(owner)
                consumer, ops, _review = DecoderExecutionFixtures.fixture(self)
                survivor = {**ops.plan("cuda:0", "explicit-cuda-cpu-tile", "c"), "fallbackAcknowledged": True}
                ops.candidates = lambda _ack: (ops.current, [ops.current, ops.other, survivor])
                review = consumer.prepare()
                reference = {"logits": torch.tensor([[1., 1.]], dtype=torch.float32), "state": torch.tensor([[.5]])}
                alternate = {**reference, "logits": reference["logits"].clone()}
                alternate["logits"][0, 1] = torch.nextafter(alternate["logits"][0, 1], torch.tensor(2.))
                original = ops.execute
                attempts = 0
                def execute(plan, capture, observation, cancelled):
                    nonlocal attempts
                    original(plan, capture, observation, cancelled)
                    if plan["executionDevice"] == "mps":
                        attempts += 1
                        if attempts > 1: return alternate  # warmup exact, first measured row not exact
                    return reference
                ops.execute = execute  # Fixed tensors/synthetic plan timings, no decoder or GPU dispatch.
                ops.reference_output = lambda *_args: reference
                ops.compare, ops.output_contract = real.compare, real.output_contract
                ops.append_receipt, ops.receipts = real.append_receipt, real.receipts
                queries = []
                owner.events.connection.set_trace_callback(lambda sql: queries.append(sql)
                    if sql.startswith("SELECT sequence,length(CAST(payload_json AS BLOB))") else None)
                result = consumer.calibrate(operation_id="real-journal", reviewed=review["binding"])
                self.assertEqual(result["proposal"]["candidate"], survivor)
                self.assertEqual((attempts, len(queries)), (2, 1))
                payloads = [json.loads(row[0]) for row in owner.events.connection.execute(
                    "SELECT payload_json FROM events WHERE kind='decoder-execution' ORDER BY sequence")]
                failed = next(row["observation"] for row in payloads if row["phase"] == "measured"
                    and row["observation"]["status"] == "failed")
                self.assertTrue(failed["outputEquivalence"]["equivalent"])
                self.assertFalse(failed["outputEquivalence"]["argmaxAgreement"])
                self.assertFalse(failed["outputEquivalence"]["bitwiseEquivalent"])
                self.assertIn(ops.other["planSha256"], payloads[-1]["rejectedNumericalPlans"])
                self.assertEqual(owner.resource_policy.shared_ledger.status()["ramEscrowBytes"], 0)

    def test_exact_native_contract_catches_ulp_tie_signed_zero_and_type_on_real_quota(self):
        from tempfile import TemporaryDirectory
        import torch
        native = importlib.import_module(PACKAGE + ".decoder_execution_native")
        offload = importlib.import_module(PACKAGE + ".offload")
        class Owner: pass
        with TemporaryDirectory(prefix="omni-prefill-typed-readout-") as directory:
            owner = Owner()
            owner.resource_policy = offload.ResourcePolicy(Path(directory), execution_device="cpu", disk_reserve_bytes=0,
                shared_resource_owner_id="isolated-readout-contract-fixture", shared_storage_pool_bytes=32 * offload.MIB)
            ops = native.NativeDecoderExecutionOps(owner)
            reference = {"logits": torch.tensor([[1., 1.]], dtype=torch.float32), "state": torch.tensor([[0.]])}
            contract = ops.output_contract(reference)
            same = {key: tensor.clone() for key, tensor in reference.items()}
            self.assertEqual(ops.compare(reference, same)["actualOutputContractSha256"], contract)
            perturbed = {**same, "logits": same["logits"].clone()}
            perturbed["logits"][0, 1] = torch.nextafter(perturbed["logits"][0, 1], torch.tensor(2.))
            comparison = ops.compare(reference, perturbed)
            self.assertTrue(comparison["equivalent"])
            self.assertFalse(comparison["argmaxAgreement"])
            self.assertNotEqual(comparison["actualOutputContractSha256"], contract)
            signed = ops.compare(reference, {**same, "state": torch.tensor([[-0.]])})
            self.assertTrue(signed["equivalent"])
            self.assertEqual(signed["maximumAbsoluteStateError"], 0.0)
            self.assertNotEqual(signed["actualOutputContractSha256"], contract)
            self.assertNotEqual(ops.output_contract({**same, "state": same["state"].double()}), contract)
            self.assertNotEqual(ops.output_contract({**same, "state": same["state"].view(-1)}), contract)
            self.assertEqual(owner.resource_policy.shared_ledger.status()["ramEscrowBytes"], 0)

    def test_active_native_extension_declines_before_capture_or_matching_input_reads(self):
        native = importlib.import_module(PACKAGE + ".decoder_execution_native")
        backend = importlib.import_module(PACKAGE + ".trusted_backend_extensions")
        class Owner: pass
        class Unreadable:
            def __getitem__(self, _key): raise AssertionError("optional capture was accessed under an active extension")
        owner = Owner()
        ops = native.NativeDecoderExecutionOps(owner)
        scope = backend._BackendRequestScope(types.SimpleNamespace(), "chat", {}, "readout-fixture",
            {"brainId": "test", "descriptors": []}, "a" * 64)
        token = backend._ACTIVE.set(scope)
        try:
            self.assertEqual(ops.supported(), (False, "active-backend-extension-requires-ordinary-prefill"))
            self.assertFalse(ops.input_may_match(Unreadable(), None, None))
        finally:
            backend._ACTIVE.reset(token)
            scope.close()


if __name__ == "__main__": unittest.main()
