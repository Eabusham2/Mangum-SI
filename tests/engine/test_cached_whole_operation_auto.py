"""Tiny cached-controller fixtures, never constructs a decoder or Brain."""
import copy
import importlib
import types
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_operation_auto_policy import Ops, AUTO, WHOLE, lose_first_plan_release_ack, sqlite_plan_reservations

REGISTRY = importlib.import_module(AUTO.__package__ + ".operation_auto_registry")
LAYOUT = importlib.import_module(AUTO.__package__ + ".cached_operation_layout")


class Cache:
    def __init__(self, values): self.values, self.closed = list(values), False
    def close(self): self.closed = True


class Trial:
    def __init__(self, values, sample, rng, activity):
        self.cache, self.sample, self.rng_state, self.activity = Cache(values), sample, rng, activity
        self.neural_state, self.taken = activity, False
        self.contract = WHOLE.digest([values, sample, rng, activity])
    def take_cache(self): self.taken = True; return self.cache
    def close(self):
        if not self.taken: self.cache.close()


class TextOps:
    def __init__(self, host):
        self.host, self.calls, self.trials, self.mismatch, self.callback = host, [], [], None, None
        self.valid, self.released = True, 0
        self.kind = REGISTRY.CACHED_KINDS[0]
        self.activity = "original-activity"
    def valid_frontier(self, *_args): return self.valid
    def capture_frontier(self, window, cue, cache, generator, sampling, session, review, *, stopped=None):
        length = len(window)
        ends = ([length - 1] if length <= 17 else [16, length - 1])
        row = {"owner": "actual.attention.key", "axis": 2, "shape": [1, 2, length - 1, 4], "dtype": "float32", "tokenBytes": 32,
            "pageTokens": 16, "tileBudgetBytes": 65536, "previousPageTokens": 16, "ends": ends,
            "configuredKeyTokens": 64, "maximumSafeKeyTokens": 64}
        context = LAYOUT.cached_operation_range(length, 256, [row])
        state = self.host.state(session)
        binding = review["binding"]
        identity = {"ownerId": "owned", "ownerSessionId": session, "workKind": self.kind, "stageCoverage": REGISTRY.CACHED_STAGES,
            "workloadSha256": WHOLE.digest([window, cue, cache.values, generator.state]), "geometrySha256": WHOLE.digest(length),
            "samplingContractSha256": WHOLE.digest(sampling), "policySha256": self.host.policy, "topologySha256": "2" * 64, "budgetSha256": "4" * 64,
            "cache": {"heat": "warm", "logicalStateSha256": WHOLE.digest(cache.values), "backendInitialization": "warm"}, "nativeState": state}
        return {"window": list(window), "cue": cue, "cache": cache, "values": list(cache.values), "generator": generator, "rng": generator.state,
            "sampling": sampling, "identity": identity, "contextRange": context, "originalActivity": self.activity,
            "stratumKey": WHOLE.digest([self.kind, context, LAYOUT.sampling_inference_class(sampling), binding]),
            "planContract": {"geometrySha256": WHOLE.digest(context), "contextRange": context,
                "numericGate": "exact-cache-connected-activity-neural-sampling-equality",
                "reuseBasis": "same-validated-operator-page-layout-range-current-owner-policy-inference"}}
    def frontier_unchanged(self, op, session):
        return (op["cache"].values == op["values"] and not op["cache"].closed and op["generator"].state == op["rng"]
            and self.operation_state(op, session) == op["identity"]["nativeState"])
    def operation_state(self, op, session): return self.host.state(session)
    def calibration_reservation(self, *_args): return nullcontext()
    def pure_scope(self, flags): return nullcontext()
    def observation_resources(self, *args): return self.host.observation_resources(*args)
    def synchronize(self, devices): return devices
    def counters(self): return self.host.counters()
    def auto_allowed(self, candidate): return True
    def execute(self, candidate, op, observer, flags):
        self.calls.append((candidate["executionDevice"], list(op["window"]), observer is not None))
        self.host.clock.now += 100 if candidate == self.host.current else 10
        self.host.counter["attentionReadBytes"] += 8
        if observer is not None:
            for stage in REGISTRY.CACHED_STAGES: observer.stage_completed(stage)
        values, token, rng = [*op["values"], op["window"][-1]], op["window"][-1] + 1, op["rng"] + 1
        sample, activity = (token, -0.5, 0.25), ["fresh-neural", op["window"][-1]]
        if candidate == self.host.other:
            if self.mismatch == "cache": values[-1] += 1
            if self.mismatch == "token": sample = (token + 1, -0.5, 0.25)
            if self.mismatch == "rng": rng += 1
            if self.mismatch == "activity": activity[-1] += 1
            if self.mismatch == "entropy": sample = (token, -0.5, 0.25000000000000006)
        result = Trial(values, sample, rng, activity); self.trials.append(result)
        if self.callback: self.callback(candidate)
        return result
    def exact_output(self, reference, trial): return reference.contract == trial.contract
    def output_descriptor(self, trial): return {"kind": self.kind}
    def check_output(self, trial, descriptor): assert descriptor == {"kind": self.kind}
    def publish_activity(self, trial): self.activity = trial.activity
    def restore_published_activity(self, op): self.activity = op["originalActivity"]
    def commit_sampling(self, op, trial):
        if op["generator"].state != op["rng"]: return None
        op["generator"].state = trial.rng_state
        return trial.sample
    def rebind_original(self, op, session): pass
    def release_frontier(self, op): self.released += 1


class CompleteCachedPolicyCases(unittest.TestCase):
    def fixture(self):
        host = Ops(); host.cached_operations = TextOps(host)
        policy = AUTO.OperationAutoPolicy("owned", host, recorder=WHOLE.WholePathRecorder(clock_ns=host.clock))
        self.addCleanup(policy.close); review = policy.prepare()
        policy.arm(operation_id="exact-unified-main", reviewed=review["binding"])
        return policy, host, host.cached_operations, review

    def consume(self, policy, *, values=None, remaining=90, boundary=None):
        window = values or [1, 2, 3, 4, 5]
        cache, rng, calls, owner = Cache(window[:-1]), types.SimpleNamespace(state=12), [], {}
        sampling = {"temperature": 0.65, "top_k": 8, "noise": 0.0, "text_boundaries": None, "remaining_tokens": remaining}
        def serve(new_cache, neural):
            calls.append("world"); owner["cache"], owner["neural"] = new_cache, neural
            if boundary: return boundary(rng)
            return True
        def original(serve_boundary=True):
            calls.append("normal")
            self.assertFalse(cache.closed)
            cache.values.append(window[-1])
            if serve_boundary: serve(cache, ["ordinary"])
            else: owner["cache"] = cache
            rng.state += 1
            return ("ordinary", -0.5, 0.25)
        result = policy.consume_cached(window=window, cue=None, cache=cache, generator=rng, sampling=sampling,
            flags_cancelled=lambda: False, before_sample=serve, fallback=original, fallback_after_boundary=lambda: original(False))
        return result, cache, rng, calls, owner

    def test_unified_v2_registry_and_complete_fresh_range_reuse_not_per_token_requalification(self):
        policy, host, ops, review = self.fixture()
        self.assertEqual(review["version"], 2); self.assertNotIn("stageCoverage", review)
        self.assertEqual({entry["workKind"] for entry in review["stageCoverageByWorkKind"]}, set(review["supportedWorkKinds"]))
        result, old, rng, calls, owner = self.consume(policy)
        self.assertEqual(result, (6, -0.5, 0.25)); self.assertEqual(calls, ["world"]); self.assertTrue(old.closed)
        self.assertEqual(rng.state, 13); self.assertEqual(len(ops.calls), 11)
        self.assertEqual(owner["cache"].values, [1, 2, 3, 4, 5])
        result, old, rng, calls, owner = self.consume(policy, values=[9, 8, 7, 6, 5, 4], remaining=89)
        self.assertEqual(result, (5, -0.5, 0.25)); self.assertEqual(calls, ["world"])
        self.assertEqual(len(ops.calls), 12); self.assertEqual(owner["cache"].values, [9, 8, 7, 6, 5, 4])
        plan = policy.plans()["plans"][0]
        self.assertEqual((plan["contextRange"]["minimumTokens"], plan["contextRange"]["maximumTokens"]), (2, 16))
        self.assertEqual(plan["numericGate"], "exact-cache-connected-activity-neural-sampling-equality")
        self.assertFalse(plan["unseenInputOrFrontierWasPreviouslyMeasured"]); self.assertFalse(plan["wholeBrainOrTrainingCovered"])

    def test_real_page_transition_and_participating_epoch_requalify_not_old_output_reuse(self):
        policy, host, ops, _review = self.fixture(); self.consume(policy)
        self.consume(policy, values=list(range(17))); self.assertEqual(len(ops.calls), 22)
        host.epoch += 1; self.consume(policy); self.assertEqual(len(ops.calls), 33)

    def test_stale_text_plan_retries_only_its_release_and_keeps_original_rng_and_world_boundary(self):
        ledger, issued, reserve = sqlite_plan_reservations(self)
        policy, host, ops, _review = self.fixture()
        host.reserve_plan = reserve
        self.assertEqual(self.consume(policy)[0], (6, -0.5, 0.25))
        old_lease, = issued
        host.epoch += 1
        with lose_first_plan_release_ack(ledger, policy) as (fault, attempts):
            result, old, rng, calls, owner = self.consume(policy)
        self.assertEqual((result, calls, rng.state), (("ordinary", -.5, .25), ["normal", "world"], 13))
        self.assertIs(owner["cache"], old)
        self.assertFalse(old.closed)
        self.assertEqual(attempts, [(old_lease.token, True), (old_lease.token, False)])
        self.assertIs(fault.retirement_owner, policy)
        self.assertEqual((policy.plans()["total"], len(ops.calls), len(issued)), (0, 11, 1))
        self.assertFalse(policy._retiring_plans)
        self.assertGreater(ledger.status()["ramEscrowBytes"], 0)
        self.assertEqual(ledger.status(observed_ns=ledger.now_ns(), verified=True)["ramEscrowBytes"], 0)

    def test_exact_cache_activity_entropy_token_rng_mismatches_keep_home_then_skip_same_pool(self):
        for mismatch in ("cache", "activity", "entropy", "token", "rng"):
            with self.subTest(mismatch=mismatch):
                policy, host, ops, _review = self.fixture(); ops.mismatch = mismatch
                result, old, rng, calls, owner = self.consume(policy)
                self.assertEqual(result[0], "ordinary"); self.assertEqual(calls, ["normal", "world"])
                self.assertFalse(old.closed); self.assertEqual(rng.state, 13)
                self.consume(policy, values=[2, 3, 4, 5, 6], remaining=89)
                self.assertEqual(len(ops.calls), 11)

    def test_private_stop_before_delivery_preserves_original_chat_once_and_no_future_pool(self):
        policy, host, ops, _review = self.fixture()
        ops.callback = lambda _candidate: policy.stop(operation_id="exact-unified-main")
        result, old, rng, calls, owner = self.consume(policy)
        self.assertEqual(result[0], "ordinary"); self.assertEqual(calls, ["normal", "world"])
        self.assertFalse(old.closed); self.assertEqual(rng.state, 13); self.assertEqual(ops.released, 1)
        self.assertEqual(policy.status()["phase"], "cancelled")
        before = len(ops.calls); self.consume(policy); self.assertEqual(len(ops.calls), before)

    def test_world_rng_change_uses_original_new_rng_without_repeating_callback_or_retaining_trials(self):
        policy, host, ops, _review = self.fixture()
        def boundary(rng): rng.state = 100; return True
        result, old, rng, calls, owner = self.consume(policy, boundary=boundary)
        self.assertEqual(result[0], "ordinary"); self.assertEqual(calls, ["world", "normal"])
        self.assertEqual(rng.state, 101); self.assertIs(owner["cache"], old)
        self.assertTrue(all(trial.cache.closed for trial in ops.trials))

    def test_real_boundary_exception_is_not_caught_and_replayed(self):
        policy, host, ops, _review = self.fixture()
        def broken(_rng): raise ValueError("actual user-boundary error")
        with self.assertRaisesRegex(ValueError, "actual user-boundary"): self.consume(policy, boundary=broken)
        self.assertEqual(len(ops.calls), 11); self.assertEqual(ops.released, 1)

    def test_late_private_stop_applies_after_linearized_real_delivery_not_to_chat(self):
        policy, host, ops, _review = self.fixture()
        def stop_after_commit_started(_rng): policy.stop(operation_id="exact-unified-main"); return True
        result, old, rng, calls, owner = self.consume(policy, boundary=stop_after_commit_started)
        self.assertEqual(result, (6, -0.5, 0.25)); self.assertEqual(calls, ["world"])
        self.assertTrue(old.closed); self.assertFalse(owner["cache"].closed); self.assertEqual(rng.state, 13)
        self.assertEqual(policy.status()["phase"], "cancelled")

    def test_unavailable_frontier_or_changed_hardware_uses_unchanged_original_once(self):
        policy, host, ops, _review = self.fixture(); ops.valid = False
        result, old, rng, calls, owner = self.consume(policy)
        self.assertEqual(result[0], "ordinary"); self.assertEqual(ops.calls, [])
        ops.valid = True; host.policy = "9" * 64
        result, old, rng, calls, owner = self.consume(policy)
        self.assertEqual(result[0], "ordinary"); self.assertEqual(calls, ["normal", "world"])
        self.assertEqual(policy.status()["phase"], "failed-fallback")

    def test_plan_admission_failure_releases_trials_and_does_not_repeat_an_unstorable_qualification_pool(self):
        policy, host, ops, _review = self.fixture(); host.plan_capacity = 0
        result, old, rng, calls, owner = self.consume(policy)
        self.assertEqual(result[0], "ordinary"); self.assertEqual(calls, ["normal", "world"])
        self.assertFalse(old.closed); self.assertEqual(rng.state, 13)
        self.assertTrue(all(trial.cache.closed for trial in ops.trials)); self.assertEqual(policy.plans()["total"], 0)
        self.assertEqual(policy.status()["phase"], "failed-fallback")
        before = len(ops.calls); self.consume(policy)
        self.assertEqual(len(ops.calls), before)

    def test_failed_exact_restore_raises_without_replaying_original_live_computation(self):
        policy, host, ops, _review = self.fixture()
        class RestoreRequired(RuntimeError): native_owner_restore_required = True
        def fail(_candidate): raise RestoreRequired("source packed owner could not be restored")
        ops.callback = fail
        with self.assertRaisesRegex(RestoreRequired, "could not be restored"): self.consume(policy)
        self.assertEqual(ops.released, 1); self.assertEqual(len(ops.calls), 1)
        self.assertEqual(policy.status()["phase"], "failed-fallback")

    def test_unreturned_native_trial_keeps_original_stop_and_cleanup_after_journal_failure(self):
        policy, host, ops, _review = self.fixture()
        stop = InterruptedError("original retained native Stop")
        refusal = OSError("release of original working grant refused")
        retries = []
        holder = types.SimpleNamespace(operation_error=stop, cleanup_error=refusal,
            close=lambda: retries.append("retire original native holder"))

        def producer_failed(_candidate, operation, _observer, _stopped):
            operation["_failedNativeCachedTrial"] = holder
            raise stop

        with (
            patch.object(ops, "execute", side_effect=producer_failed),
            patch.object(host, "append_receipt", side_effect=OSError("observation journal refused")),
        ):
            with self.assertRaises(InterruptedError) as caught:
                self.consume(policy)
        self.assertIs(caught.exception, stop)
        self.assertIs(stop.cleanup_error, refusal)
        self.assertIs(stop.retirement_owner, policy)
        self.assertEqual((retries, ops.released), ([], 1))
        self.assertIsNone(holder.operation_error)
        self.assertIsNone(holder.cleanup_error)

        policy.stop(operation_id="exact-unified-main")
        policy.release_stopped(operation_id="exact-unified-main")
        self.assertEqual(retries, ["retire original native holder"])
        self.assertIsNone(policy._cached_retirement)

    def test_same_stop_and_failed_trial_remain_retryable_after_original_frontier_retires(self):
        package = AUTO.__package__
        snapshot = importlib.import_module(package + ".cached_activity_snapshot")
        native = importlib.import_module(package + ".cached_whole_operation_native")
        ledger_type = importlib.import_module(package + ".shared_resource_ledger").SharedResourceLedger
        for before_world in (False, True):
            with self.subTest(before_world=before_world), TemporaryDirectory(prefix="omni-cached-auto-retire-") as folder:
                policy, _, ops, _ = self.fixture()
                ledger = ledger_type(Path(folder) / "quota.sqlite3")
                ledger.register_owner("owned", 4096)
                def reserve(size):
                    return ledger.reserve("owned", "ram", size, ram_budget_bytes=4096, observed_ram_bytes=0, verified=True)
                failed, sibling = reserve(47), reserve(53)
                actual_stop = InterruptedError("original cached Stop")
                refused = OSError("injected failure before real release")
                release, execute, unchanged = ledger.release, ops.execute, ops.frontier_unchanged
                attempts, world, held, stale = [], [], [], True
                def fault(token):
                    attempts.append(token)
                    if stale and token == failed.token:
                        self.assertTrue(policy._active)
                        with self.assertRaisesRegex(RuntimeError, "stopped serial boundary"):
                            policy.release_stopped(operation_id="exact-unified-main")
                        raise refused
                    return release(token)
                def early_stop(op, session):
                    ops.frontier_unchanged = unchanged
                    policy.stop(operation_id="exact-unified-main")
                    raise actual_stop
                def trial_with_real_lease(*args):
                    fixture_trial = execute(*args)
                    if len(ops.calls) != (2 if before_world else 1): return fixture_trial
                    fork = snapshot.CacheFork(fixture_trial.cache)
                    fork.leases.extend((failed, sibling))
                    trial = native.CompleteCachedTrial(fork, fixture_trial.sample, fixture_trial.rng_state,
                        [(None, None, fixture_trial.activity)], fixture_trial.contract)
                    held.append(trial)
                    if before_world: ops.frontier_unchanged = early_stop
                    return trial
                def boundary(rng):
                    world.append(rng)
                    policy.stop(operation_id="exact-unified-main")
                    raise actual_stop
                ledger.release, ops.execute = fault, trial_with_real_lease
                with self.assertRaises(InterruptedError) as caught: self.consume(policy, boundary=boundary)
                self.assertIs(caught.exception, actual_stop)
                self.assertIs(actual_stop.cleanup_error, refused)
                self.assertIs(actual_stop.retirement_owner, policy)
                self.assertEqual(len(world), 0 if before_world else 1)
                if world: self.assertEqual(world[0].state, 12)
                self.assertTrue(all(trial.cache.closed for trial in ops.trials))
                self.assertEqual(ops.released, 1)
                self.assertFalse(policy._active); self.assertFalse(policy._committing)
                self.assertTrue(policy._needs_release)
                self.assertEqual(policy._cached_retirement, (held, None))
                self.assertEqual(held[0].fork.leases, [failed])
                self.assertEqual(attempts, [sibling.token, failed.token])
                self.assertEqual(ledger.status()["ramEscrowBytes"], 47)
                stale = False
                self.assertEqual(policy.release_stopped(operation_id="exact-unified-main")["phase"], "cancelled")
                self.assertEqual(attempts, [sibling.token, failed.token, failed.token])
                self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
                self.assertEqual(ops.released, 1)
                self.assertIsNone(policy._cached_retirement); self.assertFalse(policy._needs_release)

    def test_unknown_frontier_rebind_or_release_never_replays_or_retries_an_empty_stack(self):
        for failing in ("rebind", "release"):
            with self.subTest(failing=failing):
                policy, _, ops, _ = self.fixture()
                ops.mismatch = "activity"  # The measured HOME choice would otherwise fall back.
                capture = ops.capture_frontier
                events, frontiers, worlds = [], [], []
                refused = OSError("unknown original cached frontier " + failing)
                def close_scope():
                    events.append("scope")
                    if failing == "release": raise refused
                def capture_with_stack(*args, **kwargs):
                    op = capture(*args, **kwargs)
                    stack = op["stack"] = ExitStack()
                    stack.callback(close_scope)
                    frontiers.append(op)
                    return op
                def rebind(op, session):
                    self.assertIs(op, frontiers[0]); self.assertTrue(policy._active)
                    events.append("rebind")
                    if failing == "rebind": raise refused
                def release(op):
                    self.assertIs(op, frontiers[0]); self.assertTrue(policy._active)
                    events.append("release")
                    op["stack"].close()
                ops.capture_frontier, ops.rebind_original, ops.release_frontier = capture_with_stack, rebind, release
                with self.assertRaises(OSError) as caught: self.consume(policy, boundary=worlds.append)
                self.assertIs(caught.exception, refused)
                self.assertEqual(worlds, [])
                self.assertEqual(events, ["rebind", "release", "scope"])
                self.assertIs(policy._cached_retirement[1], frontiers[0])
                self.assertEqual(policy.status()["reason"], "cached-frontier-retirement-unknown-no-replay")
                self.assertTrue(policy._active)
                policy.stop(operation_id="exact-unified-main")
                with self.assertRaisesRegex(RuntimeError, "stopped serial boundary"):
                    policy.release_stopped(operation_id="exact-unified-main")
                self.assertEqual(events, ["rebind", "release", "scope"])


if __name__ == "__main__": unittest.main()
