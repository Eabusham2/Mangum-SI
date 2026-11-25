"""Pure clock/receipt tests with inert native journal doubles, never a brain."""
from contextlib import ExitStack
import hashlib
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


PACKAGE = "_omni_nap_clock_components"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
C = importlib.import_module(PACKAGE + ".nap_timescales")


def sha(value): return hashlib.sha256(repr(value).encode()).hexdigest()


class Record(types.SimpleNamespace):
    def __enter__(self): return self
    def __exit__(self, *_):
        self.closed = True
        if getattr(self, "fail_close", False): raise RuntimeError("injected receipt retirement failure")


class Lease:
    def __init__(self, held): self.held = held; held.append(self)
    def release(self): self.held.remove(self)


class NapTimescaleTests(unittest.TestCase):
    def fixture(self, *, role="candidate", period=4):
        held, calls, windows = [], [], []
        a, b = object(), object()
        targets = (("decoder.a", a), ("decoder.b", b))
        groups = ({"groupId": "fast", "period": 1, "targetIndices": [0]},
            {"groupId": "slow", "period": period, "targetIndices": [1]})
        brain = types.SimpleNamespace(counters={"training_steps": 0}, values={a: 0., b: 0.}, fail_add=None, fail_record_close=False,
            resource_policy=types.SimpleNamespace(reserve_ram=lambda *_args: Lease(held)))
        def capture(_brain, projections, loss_fn, **options):
            self.assertIs(_brain, brain); self.assertFalse(options["apply"])
            value = loss_fn(); identifier = "capture-" + str(len(calls) + 1)
            calls.append(identifier)
            return Record(source_sha256=sha(brain.values), loss=float(value), terms=1,
                capture_id=identifier, digest=sha((identifier, value)), gradient=float(value), closed=False)
        class Window:
            def __init__(self, projections):
                self.projections, self.rows = projections, []
                self.before = sha([brain.values[owner] for owner in projections]); self.closed = False
                windows.append(self)
            def add(self, record):
                if brain.fail_add in self.projections: raise RuntimeError("admission refused before observation")
                self_outer.assertEqual(sha([brain.values[owner] for owner in self.projections]), self.before)
                self.rows.append((record.capture_id, record.gradient))
                return {"captureId": record.capture_id, "captureDigestSha256": record.digest,
                    "captureSourceSha256": record.source_sha256, "selectedSourceSha256": self.before,
                    "observationCount": len(self.rows), "accumulatedSourcesSha256": sha(self.rows)}
            def apply(self):
                self_outer.assertFalse(self.closed)
                source = sha(brain.values)
                for owner in self.projections: brain.values[owner] -= sum(value for _identifier, value in self.rows)
                return Record(loss=sum(value for _identifier, value in self.rows), terms=len(self.rows), applied=True,
                    source_sha256=source, before_selected_sha256=self.before,
                    after_selected_sha256=sha([brain.values[owner] for owner in self.projections]), changed=True,
                    selected_owners=tuple({"name": "a" if owner is a else "b", "shape": [1, 1], "bias": False,
                        "family": "standard"} for owner in self.projections), observations=len(self.rows),
                    accumulated_sources_sha256=sha(self.rows), accumulated_gradient_sha256=sha(sum(value for _, value in self.rows)),
                    fail_close=brain.fail_record_close)
            def close(self): self.closed = True
        self_outer = self
        owned = ExitStack()
        owned.enter_context(patch.object(C, "require_nap_core_targets", lambda actual, chosen: self.assertEqual(chosen, targets)))
        owned.enter_context(patch.object(C, "require_brain_source_fence", lambda _brain: None))
        owned.enter_context(patch.object(C, "nap_gradient_step", capture))
        owned.enter_context(patch.object(C, "_make_window", lambda _brain, projections, *_args: Window(projections)))
        self.addCleanup(owned.close)
        clock = C.NapObservationClock(brain, targets, groups, clock_id="teacher" if role == "teacher" else "candidate",
            role=role, learning_rate=1.)
        self.addCleanup(clock.close)
        return clock, brain, a, b, held, calls, windows

    def observe(self, clock, value=1., phase="integration"):
        return clock.observe(lambda: value, phase=phase, source_sha256="a" * 64,
            teacher_source_sha256="b" * 64 if phase == "integration" else None,
            expected_policy_source_sha256=sha(clock.brain.values) if phase == "integration" else None)

    def test_fast_publishes_every_capture_slow_only_on_real_due_boundary_with_full_sum(self):
        clock, brain, fast, slow, held, calls, _windows = self.fixture()
        for index in range(1, 4):
            self.observe(clock, float(index))
            self.assertEqual(brain.values[slow], 0.)
        self.assertEqual(brain.values[fast], -6.)
        self.observe(clock, 4.)
        self.assertEqual(brain.values[fast], -10.); self.assertEqual(brain.values[slow], -10.)
        report = clock.finish()
        self.assertEqual(len(calls), 4); self.assertEqual(brain.counters["training_steps"], 5)
        slow_commit = [row for row in report["commits"] if row["groupId"] == "slow"][0]
        self.assertEqual((slow_commit["firstObservation"], slow_commit["lastObservation"], slow_commit["observationCount"]), (1, 4, 4))
        self.assertFalse(slow_commit["partialFlush"]); self.assertEqual(slow_commit["captureIds"], calls)
        self.assertEqual(slow_commit["teacherSources"], ["b" * 64])
        clock.close(); self.assertEqual(held, [])

    def test_final_partial_window_is_explicit_and_never_drops_pending_gradients(self):
        clock, brain, _fast, slow, _held, _calls, _windows = self.fixture()
        for _ in range(5): self.observe(clock)
        self.assertEqual(brain.values[slow], -4.)
        report = clock.finish(); self.assertEqual(brain.values[slow], -5.)
        partial = [row for row in report["commits"] if row["partialFlush"]]
        self.assertEqual(len(partial), 1)
        self.assertEqual((partial[0]["groupId"], partial[0]["firstObservation"], partial[0]["observationCount"]), ("slow", 5, 1))
        self.assertEqual(report["pendingObservations"], 0)
        with self.assertRaisesRegex(RuntimeError, "no longer writable"): self.observe(clock)

    def test_candidate_outer_sft_shares_clock_and_mixed_window_keeps_teacher_transfer_sources(self):
        clock, brain, _fast, slow, _held, calls, _windows = self.fixture()
        for _ in range(3): self.observe(clock)
        self.observe(clock, phase="dream-sft")
        report = clock.finish()
        self.assertEqual(report["observations"], 4); self.assertEqual(brain.values[slow], -4.)
        last = report["commits"][-1]
        self.assertEqual(last["captureIds"], calls); self.assertEqual(last["teacherSources"], ["b" * 64])
        self.assertEqual(report["captures"][-1]["phase"], "dream-sft")
        self.assertIsNone(report["captures"][-1]["teacherSourceSha256"])

    def test_teacher_has_independent_fast_only_clock_and_does_not_write_slow_group(self):
        clock, brain, _fast, slow, _held, _calls, _windows = self.fixture(role="teacher")
        self.observe(clock, phase="teacher-source"); report = clock.finish()
        self.assertEqual(brain.values[slow], 0.); self.assertEqual(report["observations"], 1)
        self.assertEqual([row["groupId"] for row in report["commits"]], ["fast"])

    def test_failed_group_admission_cannot_commit_or_claim_a_consumed_observation(self):
        clock, brain, fast, slow, held, _calls, windows = self.fixture()
        brain.fail_add = slow
        with self.assertRaisesRegex(RuntimeError, "admission refused"): self.observe(clock)
        self.assertEqual(clock.observations, 0); self.assertEqual(brain.values, {fast: 0., slow: 0.})
        self.assertEqual(brain.counters["training_steps"], 0)
        with self.assertRaises(RuntimeError): clock.finish()
        clock.close(); self.assertEqual(held, []); self.assertTrue(all(window.closed for window in windows))

    def test_cancellation_before_next_capture_leaves_input_unconsumed_and_closes_journals(self):
        clock, brain, _fast, slow, held, calls, windows = self.fixture()
        self.observe(clock); clock.cancelled = lambda: True
        with self.assertRaises(InterruptedError): self.observe(clock)
        self.assertEqual(len(calls), 1); self.assertEqual(clock.observations, 1); self.assertEqual(brain.values[slow], 0.)
        clock.close(); self.assertEqual(held, []); self.assertTrue(all(window.closed for window in windows))

    def test_unfinished_pending_windows_cannot_be_reported_as_completed(self):
        clock, _brain, _fast, _slow, _held, _calls, _windows = self.fixture()
        self.observe(clock)
        with self.assertRaisesRegex(RuntimeError, "unfinished gradient window"): clock.report()

    def test_failed_lease_release_retains_exact_retry_owner_until_cleanup_succeeds(self):
        clock, _brain, _fast, _slow, held, _calls, _windows = self.fixture()
        lease = clock._leases[-1]; release = lease.release
        def fail(): raise RuntimeError("injected lease release failure")
        lease.release = fail
        with self.assertRaisesRegex(RuntimeError, "lease release") as caught: clock.close()
        self.assertIs(caught.exception.retirement_owner, clock)
        self.assertIs(clock._leases[-1], lease); self.assertIn(lease, held)
        lease.release = release; clock.close(); self.assertEqual(held, [])

    def test_receipt_cleanup_failure_after_commit_preserves_fate_and_cannot_reapply(self):
        clock, brain, fast, slow, _held, calls, _windows = self.fixture()
        brain.fail_record_close = True
        with self.assertRaisesRegex(RuntimeError, "receipt retirement") as caught: self.observe(clock)
        self.assertTrue(caught.exception.nap_native_update_committed)
        self.assertEqual(caught.exception.nap_committed_group_receipt["groupId"], "fast")
        self.assertEqual(brain.values, {fast: -1., slow: 0.})
        self.assertEqual(brain.counters["training_steps"], 1)
        with self.assertRaises(RuntimeError): self.observe(clock)
        self.assertEqual(len(calls), 1)

    def test_changed_policy_before_capture_cannot_publish_off_policy_gradients(self):
        clock, brain, fast, slow, _held, _calls, _windows = self.fixture()
        with self.assertRaisesRegex(RuntimeError, "sampled policy changed"):
            clock.observe(lambda: 1., phase="integration", source_sha256="a" * 64,
                teacher_source_sha256="b" * 64, expected_policy_source_sha256="c" * 64)
        self.assertEqual(clock.observations, 0); self.assertEqual(brain.values, {fast: 0., slow: 0.})


if __name__ == "__main__": unittest.main()
