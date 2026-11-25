"""Exact scheduler state over inert sessions; no Torch/model/checkpoint."""
from __future__ import annotations

import ast
import copy
import importlib.util
import sys
import unittest
from pathlib import Path


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
spec = importlib.util.spec_from_file_location("pure_best_work_scheduler_resume", CORE / "best_work.py")
best = importlib.util.module_from_spec(spec); sys.modules[spec.name] = best; spec.loader.exec_module(best)


class Cursor:
    def __init__(self, count): self.count, self.closed = count, False
    def close(self): self.closed = True


class Session:
    mean_log_probability = -.2
    def __init__(self, specification, events, restored=None):
        self.spec, self.events, self.closed = specification, events, False
        self.steps = 0 if restored is None else restored["cursor"].count
        self.done = False
    def advance(self):
        self.steps += 1
        self.events.append((self.spec.index, self.steps))
        self.done = self.steps >= 3
        return None if self.done else {"step": self.steps, "entropy": .3}
    def close(self): self.closed = True


class Fixture:
    def __init__(self):
        self.events, self.releases, self.sessions = [], [], []
        self.pause_round = None
        self.calls = 0
    def start(self, specification, row=None):
        session = Session(specification, self.events, None if row is None else row["session"])
        self.sessions.append(session)
        return session, {"index": specification.index}, lambda: self.releases.append(specification.index)
    def finish(self, specification, session, metadata): return {"text": "same inert result"}
    def freeze(self, specification, session, metadata):
        return {"session": {"cursor": Cursor(session.steps), "invocation": {}, "logProbabilities": [], "done": False, "result": None}, "metadata": dict(metadata)}
    def advance(self, active, pending):
        self.calls += 1
        events = dict(pending)
        for specification, session, _metadata in active:
            key = str(specification.index)
            if key in events: continue
            events[key] = session.advance()
            if self.pause_round == self.calls:
                self.pause_round = None
                return {"events": events, "suspended": True}
        return {"events": events, "execution": {"concurrency": "inert-joined-round"}}
    def run(self, **options):
        return best.run_best_work(seed=7, ordinary_temperature=.65, normalized_entropy=.5,
            exploration_budget=4, start=self.start, finish=self.finish, cancelled=lambda: False,
            steered=lambda: False, advance_round=self.advance, freeze=self.freeze, **options)


class BestWorkSchedulerResumeTests(unittest.TestCase):
    def test_resource_refused_reconsideration_saves_unapplied_direction_without_selecting_old_text(self):
        first = Fixture()
        start = first.start
        first.start = lambda spec, row=None, *, retry=None: start(spec, row) if retry is None else None
        def late(completed):
            ordinary = next(row for row in completed if row["ordinary"])
            return [ordinary] if "new direction" not in ordinary["text"] else []
        def checkpoint(completed):
            late(completed)[0]["pendingDirections"] = ["new direction"]
        with self.assertRaises(best.BestWorkSearchPaused) as captured:
            first.run(episode_id="episode", reconsider=late, prepare_suspend=checkpoint)
        paused = captured.exception
        self.assertEqual(paused.branches, [])
        self.assertEqual(paused.scheduler["completed"][0]["pendingDirections"], ["new direction"])
        self.assertEqual(first.releases, [0])  # Only the superseded owner's lease was retired.

        second = Fixture()
        restart = second.start
        def resume(spec, row=None, *, retry=None):
            self.assertEqual(retry["pendingDirections"], ["new direction"])
            session, _, release = restart(spec, row)
            return session, retry["pendingDirections"], release
        second.start = resume
        second.finish = lambda _spec, _session, directions: {"text": " ".join(directions)}
        result = second.run(episode_id="episode", reconsider=late,
            restored={"scheduler": paused.scheduler, "branches": paused.branches})
        self.assertEqual(result["candidates"][0]["text"], "new direction")
        self.assertEqual(result["admittedBranches"], 5)
        self.assertEqual(second.releases, [0])
        paused.close()
        self.assertEqual(sorted(first.releases), list(range(5)))

    def test_pause_resume_consumes_completed_round_events_without_advancing_again(self):
        baseline = Fixture(); expected = baseline.run()
        first = Fixture(); first.pause_round = 2
        with self.assertRaises(best.BestWorkSearchPaused) as captured: first.run()
        paused = captured.exception
        self.assertEqual(first.releases, [])
        self.assertEqual(paused.scheduler["rounds"], 2)
        self.assertTrue(paused.scheduler["roundStarted"])
        self.assertEqual(set(paused.scheduler["roundEvents"]), {"0"})
        second = Fixture()
        result = second.run(restored={"scheduler": paused.scheduler, "branches": paused.branches})
        self.assertEqual(first.events + second.events, baseline.events)
        self.assertEqual(result["selected"], expected["selected"])
        self.assertEqual(result["schedulerRounds"], expected["schedulerRounds"])
        paused.close()
        self.assertEqual(sorted(first.releases), list(range(5)))
        self.assertEqual(sorted(second.releases), list(range(5)))
    def test_terminal_progress_failure_preserves_the_paused_ownership_handle(self):
        fixture = Fixture(); fixture.pause_round = 1
        def progress(value):
            if value.get("stopReason") == "suspended": raise BrokenPipeError("inert disconnected progress")
        with self.assertRaises(best.BestWorkSearchPaused) as captured: fixture.run(progress=progress)
        paused = captured.exception
        self.assertEqual(paused.progress_failure, "BrokenPipeError")
        if callable(getattr(paused, "add_note", None)):
            self.assertTrue(any("BrokenPipeError" in note for note in paused.__notes__))
        self.assertEqual(fixture.releases, [])
        paused.close()
        self.assertEqual(sorted(fixture.releases), list(range(5)))
    def test_resumed_search_policy_cannot_be_replaced_by_new_defaults(self):
        first = Fixture(); first.pause_round = 1
        with self.assertRaises(best.BestWorkSearchPaused) as captured: first.run()
        paused = captured.exception
        changed = copy.copy(paused.scheduler); changed["ordinaryTemperature"] = .95
        with self.assertRaises(ValueError): Fixture().run(restored={"scheduler": changed, "branches": paused.branches})
        paused.close()
    def test_missing_restored_branch_is_not_silently_dropped_for_resource_refusal(self):
        first = Fixture(); first.pause_round = 1
        with self.assertRaises(best.BestWorkSearchPaused) as captured: first.run()
        paused = captured.exception; second = Fixture()
        ordinary_start = second.start
        second.start = lambda specification, row=None: None if specification.index == 1 else ordinary_start(specification, row)
        with self.assertRaisesRegex(RuntimeError, "required resources"):
            second.run(restored={"scheduler": paused.scheduler, "branches": paused.branches})
        self.assertEqual(second.releases, [0])
        paused.close()
    def test_pause_cleanup_remembers_only_unreleased_ownership_for_retry(self):
        first = Fixture(); first.pause_round = 1
        with self.assertRaises(best.BestWorkSearchPaused) as captured: first.run()
        paused = captured.exception; target = paused.branches[0]["session"]["cursor"]
        attempts = []
        def fail_once():
            attempts.append(1)
            if len(attempts) == 1: raise OSError("inert close refusal")
        target.close = fail_once
        with self.assertRaises(OSError): paused.close()
        self.assertEqual(first.releases, [])
        self.assertIsNotNone(paused.branches[0]["session"]["cursor"])
        self.assertTrue(all(row["session"]["cursor"] is None for row in paused.branches[1:]))
        paused.close(); paused.close()
        self.assertEqual(len(attempts), 2)
        self.assertEqual(sorted(first.releases), list(range(5)))

    def test_failure_and_suspend_in_same_partial_round_does_not_freeze_failed_generator(self):
        fixture = Fixture()
        ordinary_freeze = fixture.freeze
        def freeze(specification, session, metadata):
            self.assertNotEqual(specification.index, 0)
            return ordinary_freeze(specification, session, metadata)
        fixture.freeze = freeze
        def advance(active, _pending):
            failed = active[0][1]
            failed.close()
            event = active[1][1].advance()
            return {"events": {"0": {"error": "ValueError", "message": "inert failed candidate"}, "1": event}, "suspended": True}
        fixture.advance = advance
        with self.assertRaises(best.BestWorkSearchPaused) as captured: fixture.run()
        paused = captured.exception
        self.assertEqual([row["index"] for row in paused.scheduler["failures"]], [0])
        self.assertEqual([row["spec"]["index"] for row in paused.branches], [1, 2, 3, 4])
        self.assertEqual(set(paused.scheduler["roundEvents"]), {"1"})
        paused.close()
        self.assertEqual(sorted(fixture.releases), list(range(5)))

    def test_joined_control_interruption_is_not_a_failed_brain_or_suspension(self):
        for throws in (False, True):
            fixture = Fixture(); steering = [False]
            def advance(_active, _pending):
                steering[0] = True
                if throws: raise InterruptedError("inert joined forward stopped")
                return {"events": {}, "suspended": True}
            fixture.advance = advance
            result = best.run_best_work(seed=7, ordinary_temperature=.65, normalized_entropy=.5,
                exploration_budget=4, start=fixture.start, finish=fixture.finish, cancelled=lambda: False,
                steered=lambda: steering[0], advance_round=fixture.advance, freeze=fixture.freeze)
            self.assertEqual(result["interrupted"], "steered")
            self.assertEqual(sorted(fixture.releases), list(range(5)))
    def test_existing_pure_scheduler_contracts_remain_unchanged(self):
        path = Path(__file__).with_name("test_best_work.py")
        tree = ast.parse(path.read_text())
        # Run the original inert contracts against the standalone reader.
        # New native/SQLite tests run normally in test_best_work.py instead
        # of importing their dependencies into this isolated scope.
        contracts = {
            "test_ladder_limits_and_adaptive_budget_keep_normal_branch_separate",
            "test_search_interleaves_preserves_baseline_and_closes_all_admitted_state",
            "test_steer_aborts_every_candidate_without_selection_or_effect",
            "test_invalid_code_is_not_correctness_evidence_and_all_fail_falls_back",
            "test_additional_resource_refusal_keeps_the_ordinary_branch",
            "test_disagreement_expands_only_to_requested_budget",
            "test_strong_completed_baseline_agreement_can_stop_unfinished_exploration",
            "test_cleanup_failure_does_not_leave_other_branch_leases_held",
        }
        fixture = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BestWorkTests")
        fixture.body = [node for node in fixture.body if isinstance(node, ast.FunctionDef) and node.name in contracts]
        self.assertEqual({node.name for node in fixture.body}, contracts)
        tree.body = [fixture]
        scope = {"unittest": unittest, **{name: getattr(best, name) for name in
            ("exploration_target", "run_best_work", "select_candidate", "temperature_ladder")}}
        exec(compile(ast.fix_missing_locations(tree), "existing-inert-best-work-cases", "exec"), scope)
        result = unittest.TestResult()
        unittest.defaultTestLoader.loadTestsFromTestCase(scope["BestWorkTests"]).run(result)
        self.assertEqual(result.failures + result.errors, [])
        self.assertEqual(result.testsRun, len(contracts))


if __name__ == "__main__": unittest.main()
