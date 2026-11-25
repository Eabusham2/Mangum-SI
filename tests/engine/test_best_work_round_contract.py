"""Actual staged-round ownership control over inert requests, not a model.

The extracted production function performs no network, neural, checkpoint,
thread, Torch, or UI work. Fake dispatch marks lifecycle state only.
"""
from __future__ import annotations

import ast
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace


SOURCE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core/best_work_round.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
FUNCTION = next(node for node in TREE.body if isinstance(node, ast.FunctionDef)
    and node.name == "advance_staged_round")
SCOPE = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[FUNCTION], type_ignores=[])),
    str(SOURCE), "exec"), SCOPE)
advance_round = SCOPE["advance_staged_round"]


class Paused(Exception):
    pass


class Request:
    def __init__(self):
        self.running = self.done = False
        self.error = None
        self.executions = 0


class Session:
    def __init__(self, steps, *, before=None):
        self.steps = iter(steps)
        self.calls = 0
        self.before = before

    def advance(self):
        self.calls += 1
        if self.before is not None: self.before(self.calls)
        step = next(self.steps)
        if isinstance(step, BaseException): raise step
        return step


def branch(index, steps, *, before=None):
    session = Session(steps, before=before)
    return (SimpleNamespace(index=index), session, {"private": index})


class StagedRoundContracts(unittest.TestCase):
    def execute(self, active, *, completed=None, dispatch=None, suspended=None, interrupted=None):
        def forbidden(_requests):
            raise AssertionError("dispatch must not execute")
        return advance_round(active, {} if completed is None else completed,
            dispatch=dispatch or forbidden, suspended=suspended or (lambda: False),
            interrupted=interrupted or (lambda: False), suspension_type=Paused)

    def test_saved_events_including_none_are_not_repeated_or_mutated(self):
        active = [branch(0, []), branch(1, []), branch(2, [{"step": 2}])]
        original = {"0": {"step": 0}, "1": None}
        result = self.execute(active, completed=original)
        self.assertEqual([row[1].calls for row in active], [0, 0, 1])
        self.assertEqual(result["events"], {**original, "2": {"step": 2}})
        self.assertEqual(original, {"0": {"step": 0}, "1": None})

    def test_stop_and_steer_before_dispatch_do_not_enter_any_owner(self):
        for reason in ("stop", "steer"):
            with self.subTest(reason=reason):
                active = [branch(0, []), branch(1, [])]
                result = self.execute(active, interrupted=lambda: True)
                self.assertEqual(result["events"], {})
                self.assertFalse(result.get("suspended", False))
                self.assertEqual([row[1].calls for row in active], [0, 0])

    def test_stop_after_a_ready_request_never_dispatches_it(self):
        request, stopped = Request(), {"value": False}
        active = [branch(0, [{"forwardRequest": request}],
            before=lambda _call: stopped.update(value=True)), branch(1, [])]
        result = self.execute(active, interrupted=lambda: stopped["value"])
        self.assertEqual([row[1].calls for row in active], [1, 0])
        self.assertFalse(result.get("suspended", False))
        self.assertFalse(request.running or request.done)

    def test_native_stop_is_not_serialized_as_an_ordinary_branch_failure(self):
        for joined in (False, True):
            with self.subTest(joined=joined):
                stop = InterruptedError("exact native Stop before its usual flag observation")
                request = Request()
                steps = [{"forwardRequest": request}, stop] if joined else [stop]
                rows = [branch(0, steps), branch(1, [None])]
                def dispatch(requests):
                    self.assertEqual(requests, (request,))
                    request.done = True
                    return {}
                with self.assertRaises(InterruptedError) as raised:
                    self.execute(rows, dispatch=dispatch if joined else None)
                self.assertIs(raised.exception, stop)
                self.assertEqual(rows[0][1].calls, 2 if joined else 1)
                self.assertEqual(rows[1][1].calls, 1 if joined else 0)

    def test_actual_session_advance_does_not_replace_stop_with_its_close_failure(self):
        source = SOURCE.with_name("cooperative_generation.py")
        tree = ast.parse(source.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "CooperativeNativeGeneration")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "advance")
        method.decorator_list = []
        scope = {"nullcontext": nullcontext, "NativeGenerationSuspended": Paused}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), "exec"), scope)
        stop, failure = InterruptedError("native session stopped"), OSError("original session close did not acknowledge")
        calls = []
        class FailingIterator:
            def __next__(self): raise stop
        def close():
            calls.append("close")
            raise failure
        decoder, metadata = SimpleNamespace(_working_pager=lambda: None), {}
        session = SimpleNamespace(done=False, closed=False, pending_forward=None, decoder=decoder,
            legacy_metadata_owners=[], invocation=SimpleNamespace(activate=nullcontext), admitted=False,
            iterator=FailingIterator(), regional_metadata={id(decoder): metadata}, close=close)
        with self.assertRaises(InterruptedError) as raised:
            scope["advance"](session)
        self.assertIs(raised.exception, stop)
        self.assertIs(stop.cleanup_error, failure)
        self.assertEqual(calls, ["close"])
        self.assertFalse(session.closed)

    def test_suspend_before_or_while_preparing_wave_keeps_requests_unexecuted(self):
        for before_start in (False, True):
            with self.subTest(before_start=before_start):
                request, pause = Request(), {"value": before_start}
                active = [branch(0, [{"forwardRequest": request}],
                    before=lambda _call: pause.update(value=True)), branch(1, [])]
                result = self.execute(active, suspended=lambda: pause["value"])
                self.assertTrue(result["suspended"])
                self.assertEqual([row[1].calls for row in active], [0 if before_start else 1, 0])
                self.assertFalse(request.running or request.done)

    def test_joined_results_all_drain_even_when_first_owner_suspends_in_ponder(self):
        requests = [Request(), Request()]
        pause, order = {"value": False}, []
        def note(index):
            def record(call):
                order.append((index, call))
                if call == 2:
                    self.assertTrue(all(request.done and not request.running for request in requests))
                    if index == 0: pause["value"] = True
            return record
        active = [branch(0, [{"forwardRequest": requests[0]}, Paused("exact private Ponder")], before=note(0)),
            branch(1, [{"forwardRequest": requests[1]}, {"step": 1, "logProbability": -.3}], before=note(1))]
        def dispatch(values):
            self.assertEqual(tuple(requests), values)
            for request in values: request.done = True; request.executions += 1
            return {"joined": True}
        result = self.execute(active, dispatch=dispatch, suspended=lambda: pause["value"])
        self.assertTrue(result["suspended"])
        self.assertEqual(result["events"], {"1": {"step": 1, "logProbability": -.3}})
        self.assertEqual(order, [(0, 1), (1, 1), (0, 2), (1, 2)])
        self.assertEqual([request.executions for request in requests], [1, 1])

    def test_candidate_activity_failure_is_an_owned_event_and_other_joined_owner_drains(self):
        requests = [Request(), Request()]
        failure = ValueError("private candidate failed")
        active = [branch(0, [{"forwardRequest": requests[0]}, failure]),
            branch(1, [{"forwardRequest": requests[1]}, {"step": 1}])]
        def dispatch(values):
            for request in values: request.done = True
            return {}
        result = self.execute(active, dispatch=dispatch)
        self.assertEqual(result["events"]["0"], {"error": "ValueError", "message": "private candidate failed"})
        self.assertEqual(result["events"]["1"], {"step": 1})
        self.assertEqual([row[1].calls for row in active], [2, 2])

    def test_initial_owner_error_is_saved_without_repeating_other_completed_events(self):
        active = [branch(0, [KeyError("missing owned activity")]), branch(1, [])]
        result = self.execute(active, completed={"1": None})
        self.assertEqual(result["events"]["0"]["error"], "KeyError")
        self.assertIsNone(result["events"]["1"])
        self.assertEqual([row[1].calls for row in active], [1, 0])

    def test_unjoined_or_omitted_later_result_is_rejected_before_any_owner_drain(self):
        for invalid in ("running", "omitted"):
            with self.subTest(invalid=invalid):
                requests = [Request(), Request()]
                active = [branch(index, [{"forwardRequest": request}, {"step": index}])
                    for index, request in enumerate(requests)]
                def dispatch(_values):
                    requests[0].done = True
                    requests[1].running = invalid == "running"
                    return {}
                with self.assertRaisesRegex(RuntimeError, "unjoined|omitted"):
                    self.execute(active, dispatch=dispatch)
                self.assertEqual([row[1].calls for row in active], [1, 1],
                    "no Ponder/sample owner can advance until the entire wave is joined and complete")

    def test_qualification_suspend_retains_all_actual_ready_requests_untouched(self):
        requests = [Request(), Request()]
        active = [branch(index, [{"forwardRequest": request}]) for index, request in enumerate(requests)]
        def deferred(values):
            self.assertEqual(tuple(requests), values)
            return {"suspended": True, "peakConcurrentTasks": 0}
        result = self.execute(active, dispatch=deferred)
        self.assertTrue(result["suspended"])
        self.assertEqual(result["events"], {})
        self.assertEqual([row[1].calls for row in active], [1, 1])
        self.assertTrue(all(not request.running and not request.done and request.executions == 0 for request in requests))

    def test_falsely_deferred_dispatch_is_rejected_without_draining_owners(self):
        for state in ("running", "done"):
            with self.subTest(state=state):
                request = Request(); active = [branch(0, [{"forwardRequest": request}])]
                def dispatch(_values):
                    setattr(request, state, True)
                    return {"suspended": True}
                with self.assertRaisesRegex(RuntimeError, "already executed"):
                    self.execute(active, dispatch=dispatch)
                self.assertEqual(active[0][1].calls, 1)

    def test_post_join_operation_failure_is_not_treated_as_a_candidate_error(self):
        request = Request(); active = [branch(0, [{"forwardRequest": request}, {"step": 1}])]
        def dispatch(_values):
            request.done = True
            raise RuntimeError("whole operation identity changed")
        with self.assertRaisesRegex(RuntimeError, "identity changed"):
            self.execute(active, dispatch=dispatch)
        self.assertEqual(active[0][1].calls, 1)

    def test_submitted_forward_failure_prevents_all_owner_action_sampling(self):
        requests = [Request(), Request()]
        active = [branch(index, [{"forwardRequest": request}, {"step": index}])
            for index, request in enumerate(requests)]
        failure = ValueError("submitted native forward failed")
        def dispatch(values):
            for request in values: request.done = True
            requests[0].error = failure
            raise failure
        with self.assertRaisesRegex(ValueError, "submitted native"):
            self.execute(active, dispatch=dispatch)
        self.assertEqual([row[1].calls for row in active], [1, 1])


if __name__ == "__main__": unittest.main()
