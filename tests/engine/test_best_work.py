from pathlib import Path
from itertools import count
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from omni_core.best_work import (BestWorkRetirement, BestWorkSearchPaused, exploration_target,
    run_best_work, select_candidate, temperature_ladder)
from omni_core.shared_resource_ledger import SharedResourceLedger


class BestWorkTests(unittest.TestCase):
    def test_episode_reports_real_sampled_work_and_settles_pruned_branches(self):
        from omni_core import best_work

        timeline, frames, closed = [], [], []

        class PrivateDraft:
            mean_log_probability = 0.

            def __init__(self, index):
                self.index, self.done, self.log_probabilities = index, False, []

            def advance(self):
                if self.index < 2 and len(self.log_probabilities) == 2:
                    self.done = True
                    return None
                self.log_probabilities.append(0.)
                return {"step": len(self.log_probabilities) - 1, "logProbability": 0.}

            def close(self):
                closed.append(self.index)

        def publish(frame):
            timeline.append(("progress", frame["active"]))
            frames.append(frame)

        clock = count()
        with patch.object(best_work.time, "perf_counter", side_effect=lambda: next(clock) * .25):
            result = run_best_work(seed=1, ordinary_temperature=.65, normalized_entropy=.9, exploration_budget=2,
                start=lambda spec: (PrivateDraft(spec.index), {}, lambda: None), finish=lambda *_: {"text": "same answer"},
                cancelled=lambda: False, steered=lambda: False, episode_id="turn:1", progress=publish,
                snapshot_candidate=lambda spec, session, _: {"text": f"draft {spec.index}/{len(session.log_probabilities)}"},
                before_selection=lambda: timeline.append(("steering sealed", True)))

        self.assertEqual(result["totalCandidateTokens"], 7)
        self.assertEqual(result["earlyStoppedBranches"], [2])
        self.assertEqual(sorted(closed), [0, 1, 2])
        self.assertEqual(frames[0]["episodeId"], "turn:1")
        self.assertEqual([row["state"] for row in frames[0]["branches"]], ["queued"] * 3)
        self.assertEqual(frames[0]["completedBranches"], 0)
        self.assertTrue(any(row.get("text") == "draft 2/1" for frame in frames for row in frame["branches"]))
        final = frames[-1]
        self.assertEqual((final["completedBranches"], final["admittedBranches"]), (3, 3))
        self.assertEqual([row["tokens"] for row in final["branches"]], [2, 2, 3])
        self.assertEqual([row["state"] for row in final["branches"]], ["selected", "discarded", "discarded"])
        self.assertEqual(final["selectedBranch"], 0)
        self.assertGreater(final["tokensPerSecond"], 0.)
        self.assertEqual(timeline[-2:], [("steering sealed", True), ("progress", False)])

    def test_episode_counts_joined_draws_even_when_steer_interrupts_the_round(self):
        frames, closed = [], []
        steer = False

        class JoinedDraft:
            done = False
            def __init__(self): self.log_probabilities = []
            def close(self): closed.append(1)

        def advance_round(active, _completed):
            nonlocal steer
            for _spec, session, _metadata in active:
                session.log_probabilities.append(-.5)
            steer = True
            return {"events": {str(spec.index): {"step": 0} for spec, _, _ in active}}

        result = run_best_work(seed=1, ordinary_temperature=.65, normalized_entropy=.9, exploration_budget=2,
            start=lambda spec: (JoinedDraft(), {}, lambda: None), finish=lambda *_: self.fail("must not finalize a steered draft"),
            cancelled=lambda: False, steered=lambda: steer, episode_id="turn:2", progress=frames.append,
            advance_round=advance_round)

        self.assertEqual(result["interrupted"], "steered")
        self.assertEqual(len(closed), 3)
        self.assertEqual(frames[-1]["totalCandidateTokens"], 3)
        self.assertEqual(frames[-1]["completedBranches"], 0)
        self.assertNotIn("selectedBranch", frames[-1])

    def test_completed_answer_fingerprints_preserve_selection_and_keep_short_path_literal(self):
        from omni_core import best_work

        best_work._agreement_runtime.initialize_at_worker_startup()

        class Session:
            mean_log_probability = -.5

            def __init__(self, index):
                self.done = False
                self.steps = 0
                self.limit = (1, 2, 3, 12, 17)[index]

            def advance(self):
                self.steps += 1
                self.done = self.steps >= self.limit
                return None if self.done else {"step": self.steps, "entropy": .5}

            def close(self):
                pass

        def run(text):
            return run_best_work(seed=82, ordinary_temperature=.65, normalized_entropy=.5,
                exploration_budget=4, start=lambda spec: (Session(spec.index), {}, lambda: None),
                finish=lambda spec, *_: {"text": text + str(spec.index % 3)},
                cancelled=lambda: False, steered=lambda: False)

        long_text = "exact  answer β with spaces " * 512
        with patch.object(best_work, "_AGREEMENT_RUNTIME", False):
            expected = run(long_text)
            short_expected = run("short ")
        self.assertEqual(run(long_text), expected)
        with patch.object(best_work, "_may_share_agreement", side_effect=AssertionError("unneeded witness")):
            self.assertEqual(run("short "), short_expected)

    def test_ladder_limits_and_adaptive_budget_keep_normal_branch_separate(self):
        self.assertEqual(exploration_target(.1, 16), 0)
        self.assertEqual(exploration_target(.4, 16), 4)
        self.assertEqual(exploration_target(.6, 16), 8)
        self.assertEqual(exploration_target(.9, 16), 16)
        self.assertEqual(exploration_target(.9, 3), 3)
        ladder = temperature_ladder(16)
        self.assertEqual(ladder[0], .2)
        self.assertEqual(ladder[-1], .95)
        self.assertEqual(ladder, sorted(ladder))
        self.assertGreater(sum(.25 <= value <= .55 for value in ladder), 5)

    def test_search_interleaves_preserves_baseline_and_closes_all_admitted_state(self):
        advances, closed, released, specs = [], [], [], []
        class Session:
            def __init__(self, spec):
                self.spec, self.done, self.steps = spec, False, 0
                self.mean_log_probability = -.1
            def advance(self):
                advances.append(self.spec.index)
                if self.steps == 2:
                    self.done = True
                    return None
                self.steps += 1
                return {'step': self.steps, 'entropy': .4}
            def close(self):
                closed.append(self.spec.index)
        def start(spec):
            specs.append(spec)
            return Session(spec), {}, lambda: released.append(spec.index)
        result = run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.5,
            exploration_budget=4, start=start, finish=lambda *_: {'text': 'same answer'},
            cancelled=lambda: False, steered=lambda: False)
        self.assertEqual(advances[:5], [0, 1, 2, 3, 4])
        self.assertEqual(specs[0].temperature, .65)
        self.assertTrue(specs[0].ordinary)
        self.assertEqual(result['admittedBranches'], 5)
        self.assertEqual(result['selected'], 0)
        self.assertEqual(result['candidateHostEffects'], 0)
        self.assertEqual(set(closed), set(range(5)))
        self.assertEqual(set(released), set(range(5)))
        self.assertFalse(result['selection']['correctnessProven'])

    def test_steer_aborts_every_candidate_without_selection_or_effect(self):
        flag = {'steer': False}; closed=[]
        class Session:
            done = False
            def advance(self):
                flag['steer'] = True
                return {'step': 0, 'entropy': 1.}
            def close(self):
                closed.append(1)
        result = run_best_work(seed=0, ordinary_temperature=.65, normalized_entropy=.8,
            exploration_budget=2, start=lambda _: (Session(), {}, lambda: None),
            finish=lambda *_: self.fail('interrupted candidates must not finalize'), cancelled=lambda: False,
            steered=lambda: flag['steer'])
        self.assertEqual(result['interrupted'], 'steered')
        self.assertIsNone(result['selection'])
        self.assertEqual(len(closed), 3)

    def test_invalid_code_is_not_correctness_evidence_and_all_fail_falls_back(self):
        candidates = [{'index': index, 'ordinary': index == 0, 'text': 'bad code',
            'meanLogProbability': -.01, 'verification': {'status': 'failed'}} for index in range(3)]
        index, evidence = select_candidate(candidates)
        self.assertEqual(index, 0)
        self.assertEqual(evidence['reason'], 'ordinary-fallback-all-static-checks-failed')
        self.assertFalse(evidence['calibratedConfidence'])

    def test_additional_resource_refusal_keeps_the_ordinary_branch(self):
        class Session:
            done = False
            mean_log_probability = -.2
            def advance(self): self.done = True
            def close(self): pass
        calls = []
        def start(spec):
            calls.append(spec.index)
            return (Session(), {}, lambda: None) if spec.ordinary else None
        result = run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.9,
            exploration_budget=16, start=start, finish=lambda *_: {'text': 'ordinary answer'},
            cancelled=lambda: False, steered=lambda: False)
        self.assertEqual(calls, [0, 1])
        self.assertEqual(result['admittedBranches'], 1)
        self.assertTrue(result['admissionPaused'])
        self.assertTrue(result['candidates'][result['selected']]['ordinary'])

    def test_accelerated_search_refills_released_slots_without_waiting_for_all_branches(self):
        for limit, context_slots, expected in (
            (4, 1, [(0,), (1,), (2,), (3,)]),
            (2, 4, [(0, 1), (1, 2), (1, 3)]),
            (4, 4, [(0, 1, 2, 3)]),
        ):
            with self.subTest(rcc_slots=limit, context_slots=context_slots):
                live, rounds, closed = set(), [], set()
                class Draft:
                    done = False
                    mean_log_probability = -.2
                    def __init__(self, index): self.index, self.steps = index, 0
                    def close(self): closed.add(self.index)

                def start(spec):
                    if len(live) >= limit:
                        return None
                    live.add(spec.index)
                    def release():
                        self.assertIn(spec.index, closed)
                        live.remove(spec.index)
                    return Draft(spec.index), None, release

                def advance(active, _previous):
                    rounds.append(tuple(spec.index for spec, *_ in active))
                    for spec, draft, _ in active:
                        draft.steps += 1
                        draft.done = draft.steps >= (5 if spec.index == 1 else 1)
                    return {"events": {str(spec.index): {"step": draft.steps} for spec, draft, _ in active}}

                result = run_best_work(seed=11, ordinary_temperature=.65, normalized_entropy=.9,
                    exploration_budget=3, start=start, finish=lambda spec, *_: {"text": f"draft {spec.index}"},
                    cancelled=lambda: False, steered=lambda: False, advance_round=advance,
                    context_slots=context_slots)
                self.assertEqual(list(dict.fromkeys(rounds))[:len(expected)], expected)
                self.assertEqual([candidate["index"] for candidate in result["candidates"]], [0, 1, 2, 3])
                self.assertFalse(result["admissionPaused"])
                self.assertFalse(live)

    def test_context_slots_count_the_selected_kv_tiers_and_reserved_context(self):
        from omni_core.best_work import best_work_context_slots
        for status, expected in (
            ({"residentBudgetBytes": 8192, "retainedContextCapacityBytes": 8192}, 1),
            ({"residentBudgetBytes": 16384, "retainedContextCapacityBytes": 16384}, 2),
            ({"residentBudgetBytes": 16384, "retainedContextCapacityBytes": 32768}, 4),
            ({"residentBudgetBytes": 16384, "retainedContextCapacityBytes": 32768, "retainedDeviceBytes": 8192}, 3),
            ({"residentBudgetBytes": 16384, "retainedContextCapacityBytes": 32768, "retainedDeviceBytes": 12288}, 2),
            ({"residentBudgetBytes": 16384, "retainedContextCapacityBytes": 16384, "scratchBudgetBytes": 16384}, 3),
            ({"residentBudgetBytes": 16384, "retainedContextCapacityBytes": 16384, "scratchBudgetBytes": 32768}, 4),
        ):
            with self.subTest(status=status):
                self.assertEqual(best_work_context_slots(status, maximum=4, tokens=64, widths=(8,), page_tokens=64), expected)

    def test_pause_after_a_slot_retires_preserves_the_waiting_draft_for_resume(self):
        pause_now = False
        opened = []
        class Draft:
            done = False
            mean_log_probability = -.2
            def advance(self): self.done = True
            def close(self): pass

        def start(spec):
            opened.append(spec.index)
            return Draft(), None, lambda: None

        def finish(spec, *_):
            nonlocal pause_now
            pause_now = spec.index == 0
            return {"text": f"draft {spec.index}"}

        options = dict(seed=11, ordinary_temperature=.65, normalized_entropy=.9, exploration_budget=1,
            start=start, finish=finish, cancelled=lambda: False, steered=lambda: False, context_slots=1,
            suspended=lambda: pause_now, freeze=lambda *_: self.fail("finished lane was not retired"))
        with self.assertRaises(BestWorkSearchPaused) as raised:
            run_best_work(**options)
        self.assertEqual(opened, [0])
        self.assertEqual(raised.exception.branches, [])
        pause_now = False
        result = run_best_work(**options, restored={"scheduler": raised.exception.scheduler, "branches": []})
        self.assertEqual(opened, [0, 1])
        self.assertEqual([candidate["index"] for candidate in result["candidates"]], [0, 1])

    def test_disagreement_expands_only_to_requested_budget(self):
        class Session:
            done = False
            mean_log_probability = -.2
            def advance(self): self.done = True
            def close(self): pass
        result = run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.3,
            exploration_budget=8, start=lambda _: (Session(), {}, lambda: None),
            finish=lambda spec, *_: {'text': 'different answer ' + str(spec.index)},
            cancelled=lambda: False, steered=lambda: False)
        self.assertEqual(result['admittedBranches'], 9)
        self.assertLessEqual(max(candidate['temperature'] for candidate in result['candidates']), .95)
        self.assertTrue(result['candidates'][0]['ordinary'])

    def test_strong_completed_baseline_agreement_can_stop_unfinished_exploration(self):
        class Session:
            mean_log_probability = 0.
            def __init__(self, spec): self.done, self.spec, self.steps = False, spec, 0
            def advance(self):
                self.steps += 1
                self.done = self.spec.index < 2 or self.steps > 10
                return None if self.done else {'step': self.steps, 'entropy': .1}
            def close(self): pass
        progress = []
        result = run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.9,
            exploration_budget=8, start=lambda spec: (Session(spec), {}, lambda: None),
            finish=lambda *_: {'text': 'same answer'}, cancelled=lambda: False,
            steered=lambda: False, progress=progress.append)
        self.assertEqual(result['earlyStoppedBranches'], list(range(2, 9)))
        self.assertEqual(result['selected'], 0)
        self.assertFalse(result['selection']['correctnessProven'])
        self.assertFalse(progress[-1]['active'])
        self.assertEqual(progress[-1]['stopReason'], 'agreement-convergence')

    def test_cleanup_failure_does_not_leave_other_branch_leases_held(self):
        releases = []
        class Session:
            done = False
            mean_log_probability = -.2
            def advance(self): self.done = True
            def close(self): pass
        def start(spec):
            def release():
                releases.append(spec.index)
                if spec.index == 1:
                    raise RuntimeError('fixture release failed')
            return Session(), {}, release
        with self.assertRaisesRegex(RuntimeError, 'release failed'):
            run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.9,
                exploration_budget=3, start=start, finish=lambda *_: {'text': 'same'},
                cancelled=lambda: False, steered=lambda: False)
        self.assertEqual(set(releases), {0, 1, 2, 3})


class BestWorkRetirementTests(unittest.TestCase):
    def branch_ledger(self):
        directory = tempfile.TemporaryDirectory(prefix="omni-best-work-retirement-")
        self.addCleanup(directory.cleanup)
        ledger = SharedResourceLedger(Path(directory.name) / "quota.sqlite3")
        ledger.register_owner("best-work-component", 0)
        return ledger

    def test_branch_retirement_keeps_failed_close_and_release_at_their_exact_sqlite_boundary(self):
        ledger = self.branch_ledger()
        closes, releases, grants = [], [], {}
        close_error = OSError("fixture branch close refused")
        release_error = OSError("fixture lost release acknowledgement")

        class Session:
            done = False
            mean_log_probability = -.2

            def __init__(self, index):
                self.index = index

            def advance(self):
                self.done = True

            def close(self):
                closes.append(self.index)
                if self.index == 2 and closes.count(2) == 1:
                    raise close_error

        def start(spec):
            index = spec.index
            lease = ledger.reserve("best-work-component", "ram", 64 + index,
                observed_ram_bytes=0, ram_budget_bytes=4096, verified=True)
            grants[index] = lease

            def release():
                releases.append(index)
                lease.release()
                if index == 1 and releases.count(1) == 1:
                    raise release_error

            return Session(index), {}, release

        with self.assertRaises(OSError) as failed:
            run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.9,
                exploration_budget=3, start=start, finish=lambda *_: {'text': 'same'},
                cancelled=lambda: False, steered=lambda: False)
        self.assertIs(failed.exception, close_error)
        self.assertEqual(closes, [3, 2, 1, 0])
        self.assertEqual(releases, [3, 1, 0])
        with ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT token,bytes,state FROM leases WHERE kind='ram'").fetchall(),
                [(grants[2].token, 66, "pending")])
        retirement = failed.exception.best_work_retirement_owner
        self.assertTrue(retirement.pending)
        retirement.retry_cleanup()
        retirement.retry_cleanup()
        self.assertFalse(retirement.pending)
        self.assertEqual(closes, [3, 2, 1, 0, 2])
        self.assertEqual(releases, [3, 1, 0, 2, 1])
        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_failed_branch_cleanup_preserves_the_original_stop_and_explicit_retry(self):
        ledger = self.branch_ledger()
        stop = InterruptedError("fixture owner Stop")
        close_error = OSError("fixture activity close refused")
        progress_error = BrokenPipeError("fixture disconnected terminal progress")
        attempts = []
        grant = ledger.reserve("best-work-component", "ram", 73,
            observed_ram_bytes=0, ram_budget_bytes=4096, verified=True)

        class Session:
            def advance(self):
                raise stop

            def close(self):
                attempts.append("close")
                if len(attempts) == 1:
                    raise close_error

        def release():
            attempts.append("release")
            grant.release()

        def progress(event):
            if not event["active"]:
                raise progress_error

        with self.assertRaises(InterruptedError) as stopped:
            run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.1,
                exploration_budget=1, start=lambda _: (Session(), {}, release),
                finish=lambda *_: self.fail("a stopped branch must not select a result"),
                cancelled=lambda: False, steered=lambda: False, progress=progress)
        self.assertIs(stopped.exception, stop)
        self.assertIs(stop.best_work_cleanup_error, close_error)
        self.assertIs(stop.best_work_progress_error, progress_error)
        self.assertEqual(attempts, ["close"])
        self.assertEqual(ledger.status()["ramEscrowBytes"], 73)
        stop.best_work_retirement_owner.retry_cleanup()
        self.assertEqual(attempts, ["close", "close", "release"])
        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_interrupted_result_retains_close_failure_without_handing_off_a_selection(self):
        ledger = self.branch_ledger()
        close_error = OSError("fixture activity close refused")
        flag, attempts = [], []
        grant = ledger.reserve("best-work-component", "ram", 79,
            observed_ram_bytes=0, ram_budget_bytes=4096, verified=True)

        class Session:
            done = False

            def advance(self):
                flag.append(True)
                return {'step': 0}

            def close(self):
                attempts.append("close")
                if len(attempts) == 1:
                    raise close_error

        result = run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.1,
            exploration_budget=1, start=lambda _: (Session(), {}, grant.release),
            finish=lambda *_: self.fail("a steered branch must not select a result"),
            cancelled=lambda: False, steered=lambda: bool(flag))
        self.assertEqual(result["interrupted"], "steered")
        self.assertIsNone(result["selection"])
        self.assertIs(result["best_work_cleanup_error"], close_error)
        self.assertEqual(ledger.status()["ramEscrowBytes"], 79)
        result["best_work_retirement_owner"].retry_cleanup()
        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_preissued_partial_retirement_slots_settle_once_without_reentry(self):
        ledger = self.branch_ledger()
        retirement = BestWorkRetirement()
        session_slot, grant_slot = retirement.hold(None, None), retirement.hold(None, None)
        test, attempts = self, []

        class CloseOnlySession:
            def close(self):
                attempts.append("close")
                with test.assertRaisesRegex(RuntimeError, "cannot recursively retire"):
                    retirement.retry_cleanup()

        session_slot[0] = CloseOnlySession()
        grant = ledger.reserve("best-work-component", "ram", 83,
            observed_ram_bytes=0, ram_budget_bytes=4096, verified=True)
        grant_slot[1] = grant.release
        retirement.retry_cleanup()
        retirement.retry_cleanup()
        self.assertEqual(attempts, ["close"])
        self.assertEqual((session_slot, grant_slot), ([None, None], [None, None]))
        self.assertFalse(retirement.pending)
        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_start_retirement_survives_another_branch_close_failure(self):
        ledger = self.branch_ledger()
        prior = BestWorkRetirement()
        stop = InterruptedError("fixture pending constructor Stop")
        close_error = OSError("fixture earlier branch close refused")
        events = []
        grants = [ledger.reserve("best-work-component", "ram", size,
            observed_ram_bytes=0, ram_budget_bytes=4096, verified=True) for size in (89, 97)]

        class FirstSession:
            def close(self):
                events.append("close first")
                if events.count("close first") == 1:
                    raise close_error

        def release_second():
            events.append("release second")
            grants[1].release()

        def start(spec):
            if spec.ordinary:
                return FirstSession(), {}, grants[0].release
            prior.hold(None, release_second)
            stop.best_work_retirement_owner = prior
            raise stop

        with self.assertRaises(InterruptedError) as stopped:
            run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.9,
                exploration_budget=1, start=start, finish=lambda *_: self.fail("constructor Stop"),
                cancelled=lambda: False, steered=lambda: False)
        self.assertIs(stopped.exception, stop)
        self.assertEqual(events, ["close first"])
        self.assertEqual(ledger.status()["ramEscrowBytes"], 89 + 97)
        stop.best_work_retirement_owner.retry_cleanup()
        self.assertEqual(events, ["close first", "release second", "close first"])
        self.assertFalse(prior.pending)
        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_pause_handoff_preserves_excluded_failed_session_until_close_acknowledges(self):
        ledger = self.branch_ledger()
        grants, events = [], []
        close_error = OSError("fixture excluded session still owns its activity")

        class Session:
            def __init__(self, index):
                self.index = index

            def close(self):
                events.append(("close", self.index))
                if self.index == 0 and events.count(("close", 0)) == 1:
                    raise close_error

        class Cursor:
            def close(self):
                events.append(("cursor", 1))

        def start(spec):
            index = spec.index
            lease = ledger.reserve("best-work-component", "ram", 101 + index,
                observed_ram_bytes=0, ram_budget_bytes=4096, verified=True)
            grants.append(lease)

            def release():
                events.append(("release", index))
                lease.release()

            return Session(index), {}, release

        def freeze(spec, _session, metadata):
            self.assertEqual(spec.index, 1)
            return {"session": {"cursor": Cursor()}, "metadata": metadata}

        def advance(*_args):
            return {"events": {"0": {"error": "OSError", "message": "already failed"}}, "suspended": True}

        with self.assertRaises(BestWorkSearchPaused) as stopped:
            run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.9,
                exploration_budget=1, start=start, finish=lambda *_: self.fail("suspended search"),
                cancelled=lambda: False, steered=lambda: False, advance_round=advance, freeze=freeze)
        paused = stopped.exception
        self.assertEqual([row["spec"]["index"] for row in paused.branches], [1])
        self.assertEqual(events, [])
        with self.assertRaises(OSError) as failed:
            paused.close()
        self.assertIs(failed.exception, close_error)
        self.assertEqual(events, [("cursor", 1), ("release", 1), ("close", 0)])
        with ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT token,bytes,state FROM leases WHERE kind='ram'").fetchall(),
                [(grants[0].token, 101, "pending")])
        paused.close()
        paused.close()
        self.assertEqual(events, [("cursor", 1), ("release", 1), ("close", 0), ("close", 0), ("release", 0)])
        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_partial_freeze_keeps_returned_cursor_with_its_original_grant_and_stop(self):
        ledger = self.branch_ledger()
        stop = InterruptedError("fixture later branch freeze stopped")
        cursor_error = OSError("fixture exact returned cursor close refused")
        grants, closes, releases, records = {}, [], [], {}

        class Session:
            def __init__(self, index):
                self.index = index

            def close(self):
                closes.append(("session", self.index))

        class Cursor:
            def __init__(self, index):
                self.index = index

            def close(self):
                event = ("cursor", self.index)
                closes.append(event)
                if self.index == 0 and closes.count(event) == 1:
                    raise cursor_error

        def start(spec):
            index = spec.index
            lease = ledger.reserve("best-work-component", "ram", 131 + index,
                observed_ram_bytes=0, ram_budget_bytes=4096, verified=True)
            grants[index] = lease

            def release():
                releases.append(index)
                lease.release()

            return Session(index), {}, release

        def freeze(spec, session, metadata):
            if spec.index == 2:
                raise stop
            self.assertLess(spec.index, 2)
            session.close()
            record = {"cursor": Cursor(spec.index)}
            records[spec.index] = record
            return {"session": record, "metadata": metadata}

        with self.assertRaises(InterruptedError) as stopped:
            run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.9,
                exploration_budget=3, start=start, finish=lambda *_: self.fail("partial suspension"),
                cancelled=lambda: False, steered=lambda: False,
                advance_round=lambda *_: {"events": {}, "suspended": True}, freeze=freeze)
        self.assertIs(stopped.exception, stop)
        self.assertIs(stop.best_work_cleanup_error, cursor_error)
        self.assertEqual(closes.count(("session", 0)), 1)
        self.assertEqual(closes.count(("session", 1)), 1)
        self.assertCountEqual(releases, [1, 2, 3])
        self.assertIsInstance(records[0]["cursor"], Cursor)
        self.assertIsNone(records[1]["cursor"])
        with ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT token,bytes,state FROM leases WHERE kind='ram'").fetchall(),
                [(grants[0].token, 131, "pending")])
        stop.best_work_retirement_owner.retry_cleanup()
        stop.best_work_retirement_owner.retry_cleanup()
        self.assertEqual(closes.count(("cursor", 0)), 2)
        self.assertEqual(closes.count(("cursor", 1)), 1)
        self.assertIsNone(records[0]["cursor"])
        self.assertCountEqual(releases, [0, 1, 2, 3])
        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_capture_precedes_pause_publication_and_keeps_failed_invocation_for_retry(self):
        for fail_publication in (False, True):
            with self.subTest(fail_publication=fail_publication):
                ledger = self.branch_ledger()
                stop = InterruptedError("fixture pause publication stopped")
                close_error = OSError("fixture copied invocation close refused")
                attempts = []
                snapshot = {"exact snapshot": object()}
                grant = ledger.reserve("best-work-component", "ram", 137,
                    observed_ram_bytes=0, ram_budget_bytes=4096, verified=True)

                class Session:
                    def close(self): attempts.append("session")

                class Cursor:
                    def close(self): attempts.append("cursor")

                record = {"cursor": Cursor(), "invocation": snapshot}

                def freeze(_spec, session, metadata):
                    session.close()
                    return {"session": record, "metadata": metadata}

                def close_snapshot(value):
                    self.assertIs(value, snapshot)
                    attempts.append("invocation")
                    if attempts.count("invocation") == 1:
                        raise close_error

                def run():
                    return run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.1,
                        exploration_budget=1, start=lambda _: (Session(), {}, grant.release),
                        finish=lambda *_: self.fail("suspended search"), cancelled=lambda: False,
                        steered=lambda: False, advance_round=lambda *_: {"events": {}, "suspended": True},
                        freeze=freeze, close_frozen_snapshot=close_snapshot)

                if fail_publication:
                    with patch.object(BestWorkSearchPaused, "__init__", side_effect=stop), \
                            self.assertRaises(InterruptedError) as stopped:
                        run()
                    self.assertIs(stopped.exception, stop)
                    self.assertIs(stop.best_work_cleanup_error, close_error)
                    retry = stop.best_work_retirement_owner.retry_cleanup
                else:
                    with self.assertRaises(BestWorkSearchPaused) as paused:
                        run()
                    self.assertEqual(attempts, ["session"])
                    self.assertIs(paused.exception.branches[0]["session"], record)
                    retry = paused.exception.close
                    with self.assertRaises(OSError) as failed:
                        retry()
                    self.assertIs(failed.exception, close_error)
                self.assertEqual(attempts, ["session", "cursor", "invocation"])
                self.assertIsNone(record["cursor"])
                self.assertIs(record["invocation"], snapshot)
                self.assertEqual(ledger.status()["ramEscrowBytes"], 137)
                retry()
                retry()
                self.assertEqual(attempts, ["session", "cursor", "invocation", "invocation"])
                self.assertIsNone(record["invocation"])
                self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_unreturned_freeze_record_keeps_one_grant_until_both_source_and_capture_close(self):
        ledger = self.branch_ledger()
        stop = InterruptedError("fixture freeze failed after capture")
        close_error = OSError("fixture original session close refused")
        attempts = []
        snapshot = {"exact snapshot": object()}
        grant = ledger.reserve("best-work-component", "ram", 139,
            observed_ram_bytes=0, ram_budget_bytes=4096, verified=True)

        class Session:
            def close(self):
                attempts.append("session")
                if attempts.count("session") == 1:
                    raise close_error

        class Cursor:
            def close(self): attempts.append("cursor")

        record = {"cursor": Cursor(), "invocation": snapshot}

        def freeze(*_args):
            stop.best_work_unreturned_frozen = record
            raise stop

        def close_snapshot(value):
            self.assertIs(value, snapshot)
            attempts.append("invocation")

        with self.assertRaises(InterruptedError) as stopped:
            run_best_work(seed=71, ordinary_temperature=.65, normalized_entropy=.1,
                exploration_budget=1, start=lambda _: (Session(), {}, grant.release),
                finish=lambda *_: self.fail("partial capture"), cancelled=lambda: False,
                steered=lambda: False, advance_round=lambda *_: {"events": {}, "suspended": True},
                freeze=freeze, close_frozen_snapshot=close_snapshot)
        self.assertIs(stopped.exception, stop)
        self.assertIs(stop.best_work_cleanup_error, close_error)
        self.assertFalse(hasattr(stop, "best_work_unreturned_frozen"))
        self.assertEqual(attempts, ["session", "cursor", "invocation"])
        self.assertEqual(record, {"cursor": None, "invocation": None})
        self.assertEqual(ledger.status()["ramEscrowBytes"], 139)
        stop.best_work_retirement_owner.retry_cleanup()
        stop.best_work_retirement_owner.retry_cleanup()
        self.assertEqual(attempts, ["session", "cursor", "invocation", "session"])
        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)


if __name__ == '__main__':
    unittest.main()
