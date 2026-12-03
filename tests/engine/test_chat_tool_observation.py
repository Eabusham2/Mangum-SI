"""Inbox and scripted decoding control only; no neural model or training."""
import hashlib
import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from omni_core.chat_tool_observation import ChatToolObservationInbox, FORMAT
from omni_core.best_work_boundary import (PrivateEffectBoundary, SelectedEffectBoundary,
    best_work_deferred_handoff_scope, pending_best_work_deferred_action)
from omni_core.generation_cursor import NativeGenerationSuspended
from omni_core.native_action_protocol import NativeActionEmissionLedger
from omni_core.offload import NeuralStateResourcePause
from omni_core.model import OmniDecoder
from tests.engine.test_native_text_conditioning_boundary import ScriptedTokenLoop


def observation(output="actual external 中文 result", *, action_id="a" * 32, tool_id="web.search", action="search"):
    value = {"format": FORMAT, "brainId": "brain", "turnId": "turn", "neuralActionId": action_id,
        "actionEventId": "event", "executionId": "execution", "toolId": tool_id, "action": action,
        "completedAt": "2026-09-30T12:00:00.000Z", "payloadJson": json.dumps({"outputPresent": True, "output": output}, ensure_ascii=False)}
    value["payloadSha256"] = hashlib.sha256(value["payloadJson"].encode()).hexdigest()
    fields = [value[name] for name in ("format", "brainId", "turnId", "neuralActionId", "actionEventId",
        "executionId", "toolId", "action", "completedAt", "payloadSha256")]
    value["observationId"] = hashlib.sha256("\x00".join(fields).encode()).hexdigest()
    return value


class ChatToolObservationTests(unittest.TestCase):
    def inbox(self, **kwargs):
        inbox = ChatToolObservationInbox("brain", "turn", kwargs.pop("admit", lambda _size: True), **kwargs)
        inbox.register("a" * 32, {"kind": "tool", "toolId": "web.search", "action": "search"})
        return inbox

    def test_only_actual_emitted_action_can_offer_exact_bound_evidence(self):
        inbox = self.inbox()
        value = observation()
        self.assertTrue(inbox.offer(value)["accepted"])
        self.assertTrue(inbox.offer(value)["duplicate"])
        self.assertEqual(inbox.drain(), [value])
        self.assertEqual(inbox.drain(), [])

    def test_wrong_turn_action_or_changed_payload_does_not_enter_native_work(self):
        for field, bad in (("turnId", "other"), ("neuralActionId", "b" * 32), ("payloadJson", "{}")):
            inbox, value = self.inbox(), observation()
            value[field] = bad
            with self.assertRaises(ValueError): inbox.offer(value)
            self.assertEqual(inbox.drain(), [])

    def test_closed_and_resource_pressure_keep_evidence_unused_not_truncated(self):
        inbox = self.inbox(admit=lambda _size: False)
        self.assertFalse(inbox.offer(observation())["accepted"])
        inbox.close()
        self.assertEqual(inbox.offer(observation())["reason"], "turn-output-closed")

    def test_accepted_decoded_rpc_lease_is_held_until_neural_consume_or_close(self):
        class Lease:
            released = 0
            def release(self): self.released += 1

        inbox, lease = self.inbox(), Lease()
        self.assertTrue(inbox.offer(observation(), lease)["accepted"])
        self.assertEqual(lease.released, 0)
        delivered = inbox.drain()
        self.assertEqual(lease.released, 0)
        delivered[0].release()
        delivered[0].release()
        self.assertEqual(lease.released, 1)

        another, pending_lease = self.inbox(), Lease()
        another.offer(observation(), pending_lease)
        another.close()
        self.assertEqual(pending_lease.released, 1)

    def test_nested_json_validation_uses_an_atomic_parse_reservation(self):
        events = []
        class ParseLease:
            def __enter__(self): events.append("enter")
            def __exit__(self, *_args): events.append("exit")
        inbox = self.inbox(reserve_parse=lambda amount, name:
            (events.append((amount, name)), ParseLease())[1])
        self.assertTrue(inbox.offer(observation({"nested": [1, 2, 3]}))["accepted"])
        self.assertEqual(events[1:], ["enter", "exit"])
        self.assertGreater(events[0][0], 0)

        def blocked(*_args):
            raise NeuralStateResourcePause("fixture resource pause", {"paused": True})
        refused = self.inbox(reserve_parse=blocked)
        self.assertEqual(refused.offer(observation())["reason"], "observation-resource-pressure")
        self.assertEqual(refused.drain(), [])

    def test_wait_can_receive_a_complete_result_without_a_fake_message(self):
        inbox = self.inbox(wait_seconds=.05)
        timer = threading.Timer(.002, lambda: inbox.offer(observation()))
        timer.start()
        try: self.assertEqual(inbox.wait_pending(), [observation()])
        finally: timer.join()

    def test_refusal_releases_only_the_correlated_wait_without_observation(self):
        inbox = self.inbox(wait_seconds=1.)
        other = "b" * 32
        inbox.register(other, {"kind": "tool", "toolId": "web.search", "action": "search"})
        settled = []
        def decline():
            settled.append(inbox.settle_without_result("c" * 32))
            settled.append(inbox.settle_without_result("a" * 32))
        thread = threading.Timer(.002, decline)
        thread.start()
        try: self.assertEqual(inbox.wait_selected_action("a" * 32), [])
        finally: thread.join()
        self.assertEqual(settled, [False, True])
        self.assertEqual(inbox.awaiting, {other})
        saved = inbox.suspension_state()
        self.assertEqual(saved["receipts"], {})
        restored = ChatToolObservationInbox.from_suspension_state(saved, "brain", "turn", lambda _: True)
        self.assertNotIn("a" * 32, restored.awaiting)
        self.assertEqual(restored.wait_selected_action("a" * 32), [])
        self.assertEqual(restored.awaiting, {other})

    def test_selected_wait_yields_for_pause_without_spending_its_result_timeout(self):
        inbox = self.inbox(wait_seconds=10.)
        paused = threading.Event()
        entered = threading.Event()
        inbox.service_pending = entered.set
        outcome = []
        thread = threading.Thread(target=lambda: outcome.append(inbox.wait_selected_action(
            "a" * 32, suspension_check=paused.is_set)), daemon=True)
        thread.start()
        self.assertTrue(entered.wait(1.), "did not reach the real result wait")
        paused.set()
        thread.join(1.)
        if thread.is_alive():
            inbox.close()
            thread.join(1.)
            self.fail("Pause waited for the tool result timeout")
        self.assertEqual(outcome, [None])
        self.assertEqual(inbox.suspension_state()["awaiting"], ["a" * 32])
        self.assertTrue(inbox.offer(observation())["accepted"])
        self.assertEqual(inbox.wait_selected_action("a" * 32), [observation()])

    def test_selected_wait_still_requires_its_result_after_the_approval_clock_expires(self):
        action_id = "a" * 32
        inbox = self.inbox(wait_seconds=1.)
        terminal = observation("actual result after the approval deadline")
        now = 0.
        def wait_for_reader(_delay=None):
            nonlocal now
            if now == 0.:
                now = 2.  # Approval-duration deadline passes without a result.
                return
            self.assertIn(action_id, inbox.awaiting)
            self.assertTrue(inbox.offer(terminal)["accepted"])

        # Drive only time and the reader wake; registration, exact receipt
        # admission and the selected wait remain the production operations.
        with patch("omni_core.chat_tool_observation.time", SimpleNamespace(monotonic=lambda: now)), \
             patch.object(inbox.ready, "wait", side_effect=wait_for_reader):
            self.assertEqual(inbox.wait_selected_action(action_id), [terminal])
        self.assertNotIn(action_id, inbox.awaiting)

    def test_stop_or_timeout_never_manufactures_result_data(self):
        self.assertEqual(self.inbox(cancelled=lambda: True, wait_seconds=1000).wait_pending(), [])
        self.assertEqual(self.inbox(wait_seconds=0).wait_pending(), [])

    def test_nested_writer_compute_does_not_spend_the_external_result_wait_budget(self):
        # No model. The private writer callback intentionally lasts longer
        # than the external wait allowance; its result arrives just afterwards.
        inbox = self.inbox(wait_seconds=.015)
        invoked = []
        def service():
            if not invoked:
                invoked.append(True)
                time.sleep(.025)
                timer = threading.Timer(.002, lambda: inbox.offer(observation()))
                timer.start()
        inbox.service_pending = service
        self.assertEqual(inbox.wait_pending(), [observation()])

    def test_suspended_consumed_and_pending_evidence_preserve_exact_seen_receipts(self):
        inbox = self.inbox(wait_seconds=0)
        first = observation("already consumed")
        self.assertTrue(inbox.offer(first)["accepted"])
        inbox.drain()
        second = observation("not yet consumed")
        self.assertTrue(inbox.offer(second)["accepted"])
        saved = inbox.suspension_state()
        inbox.close()
        restored = ChatToolObservationInbox.from_suspension_state(saved, "brain", "turn", lambda _size: True)
        self.assertTrue(restored.offer(first)["duplicate"])
        self.assertTrue(restored.offer(second)["duplicate"])
        self.assertEqual(restored.drain(), [second])
        self.assertEqual(set(restored.receipts), {first["observationId"], second["observationId"]})
        restored.close()

    def test_suspension_rejects_a_missing_consumed_effect_receipt(self):
        inbox = self.inbox(wait_seconds=0)
        inbox.offer(observation())
        saved = inbox.suspension_state()
        saved["receipts"] = {}
        with self.assertRaisesRegex(ValueError, "suspension ownership"):
            ChatToolObservationInbox.from_suspension_state(saved, "brain", "turn", lambda _size: True)

    def test_live_conditioning_is_applied_before_forward_and_eos_not_just_queued(self):
        fixture = ScriptedTokenLoop(lambda _step, _bias: 2)
        prompt = torch.tensor([[1, 259, 100, 260]])
        def condition(_bias, _step):
            return {"memoryBias": torch.ones(1, 4), "observationBindings": [{"observationId": "actual"}]}
        generated, _ = OmniDecoder.generate(fixture, prompt, memory_bias=torch.zeros(1, 4), max_new_tokens=4,
            top_k=1, conditioning_callback=condition)
        self.assertEqual(fixture.calls[0][1][0, 0].item(), 1)
        self.assertEqual(fixture.last_generation_tool_observations[0]["nativeDecodingUsed"], True)
        self.assertEqual(generated[0, -1].item(), 2)

    def test_natural_eos_can_resume_under_actual_tool_evidence_without_spending_a_fake_token(self):
        fixture = ScriptedTokenLoop(lambda index, bias: 2 if index == 0 or index > 1 else ord("B") + 3)
        prompt = torch.tensor([[1, 259, 100, 260]])
        def condition(_bias, _step): return {}
        waits = []
        def ready(_bias, _step):
            waits.append(True)
            return {"memoryBias": torch.ones(1, 4), "observationBindings": [{"observationId": "actual"}]} if len(waits) == 1 else {}
        condition.wait_for_evidence = ready
        generated, entropies = OmniDecoder.generate(fixture, prompt, memory_bias=torch.zeros(1, 4), max_new_tokens=2,
            top_k=1, conditioning_callback=condition)
        self.assertEqual(generated[0, prompt.shape[1]:].tolist(), [ord("B") + 3, 2])
        self.assertEqual(len(entropies), 2)
        self.assertEqual(fixture.last_generation_tool_observations[0]["tokenOffset"], 0)

    def test_explicit_native_stop_never_waits_for_pending_tools(self):
        fixture = ScriptedTokenLoop(lambda *_: 2)
        def condition(_bias, _step): return {}
        condition.wait_for_evidence = lambda *_: self.fail("native Stop waited")
        prompt = torch.tensor([[1, 259, 100, 260]])
        generated, _ = OmniDecoder.generate(fixture, prompt, max_new_tokens=4, top_k=1,
            activity_callback=lambda *_: {"stop": True}, conditioning_callback=condition)
        self.assertTrue(torch.equal(generated, prompt))

    def test_best_work_proposal_stops_privately_then_selected_reply_waits_before_speech(self):
        action = {"kind": "tool", "toolId": "system.files", "action": "write", "arguments": {"path": "example.txt"}}
        prompt = torch.tensor([[1, 259, 100, 260]])
        private = PrivateEffectBoundary()
        private_ledger = NativeActionEmissionLedger("turn")
        private_decoder = ScriptedTokenLoop(lambda *_: ord("A") + 3)
        draft, _ = OmniDecoder.generate(private_decoder, prompt, max_new_tokens=3, top_k=1,
            activity_callback=lambda _hidden, step, _entropy: {"stop": private(private_ledger.register(action, step=step, phase="pre-speech"))})
        self.assertTrue(torch.equal(draft, prompt))
        self.assertIsNotNone(private.action)

        events = []
        selected = SelectedEffectBoundary(private.action)
        live_ledger = NativeActionEmissionLedger("turn")
        live_decoder = ScriptedTokenLoop(lambda index, _bias: [ord("A") + 3, ord("B") + 3, 2][index])
        def activity(_hidden, step, _entropy):
            proposal = live_ledger.register(action, step=step, phase="pre-speech")
            if proposal is not None:
                selected.check(proposal)
                events.append(("execute", proposal["actionId"]))
            return {}
        activity.peek_best_work_wait = lambda: selected.awaiting
        activity.take_best_work_wait = selected.take_wait
        activity.has_best_work_wait = lambda: selected.awaiting is not None
        def condition(*_args): return {}
        def wait(action_id, _current, step, **_kwargs):
            events.append(("observe", action_id))
            self.assertEqual(step, 0)
            return {"memoryBias": torch.ones(1, 4), "observationBindings": [{"observationId": "actual"}]}
        condition.wait_for_best_work_action = wait
        streamed = []
        actual, _ = OmniDecoder.generate(live_decoder, prompt, memory_bias=torch.zeros(1, 4), max_new_tokens=3,
            top_k=1, activity_callback=activity, conditioning_callback=condition,
            token_callback=lambda token, *_: streamed.extend(token.reshape(-1).tolist()))
        self.assertEqual(actual[0, prompt.shape[1]:].tolist(), [ord("B") + 3, 2])
        self.assertEqual(streamed, [ord("B") + 3, 2])
        self.assertEqual(events, [("execute", private.action["actionId"]), ("observe", private.action["actionId"])])

    def test_pause_preserves_the_exact_selected_wait_or_its_drained_conditioning(self):
        for race in ("queued", "integrated", "queued_with_prior_sensory"):
            with self.subTest(race=race):
                result_already_drained = race == "integrated"
                prior_sensory = race == "queued_with_prior_sensory"
                pause = threading.Event()
                prompt = torch.tensor([[1, 259, 100, 260]])
                bias = torch.zeros(1, 4)
                action = {"kind": "tool", "toolId": "web.search", "action": "search", "arguments": {"query": "fixture"}}
                registered = NativeActionEmissionLedger("turn").register(action, step=0, phase="pre-speech")
                selected = SelectedEffectBoundary(registered)
                inbox = ChatToolObservationInbox("brain", "turn", lambda _: True, wait_seconds=10.)
                evidence = observation(action_id=registered["actionId"])
                emits, used = [], []

                def activity(_hidden, _step, _entropy):
                    if not selected.crossed:
                        selected.check(registered)
                        emits.append(registered["actionId"])
                        inbox.register(registered["actionId"], registered)
                        if result_already_drained:
                            self.assertTrue(inbox.offer(evidence)["accepted"])
                    return {}

                activity.peek_best_work_wait = lambda: selected.awaiting
                activity.take_best_work_wait = lambda: selected.take_wait()
                activity.has_best_work_wait = lambda: selected.awaiting is not None

                def condition(*_args):
                    self.assertEqual(inbox.drain(), [], "bypassed the selected-action wait")
                    return {}

                def wait(action_id, current, step, **options):
                    self.assertEqual(action_id, registered["actionId"])
                    self.assertEqual(step, 0)
                    received = inbox.wait_selected_action(action_id, **options)
                    if received is None:
                        return None
                    self.assertEqual(received, [evidence])
                    if prior_sensory:
                        self.assertTrue(torch.equal(current, torch.full((1, 4), .5)),
                            "resumed preceding sensory evidence was bypassed while waiting")
                    used.append(received[0]["observationId"])
                    for item in received:
                        item.release()
                    if result_already_drained:
                        pause.set()  # Result just integrated; before another forward.
                    return {"memoryBias": torch.ones(1, 4),
                        "observationBindings": [{"observationId": evidence["observationId"]}]}

                condition.wait_for_best_work_action = wait
                if prior_sensory:
                    condition.suspension_conditioning = lambda _: {"memoryBias": torch.full((1, 4), .5),
                        "observationBindings": [{"observationId": "already-admitted-sensory", "observationKind": "live-sensory"}]}
                if not result_already_drained:
                    def arrive_as_paused():
                        # The result races Pause but was admitted before
                        # checkpoint custody moves away from the live inbox.
                        pause.set()
                        self.assertTrue(inbox.offer(evidence)["accepted"])
                    inbox.service_pending = arrive_as_paused

                def choose(index, exact_bias):
                    if index == 0:
                        self.assertTrue(torch.equal(exact_bias, bias))
                        return ord("A") + 3  # not published before the result
                    self.assertTrue(torch.equal(exact_bias, torch.ones(1, 4)))
                    return ord("B") + 3 if index == 1 else 2

                fixture = ScriptedTokenLoop(choose)
                streamed = []
                def run(**kwargs):
                    return OmniDecoder.generate(fixture, prompt, memory_bias=bias, max_new_tokens=3, top_k=1,
                        activity_callback=activity, conditioning_callback=condition, suspension_check=pause.is_set,
                        token_callback=lambda token, *_: streamed.extend(token.reshape(-1).tolist()), **kwargs)

                with self.assertRaises(NativeGenerationSuspended) as suspended:
                    run()
                cursor = suspended.exception.cursor
                self.assertEqual(streamed, [])
                self.assertTrue(torch.equal(cursor.generated, prompt))
                self.assertEqual(len(fixture.calls), 1)
                self.assertEqual(selected.awaiting, None if result_already_drained else registered["actionId"])
                self.assertEqual(cursor.resumed_conditioning is not None, result_already_drained or prior_sensory)
                saved = inbox.suspension_state()
                self.assertEqual(saved["pending"], [] if result_already_drained else [evidence])
                inbox.close()
                inbox = ChatToolObservationInbox.from_suspension_state(saved, "brain", "turn", lambda _: True)
                selected = SelectedEffectBoundary.restore(selected.state())
                pause.clear()
                try:
                    result, _ = run(resume_cursor=cursor)
                finally:
                    cursor.close()
                    inbox.close()
                self.assertEqual(streamed, [ord("B") + 3, 2])
                self.assertEqual(result[0, prompt.shape[1]:].tolist(), streamed)
                self.assertEqual(emits, [registered["actionId"]])
                self.assertEqual(used, [evidence["observationId"]])
                self.assertIsNone(selected.awaiting)
                self.assertEqual([entry["observationId"] for entry in fixture.last_generation_observations],
                    (["already-admitted-sensory"] if prior_sensory else []) + [evidence["observationId"]])

    def test_best_work_does_not_approve_a_different_replayed_action(self):
        original = {"kind": "tool", "toolId": "system.files", "action": "read", "arguments": {"path": "a"}}
        ledger = NativeActionEmissionLedger("turn")
        chosen = SelectedEffectBoundary(ledger.register(original, step=0, phase="pre-speech"))
        with self.assertRaisesRegex(RuntimeError, "different executable action"):
            chosen.check(ledger.register({**original, "arguments": {"path": "b"}}, step=0, phase="pre-speech"))
        self.assertFalse(chosen.crossed)
        self.assertIsNone(chosen.take_wait())

    def test_native_fork_handoff_marks_only_an_opted_in_verified_native_spawn(self):
        proposal = {"kind": "agent", "toolId": "agent.fork", "action": "spawn", "arguments": {"objective": "Fixture"}}
        for enabled, action in ((False, proposal), (True, proposal), (True, {**proposal, "action": "start"}),
                (True, {**proposal, "arguments": {"objective": "Fixture", "backend": "helper"}}),
                (True, {"kind": "evolve", "toolId": "source.self-modify", "action": "propose", "arguments": {}})):
            with self.subTest(enabled=enabled, action=action), best_work_deferred_handoff_scope(enabled):
                registered = NativeActionEmissionLedger("turn").register(action, step=0, phase="pre-speech")
                expected = enabled and action is proposal
                private = PrivateEffectBoundary()
                self.assertTrue(private(registered))
                self.assertNotIn("bestWorkDeferredResult", registered)
                selected = SelectedEffectBoundary(registered)
                selected.check(registered)
                self.assertEqual(registered.get("bestWorkDeferredResult", False), expected)
                self.assertEqual(selected.awaiting, registered["actionId"] if expected else None)

    def test_selected_native_spawn_yields_before_speech_and_waits_once_on_resume(self):
        prompt, bias = torch.tensor([[1, 259, 100, 260]]), torch.zeros(1, 4)
        ledger = NativeActionEmissionLedger("turn")
        registered = ledger.register({"kind": "agent", "toolId": "agent.fork", "action": "spawn",
            "arguments": {"objective": "Fixture"}}, step=0, phase="pre-speech")
        selected = SelectedEffectBoundary(registered)
        inbox = ChatToolObservationInbox("brain", "turn", lambda _: True, wait_seconds=0.)
        handoff, emits, streamed, used = False, [], [], []
        evidence = observation({"state": "queued", "jobId": "fixture-job"}, action_id=registered["actionId"], tool_id="agent.fork", action="spawn")

        def activity(_hidden, _step, _entropy):
            nonlocal handoff
            if not selected.crossed:
                selected.check(registered)
                inbox.register(registered["actionId"], registered)
                handoff = registered.get("bestWorkDeferredResult") is True
                emits.append(registered["actionId"])
            return {}
        activity.peek_best_work_wait = lambda: selected.awaiting
        activity.take_best_work_wait = lambda: selected.take_wait()
        activity.has_best_work_wait = lambda: selected.awaiting is not None

        def condition(*_args):
            self.assertEqual(inbox.drain(), [])
            return {}
        def wait(action_id, current, step, **options):
            self.assertEqual(action_id, registered["actionId"])
            received = inbox.wait_selected_action(action_id, **options)
            self.assertEqual(received, [evidence])
            used.extend(row["observationId"] for row in received)
            for row in received: row.release()
            return {"memoryBias": torch.ones(1, 4), "observationBindings": [{"observationId": evidence["observationId"]}]}
        condition.wait_for_best_work_action = wait

        def choose(index, actual_bias):
            self.assertTrue(torch.equal(actual_bias, bias if index == 0 else torch.ones(1, 4)))
            return [ord("A") + 3, ord("B") + 3, 2][index]
        fixture = ScriptedTokenLoop(choose)

        def run(**kwargs):
            return OmniDecoder.generate(fixture, prompt, memory_bias=bias, max_new_tokens=3, top_k=1,
                activity_callback=activity, conditioning_callback=condition, suspension_check=lambda: handoff,
                token_callback=lambda token, *_: streamed.extend(token.reshape(-1).tolist()), **kwargs)

        with best_work_deferred_handoff_scope(True), self.assertRaises(NativeGenerationSuspended) as stopped:
            run()
        cursor = stopped.exception.cursor
        try:
            self.assertEqual((streamed, used, len(fixture.calls)), ([], [], 1))
            self.assertTrue(torch.equal(cursor.generated, prompt))
            self.assertEqual(pending_best_work_deferred_action({"actions": [registered], "inbox": inbox.suspension_state()}),
                registered["actionId"])
            self.assertTrue(inbox.offer(evidence)["accepted"])
            self.assertIsNone(pending_best_work_deferred_action({"actions": [registered], "inbox": inbox.suspension_state()}))
            handoff = False
            selected = SelectedEffectBoundary.restore(selected.state())
            result, _ = run(resume_cursor=cursor)
            self.assertEqual(result[0, prompt.shape[1]:].tolist(), [ord("B") + 3, 2])
            self.assertEqual(streamed, [ord("B") + 3, 2])
            self.assertEqual(used, [evidence["observationId"]])
            self.assertEqual(emits, [registered["actionId"]])
        finally:
            cursor.close()
            inbox.close()

    def test_verified_helper_learning_and_candidate_queues_register_exact_inline_protocols(self):
        routes = [({"kind": "agent", "toolId": "agent.fork", "action": "start", "arguments": {"backend": "helper"}},
                   ("agent.fork", "start")),
                  ({"kind": "learn", "arguments": {"inputs": [{"kind": "text", "text": "fixture"}]}},
                   ("data.learn", "start")),
                  ({"kind": "evolve", "toolId": "brain.weights", "action": "propose", "arguments": {
                      "objective": "Fixture proposal", "weightPatch": {"format": "omni-weight-patch"}}},
                   ("brain.weights", "propose")),
                  ({"kind": "evolve", "toolId": "source.self-modify", "action": "propose", "arguments": {
                      "objective": "Fixture practice", "candidateKind": "neural", "practice": True}},
                   ("source.self-modify", "propose")),
                  ({"kind": "evolve", "toolId": "source.self-modify", "action": "propose", "arguments": {
                      "objective": "Fixture Nap", "candidateKind": "neural", "nap": True}},
                   ("source.self-modify", "propose"))]
        for proposal, protocol in routes:
            with self.subTest(protocol=protocol):
                ledger = NativeActionEmissionLedger("turn")
                action = ledger.register(proposal, step=0, phase="mid-generation")
                inbox = ChatToolObservationInbox("brain", "turn", lambda _size: True)
                inbox.register(action["actionId"], action)
                self.assertFalse(inbox.awaiting)
                private = PrivateEffectBoundary()
                self.assertTrue(private(action))
                self.assertNotIn("bestWorkInlineResult", action)
                boundary = SelectedEffectBoundary(action)
                boundary.check(action)
                self.assertIs(action["bestWorkInlineResult"], True)
                self.assertEqual(boundary.take_wait(), action["actionId"])
                inbox.register(action["actionId"], action)
                self.assertEqual(inbox.expected[action["actionId"]], protocol)
                evidence = observation({"state": "queued", "id": "saved-job"}, action_id=action["actionId"],
                    tool_id=protocol[0], action=protocol[1])
                self.assertTrue(inbox.offer(evidence)["accepted"])
                self.assertEqual(inbox.drain(), [evidence])
                inbox.close()

    def test_selected_evaluation_and_parent_mutations_do_not_enter_the_queued_receipt_lane(self):
        actions = [("brain.weights", "assist", {"objective": "Inspect"}),
            ("brain.weights", "unlearn", {"target": "Example"}),
            ("brain.weights", "propose", {"objective": "Missing typed patch"}),
            ("source.self-modify", "propose", {"objective": "Regular synchronous evaluation", "candidateKind": "neural"}),
            ("source.self-modify", "propose", {"objective": "Source host edits", "candidateKind": "source", "practice": True}),
            ("source.self-modify", "propose", {"objective": "Mixed host edits", "candidateKind": "neural", "practice": True, "sourceEdits": []}),
            ("source.self-modify", "propose", {"objective": "Source Nap", "candidateKind": "source", "nap": True}),
            ("source.self-modify", "propose", {"objective": "Mixed host edits", "candidateKind": "neural", "nap": True, "sourceEdits": []}),
            ("source.self-modify", "propose", {"objective": "Mixed recipes", "candidateKind": "neural", "practice": True, "nap": True})]
        for tool_id, action, arguments in actions:
            with self.subTest(tool_id=tool_id, action=action, arguments=arguments):
                proposal = NativeActionEmissionLedger("turn").register({"kind": "evolve", "toolId": tool_id,
                    "action": action, "arguments": arguments}, step=0, phase="mid-generation")
                boundary = SelectedEffectBoundary(proposal)
                boundary.check(proposal)
                self.assertIsNone(boundary.awaiting)
                self.assertNotIn("bestWorkInlineResult", proposal)


if __name__ == "__main__": unittest.main()
