"""Quiet-control/token protocol components, never a constructed/loaded brain.

The token owner is the existing scripted-logit host, with both brain and
decoder constructors forbidden. Tiny tensors and isolated quota/ledger DATA
exercise the actual loop; they are not neural capability/integration proof.
"""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import ast
import importlib
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core import chat_self_wait as quiet
from omni_core.best_work import run_best_work
from omni_core.best_work_chat import selected_replay_prefix_length
from omni_core.brain import AdaptiveBrain, ChatGenerationCancelled
from omni_core.chat_steering import generation_completion
from omni_core.chat_tool_observation import ChatToolObservationInbox
from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.native_action_protocol import NativeActionEmissionLedger
from worker import ChatSteeringState, RpcFault, Worker
from test_chat_no_reply_completion import saved_turn
from test_chat_tool_observation import observation
from test_best_work_chat_integration import Fixture as SearchFixture, Session as SearchSession, Tensor as TokenData
import test_unbounded_generation as response_fixture


Host = response_fixture.Host
native_quiet = importlib.import_module(response_fixture.PACKAGE + ".chat_self_wait")


class ChatSelfWaitTests(unittest.TestCase):
    setUp = response_fixture.UnboundedGenerationTests.setUp
    retire_history = staticmethod(response_fixture.UnboundedGenerationTests.retire_history)

    def owner(self):
        worker = Worker.__new__(Worker)
        worker.worker_role = "neural"
        worker._steering_lock = threading.RLock()
        worker._cooperative_cancel = threading.Event()
        session = ChatSteeringState("brain", "turn", claimed=True)
        worker._chat_steering = {("brain", "turn"): session}
        worker._get = lambda *_args: self.fail("quiet control loaded a brain")
        return worker, session

    def request(self, worker, **changes):
        return worker.dispatch_control({"jsonrpc": "2.0", "id": "quiet-control", "method": "chat_self_wait",
            "params": {"brainId": "brain", "turnId": "turn", "waitId": "wait-one", **changes}})["result"]

    @contextmanager
    def bound(self, worker, session):
        # The existing host deliberately imports under an isolated package so
        # its real Torch/owner components do not share other fixture metadata.
        with quiet.bind_chat_self_wait(session, worker._steering_lock, cancelled=worker._cooperative_cancel.is_set), \
                native_quiet.bind_chat_self_wait(session, worker._steering_lock, cancelled=worker._cooperative_cancel.is_set):
            yield

    def test_exact_active_reader_control_is_idempotent_not_stop_or_tool_output(self):
        worker, session = self.owner()
        expected = {"requested": True, "brainId": "brain", "turnId": "turn", "waitId": "wait-one"}
        self.assertEqual(self.request(worker), expected)
        self.assertEqual(self.request(worker), expected)
        self.assertFalse(self.request(worker, waitId="other-wait")["requested"])
        self.assertFalse(worker._cooperative_cancel.is_set())
        self.assertFalse(session.requested.is_set())
        self.assertFalse(session.suspension_requested.is_set())
        for changed in ({"turnId": "different"}, {"brainId": "different"}):
            self.assertFalse(self.request(worker, **changed)["requested"])
        with self.assertRaises(RpcFault):
            self.request(worker, output="self-wait")
        with self.assertRaises(RpcFault):
            self.request(worker, waitId="")

    def test_reserved_closed_suspending_and_cancelled_turns_cannot_ack(self):
        for field, value in (("claimed", False), ("generation_open", False), ("suspension_freezing", True)):
            worker, session = self.owner()
            setattr(session, field, value)
            self.assertFalse(self.request(worker)["requested"])
            self.assertFalse(session.self_wait_requested.is_set())
        for flag in ("requested", "suspension_requested"):
            worker, session = self.owner()
            getattr(session, flag).set()
            self.assertFalse(self.request(worker)["requested"])
        worker, session = self.owner()
        worker._cooperative_cancel.set()
        self.assertFalse(self.request(worker)["requested"])

    def test_late_natural_completion_reports_settling_without_forging_quiet_proof(self):
        worker, session = self.owner()
        session.generation_open = False
        result = self.request(worker)
        self.assertEqual(result, {"requested": False, "settling": True,
            "brainId": "brain", "turnId": "turn", "waitId": "wait-one"})
        self.assertFalse(session.self_wait_requested.is_set())
        self.assertEqual(session.self_wait_id, "")
        for flag in (session.requested, session.suspension_requested, worker._cooperative_cancel):
            flag.set()
            self.assertNotIn("settling", self.request(worker))
            flag.clear()
        self.assertNotIn("settling", self.request(worker, turnId="other"))

    def test_ack_is_fenced_after_last_publication_and_next_publication_is_refused(self):
        worker, session = self.owner()
        entered, acknowledged = threading.Event(), threading.Event()
        def control():
            entered.set()
            receipt = self.request(worker)
            acknowledged.set()
            return receipt
        with ThreadPoolExecutor(max_workers=1) as pool, self.bound(worker, session):
            with quiet.self_wait_publication() as publish:
                self.assertTrue(publish)
                future = pool.submit(control)
                self.assertTrue(entered.wait(1))
                self.assertFalse(acknowledged.is_set())
            self.assertTrue(future.result(timeout=1)["requested"])
            with quiet.self_wait_publication() as publish:
                self.assertFalse(publish)
        self.assertIsNone(quiet.current_self_wait_id())

    def test_inbox_wakes_immediately_and_payload_cannot_request_quiet(self):
        worker, session = self.owner()
        entered = threading.Event()
        inbox = ChatToolObservationInbox("brain", "turn", lambda _size: True, wait_seconds=30,
            service_pending=entered.set)
        inbox.self_wait_requested = session.self_wait_requested.is_set
        session.observation_inbox = inbox
        inbox.register("a" * 32, {"kind": "tool", "toolId": "web.search", "action": "search"})
        self.assertTrue(inbox.offer(observation({"selfWaitId": "forged", "requested": True}))["accepted"])
        self.assertFalse(session.self_wait_requested.is_set())
        received = inbox.drain()
        for value in received: value.release()
        inbox.awaiting.add("a" * 32)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(inbox.wait_pending)
            self.assertTrue(entered.wait(1))
            self.assertTrue(self.request(worker)["requested"])
            self.assertEqual(future.result(timeout=1), [])
        self.assertFalse(inbox.closed)
        inbox.close()

    def test_loop_quiets_before_forward_without_fabricating_eos_or_text(self):
        worker, session = self.owner()
        self.request(worker)
        host, emitted = Host(self.pager), []
        with self.bound(worker, session):
            generated, entropies = host.generate(self.prompt, use_cache=False,
                token_callback=lambda value, *_args: emitted.extend(value.reshape(-1).tolist()))
        self.assertTrue(torch.equal(generated, self.prompt))
        self.assertEqual((host.calls, emitted, entropies), (0, [], []))
        self.assertEqual(host.last_generation_stop_reason, "self-wait")

    def test_loop_preserves_exact_published_prefix_and_stops_next_forward(self):
        worker, session = self.owner()
        host, emitted = Host(self.pager), []
        def publish(value, *_args):
            emitted.extend(value.reshape(-1).tolist())
            self.request(worker)
        with self.bound(worker, session):
            generated, entropies = host.generate(self.prompt, use_cache=False, token_callback=publish)
        self.assertEqual(host.calls, 1)
        self.assertEqual(generated[0, self.prompt.shape[1]:].tolist(), emitted)
        self.assertEqual(len(entropies), 1)
        self.assertEqual(host.last_generation_stop_reason, "self-wait")

    def test_quiet_arriving_during_forward_cannot_publish_sample_or_action(self):
        worker, session = self.owner()
        host, emitted, actions = Host(self.pager), [], []
        forward = host._isolated_generation_logits
        def compute(*args):
            result = forward(*args)
            self.request(worker)
            return result
        host._isolated_generation_logits = compute
        with self.bound(worker, session):
            generated, entropies = host.generate(self.prompt, use_cache=False,
                token_callback=lambda *_args: emitted.append(True),
                activity_callback=lambda *_args: actions.append(True))
        self.assertTrue(torch.equal(generated, self.prompt))
        self.assertEqual((host.calls, emitted, actions, entropies), (1, [], [], []))

    def test_quiet_inside_utf8_retains_only_already_emitted_complete_scalars(self):
        worker, session = self.owner()
        host, emitted = Host(self.pager, byte_ids=[ord("A") + 3, 0xE4 + 3, 0xB8 + 3]), []
        forward = host._isolated_generation_logits
        def compute(*args):
            result = forward(*args)
            if host.calls == 3: self.request(worker)
            return result
        host._isolated_generation_logits = compute
        with self.bound(worker, session):
            generated, entropies = host.generate(self.prompt, use_cache=False,
                token_callback=lambda value, *_args: emitted.extend(value.reshape(-1).tolist()))
        self.assertEqual(generated[0, self.prompt.shape[1]:].tolist(), [ord("A") + 3])
        self.assertEqual(emitted, [ord("A") + 3])
        self.assertEqual(len(entropies), 1)

    def test_natural_eos_wait_quiets_without_appending_a_hidden_eos(self):
        worker, session = self.owner()
        host, emitted = Host(self.pager, eos_after=0), []
        def condition(*_args): return {}
        def wait(*_args):
            self.request(worker)
            return {}
        condition.wait_for_evidence = wait
        with self.bound(worker, session):
            generated, entropies = host.generate(self.prompt, use_cache=False, conditioning_callback=condition,
                token_callback=lambda *_args: emitted.append(True))
        self.assertTrue(torch.equal(generated, self.prompt))
        self.assertEqual((emitted, entropies), ([], []))
        self.assertEqual(host.last_generation_stop_reason, "self-wait")

    def test_quiet_completion_is_normal_preserves_spaces_and_empty_is_no_reply(self):
        for text in (" real prefix ", " \n", ""):
            result = generation_completion([] if not text else [7], lambda _ids: text, self_wait=True)
            self.assertEqual(result["text"], text)
            self.assertFalse(result["zeroTokenYield"])
            self.assertFalse(result["steered"])
            self.assertFalse(result["nativeStopped"])
            self.assertEqual(result.get("noReply", False), not text)
        ordinary = generation_completion([7], lambda _ids: " real prefix ")
        self.assertEqual(ordinary["text"], "real prefix")

    def test_common_finisher_closes_gate_and_retains_only_really_published_actions(self):
        worker, session = self.owner()
        session.published_action_ids.add("published")
        self.request(worker)
        tree = ast.parse((Path(__file__).resolve().parents[2] / "engine/omni_core/brain.py").read_text())
        method = next(node for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == "AdaptiveBrain"
            for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_finish_chat_continuation")
        statements = method.body[1:next(index for index, node in enumerate(method.body)
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "native_session"
                for target in node.targets))]
        scope = {"finish_chat_self_wait": quiet.finish_chat_self_wait,
            "self_wait_superseding_control": quiet.self_wait_superseding_control,
            "ChatGenerationCancelled": ChatGenerationCancelled,
            "self": SimpleNamespace(decoder=SimpleNamespace()),
            "context": {"proposed_actions": [{"actionId": "published"}, {"actionId": "private"}]}}
        with self.bound(worker, session):
            exec(compile(ast.Module(body=statements, type_ignores=[]), "actual-quiet-finisher-boundary", "exec"), scope)
        self.assertFalse(session.generation_open)
        self.assertFalse(self.request(worker)["requested"])
        self.assertEqual(scope["self"].decoder.last_generation_self_wait_id, "wait-one")
        self.assertEqual(scope["context"]["proposed_actions"], [{"actionId": "published"}])

    def test_later_explicit_user_controls_supersede_completion_but_never_reopen_publication(self):
        for control in ("steered", "cancelled", "suspended"):
            with self.subTest(control=control):
                worker, session = self.owner()
                self.request(worker)
                flag = (session.requested if control == "steered" else session.suspension_requested
                    if control == "suspended" else worker._cooperative_cancel)
                flag.set()
                with self.bound(worker, session):
                    self.assertFalse(quiet.self_wait_requested())
                    self.assertEqual(quiet.self_wait_superseding_control(), control)
                    with quiet.self_wait_publication() as publish:
                        self.assertFalse(publish)
                    self.assertIsNone(quiet.finish_chat_self_wait())
                    self.assertEqual(quiet.current_self_wait_id(), "wait-one")

    def test_quiet_ack_then_user_steer_or_stop_has_the_original_decoder_disposition(self):
        for control in ("steered", "cancelled"):
            with self.subTest(control=control):
                worker, session = self.owner()
                self.request(worker)
                (session.requested if control == "steered" else worker._cooperative_cancel).set()
                host, emitted = Host(self.pager), []
                with self.bound(worker, session):
                    generated, entropies = host.generate(self.prompt, use_cache=False,
                        steer_check=session.requested.is_set, cancelled=worker._cooperative_cancel.is_set,
                        token_callback=lambda *_args: emitted.append(True))
                self.assertEqual(host.last_generation_stop_reason, control)
                self.assertTrue(torch.equal(generated, self.prompt))
                self.assertEqual((host.calls, emitted, entropies), (0, [], []))
                self.assertIsNone(getattr(host, "last_generation_self_wait_id", None))

    def test_quiet_ack_then_user_suspend_uses_the_original_generation_cursor(self):
        worker, session = self.owner()
        self.request(worker)
        session.suspension_requested.set()
        host, emitted = Host(self.pager), []
        with self.bound(worker, session), self.assertRaises(response_fixture.cursor_module.NativeGenerationSuspended) as paused:
            host.generate(self.prompt, use_cache=False, suspension_check=session.suspension_requested.is_set,
                token_callback=lambda *_args: emitted.append(True))
        try:
            self.assertTrue(torch.equal(paused.exception.cursor.generated, self.prompt))
            self.assertEqual((host.calls, emitted), (0, []))
            self.assertIsNone(host.last_generation_self_wait_id)
        finally:
            paused.exception.cursor.close()

    def test_stop_arriving_in_eos_wait_cannot_be_relabelled_by_the_quiet_fence(self):
        worker, session = self.owner()
        host = Host(self.pager, eos_after=0)
        def condition(*_args): return {}
        def wait(*_args):
            self.request(worker)
            worker._cooperative_cancel.set()
            return {}
        condition.wait_for_evidence = wait
        with self.bound(worker, session):
            generated, entropies = host.generate(self.prompt, use_cache=False, conditioning_callback=condition)
        self.assertEqual(host.last_generation_stop_reason, "cancelled")
        self.assertTrue(torch.equal(generated, self.prompt))
        self.assertEqual(entropies, [])

    def test_late_steer_and_stop_win_before_any_common_finisher_or_quiet_proof(self):
        for control in ("steered", "cancelled"):
            worker, session = self.owner()
            self.request(worker)
            (session.requested if control == "steered" else worker._cooperative_cancel).set()
            decoder = SimpleNamespace(last_generation_stop_reason="self-wait", last_generation_self_wait_id="wait-one")
            calls = []
            brain = SimpleNamespace(decoder=decoder, _finish_chat_continuation=lambda context, **_options:
                calls.append(context) or {"reason": decoder.last_generation_stop_reason})
            context = {"proposed_actions": []}
            with self.bound(worker, session):
                if control == "cancelled":
                    with self.assertRaises(ChatGenerationCancelled): quiet.finalize_self_wait_chat(brain, context)
                    self.assertEqual(calls, [])
                else:
                    result = quiet.finalize_self_wait_chat(brain, context)
                    self.assertEqual(result["reason"], "steered")
                    self.assertIsNone(decoder.last_generation_self_wait_id)

    def test_actual_common_finisher_entry_does_not_overwrite_later_steer_or_stop(self):
        tree = ast.parse((Path(__file__).resolve().parents[2] / "engine/omni_core/brain.py").read_text())
        method = next(node for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == "AdaptiveBrain"
            for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_finish_chat_continuation")
        statements = method.body[1:next(index for index, node in enumerate(method.body)
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "native_session"
                for target in node.targets))]
        code = compile(ast.Module(body=statements, type_ignores=[]), "actual-finisher-explicit-control-entry", "exec")
        for control in ("steered", "cancelled"):
            worker, session = self.owner()
            self.request(worker)
            (session.requested if control == "steered" else worker._cooperative_cancel).set()
            decoder = SimpleNamespace(last_generation_stop_reason="self-wait", last_generation_self_wait_id="wait-one")
            scope = {"self": SimpleNamespace(decoder=decoder), "context": {"proposed_actions": []},
                "self_wait_superseding_control": quiet.self_wait_superseding_control,
                "finish_chat_self_wait": quiet.finish_chat_self_wait, "ChatGenerationCancelled": ChatGenerationCancelled}
            with self.bound(worker, session):
                if control == "cancelled":
                    with self.assertRaises(ChatGenerationCancelled): exec(code, scope)
                else:
                    exec(code, scope)
                    self.assertEqual(decoder.last_generation_stop_reason, "steered")
                    self.assertIsNone(decoder.last_generation_self_wait_id)

    def test_actual_ponder_boundary_checks_explicit_controls_before_quiet(self):
        tree = ast.parse((Path(__file__).resolve().parents[2] / "engine/omni_core/brain.py").read_text())
        method = next(node for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == "AdaptiveBrain"
            for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_native_pre_speech_ponder")
        boundary = next(node for node in method.body if isinstance(node, ast.FunctionDef) and node.name == "boundary")
        code = compile(ast.Module(body=[boundary], type_ignores=[]), "actual-ponder-explicit-control-boundary", "exec")
        for control in ("steered", "cancelled", "suspended"):
            worker, session = self.owner()
            self.request(worker)
            (session.requested if control == "steered" else session.suspension_requested
                if control == "suspended" else worker._cooperative_cancel).set()
            scope = {"cancel_check": worker._cooperative_cancel.is_set,
                "steer_check": session.requested.is_set, "suspension_check": session.suspension_requested.is_set,
                "self_wait_requested": quiet.self_wait_requested, "ChatGenerationCancelled": ChatGenerationCancelled}
            exec(code, scope)
            with self.bound(worker, session):
                if control == "cancelled":
                    with self.assertRaises(ChatGenerationCancelled): scope["boundary"]()
                else:
                    self.assertEqual(scope["boundary"](), control)

    def test_late_suspend_uses_existing_pending_finalization_source_without_committing_a_receipt(self):
        worker, session = self.owner()
        self.request(worker)
        session.suspension_requested.set()
        trained, captured, saved = [], [], []
        cursor = SimpleNamespace(continuation=lambda: {"phase": "reply-finalization"},
            close=lambda: captured.append("closed"))
        brain = SimpleNamespace(decoder=SimpleNamespace(train=trained.append),
            _finish_chat_continuation=lambda *_args, **_kwargs: self.fail("suspended frontier was committed"))
        context = {"proposed_actions": [], "decoder_training_before_generation": True}
        def capture(owner, actual, **options):
            captured.append((owner, actual, options))
            return cursor
        def suspend(actual, original_cursor, continuation):
            saved.append((actual, original_cursor, continuation))
            return {"suspended": True, "turnCommitted": False}
        with self.bound(worker, session), patch("omni_core.chat_finalization.capture_chat_finalization_cursor", side_effect=capture):
            result = quiet.finalize_self_wait_chat(brain, context, suspend_callback=suspend, published_tokens=0)
        self.assertEqual(result, {"suspended": True, "turnCommitted": False})
        self.assertIs(captured[0][0], brain)
        self.assertIs(captured[0][1], context)
        self.assertIs(saved[0][1], cursor)
        self.assertEqual(captured[-1], "closed")
        self.assertEqual(trained, [True])
        self.assertNotIn("message", result)
        self.assertFalse(session.generation_open)

    def test_private_best_work_quiet_joins_and_releases_without_selecting_private_text(self):
        worker, session = self.owner()
        closed, released = [], []
        class Branch:
            done = False
            mean_log_probability = -.2
            def advance(inner):
                self.request(worker)
                return {"step": 0, "entropy": .1}
            def close(inner): closed.append(inner)
        def start(_spec): return Branch(), {}, lambda: released.append(True)
        with self.bound(worker, session):
            result = run_best_work(seed=7, ordinary_temperature=.65, normalized_entropy=.5, exploration_budget=4,
                start=start, finish=lambda *_args: self.fail("private text was materialized"),
                cancelled=lambda: False, steered=lambda: False, quiet_wait=quiet.self_wait_requested)
        self.assertEqual(result["interrupted"], "self-wait")
        self.assertIsNone(result["selection"])
        self.assertEqual(result["candidates"], [])
        self.assertEqual(len(closed), len(released))
        self.assertGreater(len(closed), 0)

    def test_selected_replay_requires_authenticated_equal_quiet_prefix(self):
        worker, session = self.owner()
        decoder = SimpleNamespace(last_generation_stop_reason="self-wait")
        prompt, selected, replayed = torch.tensor([[1, 2]]), torch.tensor([[1, 2, 8, 9]]), torch.tensor([[1, 2, 8]])
        with self.assertRaises(ValueError):
            selected_replay_prefix_length(decoder, prompt, replayed, selected, token_budget=None)
        self.request(worker)
        with self.bound(worker, session):
            end = selected_replay_prefix_length(decoder, prompt, replayed, selected, token_budget=None)
            self.assertEqual(end, 3)
            self.assertTrue(torch.equal(replayed[:, :end], selected[:, :end]))
            changed = torch.tensor([[1, 2, 7]])
            self.assertFalse(torch.equal(changed[:, :end], selected[:, :end]))
            with self.assertRaises(ValueError):
                selected_replay_prefix_length(decoder, prompt, selected, replayed, token_budget=None)

    def test_actual_search_coordinator_quiet_never_releases_private_candidate_text(self):
        worker, session = self.owner()
        fixture, frames = SearchFixture(), []
        self.request(worker)
        fixture.scope["run_best_work"] = lambda **_options: {"interrupted": "self-wait", "candidates": [],
            "selection": None, "admittedBranches": 0}
        with self.bound(worker, session):
            context = fixture.call(stream_callback=lambda *event: frames.append(event))
        self.assertIs(context["generated"], context["prompt_ids"])
        self.assertEqual((context["entropies"], frames, fixture.dispatched), ([], [], []))
        self.assertEqual(fixture.brain.decoder.last_generation_stop_reason, "self-wait")
        self.assertFalse(context["private_generation_steered"])

    def test_actual_selected_replay_accepts_only_the_equal_shortened_visible_prefix(self):
        worker, session = self.owner()
        class LongerPrivate(SearchSession):
            def __init__(inner, *args, **options):
                super().__init__(*args, **options)
                inner.result = TokenData([1, 2, 3, 4, 7, 8]), [.2, .2]
        fixture = SearchFixture()
        fixture.scope["CooperativeNativeGeneration"] = LongerPrivate
        def replay(_prompt, **_options):
            self.request(worker)
            fixture.brain.decoder.last_generation_stop_reason = "self-wait"
            return TokenData([1, 2, 3, 4, 7]), [.2]
        fixture.brain.decoder.generate = replay
        with self.bound(worker, session):
            context = fixture.call(stream_callback=lambda *_args: None)
        self.assertEqual(context["generated"].values, [1, 2, 3, 4, 7])
        self.assertEqual(fixture.brain.decoder.last_generation_stop_reason, "self-wait")

    def test_ponder_children_after_ack_are_not_registered_or_emitted(self):
        worker, session = self.owner()
        ledger, frames = NativeActionEmissionLedger("turn"), []
        parent = ledger.register({"kind": "ponder", "arguments": {"organic": True}}, step=0, phase="pre-speech")
        with self.bound(worker, session), ledger.ponder_episode(parent, lambda kind, value: frames.append((kind, value))) as episode:
            self.request(worker)
            child = episode.select({"kind": "tool", "toolId": "web.search", "action": "search", "arguments": {}},
                step=0, phase="pre-speech")
            self.assertIsNone(child)
            episode.finish({"completed": False, "stop_reason": "self-wait", "passes": 0, "elapsed_ms": 0.})
        self.assertEqual([kind for kind, _value in frames], ["ponder-episode", "ponder-episode"])
        self.assertEqual(len(ledger.actions), 1)

    def test_saved_receipt_survives_metadata_only_reopen_and_rejects_forged_wait_id(self):
        human, assistant, trace, receipt = saved_turn()
        assistant["self_wait_id"] = trace["self_wait_id"] = receipt["selfWaitId"] = "wait-one"
        trace["generation_decoder_stop_reason"] = "self-wait"
        self.assertTrue(quiet.validate_self_wait_turn(assistant, trace, receipt))
        self.assertEqual(AdaptiveBrain._validated_completed_chat_turns([receipt]), [receipt])
        with tempfile.TemporaryDirectory(prefix="omni-quiet-receipt-data-") as folder:
            root = Path(folder)
            engine = root / "engine"
            engine.mkdir()
            ledger = NeuralConversationLedger(engine / "conversation.sqlite3", "brain")
            ledger.append("message", [human, assistant]); ledger.append("trace", [trace]); ledger.close()
            (engine / "brain.json").write_text(json.dumps({"brain_id": "brain", "messages": [], "traces": [],
                "completed_chat_turns": [receipt], "counters": {"inference_count": 1}}))
            worker, _session = self.owner()
            worker._storage = lambda *_args: root
            result = worker.chat_receipt({"brainId": "brain", "turnId": "turn", "inputSha256": receipt["inputSha256"]}, "lookup")
            self.assertEqual(result["selfWaitId"], "wait-one")
            self.assertEqual(result["brainMessage"]["self_wait_id"], "wait-one")
            self.assertEqual(result["trace"]["self_wait_id"], "wait-one")
        for field, value in (("selfWaitId", "changed"), ("generationEnd", "native-stop")):
            with self.assertRaises(ValueError):
                quiet.validate_self_wait_turn(assistant, trace, {**receipt, field: value})


if __name__ == "__main__":
    unittest.main()
