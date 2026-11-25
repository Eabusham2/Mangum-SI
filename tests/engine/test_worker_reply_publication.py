"""Real Worker publication and wire; the reply producer is inert."""

from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from omni_core.brain import AdaptiveBrain
from omni_core.best_work_boundary import SelectedEffectBoundary, best_work_deferred_handoff_scope, best_work_deferred_protocol
from omni_core.chat_output_custody import _REQUEST_SLOT
from omni_core.chat_tool_observation import ChatToolObservationInbox
from omni_core.connected_execution import ConnectedExecutionSession
from omni_core.model import OmniDecoder
from omni_core.native_action_protocol import NativeActionEmissionLedger
from tests.engine.test_chat_tool_observation import observation
from omni_core.offload import GIB, MIB, ResourcePolicy, ResourceReading
from omni_core.shared_resource_ledger import SharedResourceLedger
from worker import ChatSteeringState, RpcFault, Worker


def selected_fork(turn="turn", *, operation="spawn"):
    args = {"objective": "Fixture"}
    if operation == "start": args.update(workers=2, bestWorkEnabled=False, organic=True)
    action = NativeActionEmissionLedger(turn).register({"kind": "agent", "toolId": "agent.fork", "action": operation,
        "arguments": args}, step=0, phase="pre-speech")
    return action, SelectedEffectBoundary(action)


class FailableWire(io.BytesIO):
    fail_next = False
    during_next_write = None

    def write(self, data):
        callback, self.during_next_write = self.during_next_write, None
        if callback is not None:
            callback()
        if self.fail_next:
            self.fail_next = False
            raise OSError("interrupted token write")
        return super().write(data)


class InertRoot:
    def __init__(self, **metadata):
        self.__dict__.update(metadata)


class ReplyFixture:
    params = {"brainId": "fixture", "input": "synthetic input", "streamId": "turn", "toolObservationWaitMs": 0}

    def __init__(self, root):
        self.ledger = SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _: True)
        reading = ResourceReading(16 * GIB, 12 * GIB, MIB, 128 * GIB, 64 * GIB)
        policy = ResourcePolicy(root, reading_provider=lambda: reading, shared_resource_owner_id="reply-fixture",
            shared_storage_pool_bytes=MIB, shared_ledger=self.ledger)
        engine = root / "engine"
        engine.mkdir()
        self.brain = InertRoot(brain_id="fixture", config=SimpleNamespace(hardware_tier="standard", max_seq_len=65536),
            current_context={"tokenCount": 0}, conversation=SimpleNamespace(summary=lambda: {}),
            engine_path=engine, resource_policy=policy)
        worker = self.worker = Worker.__new__(Worker)
        worker._get = lambda _params: self.brain
        worker.worker_role = "neural"
        worker.brains = {self.brain.brain_id: self.brain}
        worker._steering_lock = threading.RLock()
        worker._inline_lock = threading.RLock()
        worker._active_request_lock = threading.Lock()
        worker._inline_generations = {}
        worker._cooperative_cancel = threading.Event()
        worker.initialize_live_sensory()
        worker.initialize_exact_memory_context()
        worker._execution_store = lambda *_args, **_kwargs: SimpleNamespace(save=self.capture_save)
        worker._restore_committed_brain_after_failed_chat = self.forbid_reload

    @staticmethod
    def forbid_reload(*_args, **_kwargs):
        raise AssertionError("fixture must not reload or roll back a brain")

    def capture_save(self, _brain, _context, _cursor, *, phase, worker_state, journal, continuation):
        assert phase == "generation" and journal is None
        self.saved = worker_state
        return {"frontier": {"state": "inert fixture"}}

    def prepare(self, produce, *, resumed=False, suspend_probe=None):
        worker = self.worker
        self.saved = None
        self.session = ChatSteeringState("fixture", "turn", claimed=True, request_id="rpc")
        worker._chat_steering = {("fixture", "turn"): self.session}
        worker._active_request = ("resume_chat" if resumed else "chat", "rpc")
        def inert_reply(_prompt, *, stream_callback, suspend_callback, **kwargs):
            inbox = kwargs["tool_observation_provider"]
            produce(stream_callback, inbox, self.brain.__dict__[_REQUEST_SLOT], self.session)
            def suspend():
                return suspend_callback({"before_parameters": None}, None, {"phase": "generation"})
            if suspend_probe is not None:
                suspend_probe(suspend, inbox, self.session)
            return suspend()
        self.brain.chat = self.brain.resume_chat = inert_reply

    def run(self, wire, **kwargs):
        with redirect_stdout(SimpleNamespace(buffer=wire)):
            return self.worker._chat(self.params, "rpc", **kwargs)


class WorkerReplyPublicationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(AdaptiveBrain, "__init__", side_effect=AssertionError("brain construction forbidden")))
        stack.enter_context(patch.object(OmniDecoder, "__init__", side_effect=AssertionError("decoder construction forbidden")))
        self.fixture = ReplyFixture(Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-reply-wire-"))))

    def test_selected_spawn_proposal_waits_for_the_actual_suspended_checkpoint(self):
        self.assert_selected_fork_checkpoint("spawn", "bestWorkDeferredHandoff")

    def test_selected_start_proposal_waits_for_the_actual_suspended_checkpoint(self):
        self.assert_selected_fork_checkpoint("start", "bestWorkDeferredStart")

    def assert_selected_fork_checkpoint(self, operation, flag):
        fixture = self.fixture
        fixture.prepare(lambda *_: self.fail("unexpected placeholder generation"))
        fixture.params = {**fixture.params, flag: True}
        action, selected = selected_fork(operation=operation)
        action_id = action["actionId"]
        checkpoint = {"checkpointId": "c" * 32, "turnId": "turn", "phase": "selected-replay"}
        order = []
        def capture(_brain, _context, _cursor, *, phase, worker_state, journal, continuation):
            self.assertEqual(phase, "selected-replay")
            self.assertEqual(order, ["verified-proposal"])
            self.assertTrue(fixture.session.suspension_freezing)
            self.assertEqual(worker_state["inbox"]["awaiting"], [action_id])
            self.assertEqual(worker_state["inbox"]["expected"], {action_id: ["agent.fork", operation]})
            self.assertEqual(continuation["activity"]["bestWorkEffect"]["awaiting"], action_id)
            order.append("save")
            return {"frontier": checkpoint}
        fixture.capture_save = capture
        def produce(_prompt, *, stream_callback, suspend_callback, suspension_check, **kwargs):
            selected.check(action)
            self.assertTrue(action["bestWorkDeferredResult"])
            stream_callback("action", {"actionId": action_id, "action": action})
            order.append("verified-proposal")
            self.assertTrue(suspension_check())
            self.assertEqual(fixture.session.best_work_effect_handoff, action_id)
            with patch("omni_core.unlearning_fence.read_source_fence", return_value=None):
                premature = fixture.worker.dispatch_control({"jsonrpc": "2.0", "id": "premature", "method": "observe_chat_action", "params": {
                    "brainId": "fixture", "streamId": "turn", "settledWithoutResult": action_id}})
            self.assertEqual(premature["result"], {"settled": False})
            return suspend_callback({"before_parameters": None}, object(), {"phase": "selected-replay",
                "activity": {"bestWorkEffect": selected.state()}})
        fixture.brain.chat = produce
        wire = FailableWire()
        result = fixture.run(wire)
        self.assertEqual(order, ["verified-proposal", "save"])
        self.assertEqual(result["resume"], checkpoint)
        self.assertEqual(result["bestWorkEffectActionId"], action_id)
        self.assertTrue(result["suspended"])
        events = [json.loads(line)["params"] for line in wire.getvalue().splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "chat-action")
        self.assertEqual(events[0]["data"]["action"]["actionId"], action_id)

    def test_resume_retry_returns_same_held_handoff_without_restoring_or_republishing(self):
        self.assert_saved_fork_retry("spawn", "bestWorkDeferredHandoff", "bestWorkDeferredStart")

    def test_saved_start_requires_its_own_opt_in_and_does_not_republish(self):
        self.assert_saved_fork_retry("start", "bestWorkDeferredStart", "bestWorkDeferredHandoff")

    def assert_saved_fork_retry(self, operation, flag, other_flag):
        fixture = self.fixture
        action, selected = selected_fork(operation=operation)
        with best_work_deferred_handoff_scope(operation == "spawn", start_enabled=operation == "start"):
            selected.check(action)
        inbox = ChatToolObservationInbox("fixture", "turn", lambda _: True)
        inbox.register(action["actionId"], action)
        frontier = {"turnId": "turn", "inputSha256": "a" * 64, "checkpointId": "b" * 32}
        saved = {"status": "suspended", "frontier": frontier, "checkpointId": frontier["checkpointId"],
                 "worker": {"brainId": "fixture", "turnId": "turn", "actions": [action], "inbox": inbox.suspension_state()}}
        fixture.brain.completed_chat_turns = []
        store = SimpleNamespace(current=Mock(return_value=saved), restore=Mock(side_effect=AssertionError("decoder restore forbidden")))
        fixture.worker._execution_store = lambda *_args, **_kwargs: store
        fixture.worker._require_pending_idle_output_settled = lambda _params: None
        params = {"brainId": "fixture", "streamId": "turn", "checkpointId": frontier["checkpointId"]}
        with self.assertRaisesRegex(RpcFault, "still awaits"):
            fixture.worker.resume_chat(params, "resume")
        with self.assertRaisesRegex(RpcFault, "still awaits"):
            fixture.worker.resume_chat({**params, other_flag: True}, "resume")
        expected = {"brainId": "fixture", "turnId": "turn", "inputSha256": frontier["inputSha256"], "suspended": True,
            "turnCommitted": False, "resume": frontier, "bestWorkEffectActionId": action["actionId"]}
        for _ in range(2):
            self.assertEqual(fixture.worker.resume_chat({**params, flag: True}, "resume"), expected)
        self.assertEqual(fixture.worker.resume_chat({**params, flag: True,
            "pendingNoResultActions": ["f" * 32]}, "resume"), expected)
        store.restore.assert_not_called()

        def update(_checkpoint, worker_state):
            return {**saved, "worker": worker_state}
        store.update_worker = Mock(side_effect=update)
        action_id = action["actionId"]
        result = {"jobId": "fixture-job", "state": "queued"} if operation == "spawn" else {
            "jobId": "fixture-job", "state": "complete", "results": [{"text": "Actual fixture child reply"}]}
        leaf = observation(result, action_id=action_id, tool_id="agent.fork", action=operation)
        leaf["brainId"] = "fixture"
        fields = ("format", "brainId", "turnId", "neuralActionId", "actionEventId", "executionId",
            "toolId", "action", "completedAt", "payloadSha256")
        leaf["observationId"] = hashlib.sha256("\x00".join(leaf[key] for key in fields).encode()).hexdigest()
        for terminal, pending in (({"pendingObservations": [leaf]}, [leaf]),
                ({"pendingNoResultActions": [action_id]}, [])):
            with self.subTest(terminal=terminal):
                with self.assertRaisesRegex(AssertionError, "decoder restore forbidden"):
                    fixture.worker.resume_chat({**params, flag: True, **terminal}, "resume")
                retained = store.update_worker.call_args.args[1]["inbox"]
                self.assertEqual(retained["awaiting"], [])
                self.assertEqual(retained["pending"], pending)

    def test_native_start_selection_is_opt_in_and_rejects_nonbatch_operands(self):
        for overrides in ({"backend": "helper"}, {"backend": None}, {"channel": "reviewer"}, {"requestId": "other"},
                {"workers": True}, {"workers": 1.5}, {"workers": 0}, {"workers": 1 << 53}, {"bestWorkEnabled": "true"},
                {"objective": "\ufeff "}, {"objective": "\ud800"}):
            with self.subTest(overrides=overrides):
                action, _selected = selected_fork(operation="start")
                action["arguments"].update(overrides)
                self.assertIsNone(best_work_deferred_protocol(action))
        for spawn_opt_in, start_opt_in in ((False, False), (True, False), (False, True)):
            with best_work_deferred_handoff_scope(spawn_opt_in, start_enabled=start_opt_in):
                for operation, expected in (("spawn", spawn_opt_in), ("start", start_opt_in)):
                    action, selected = selected_fork(operation=operation)
                    selected.check(action)
                    self.assertIs(action.get("bestWorkDeferredResult", False), expected)

    def test_borrowed_spawn_keeps_native_cursor_and_only_publishes_root_selected_id_once(self):
        self.assert_borrowed_fork_checkpoint("spawn", "bestWorkDeferredHandoff", {"state": "queued", "forkId": "child"})

    def test_borrowed_start_keeps_native_cursor_until_root_batch_receipt(self):
        self.assert_borrowed_fork_checkpoint("start", "bestWorkDeferredStart", {
            "state": "complete", "jobId": "batch", "results": [{"text": "Result"}]})

    def assert_borrowed_fork_checkpoint(self, operation, flag, tool_result):
        fixture = self.fixture
        root = fixture.brain
        source = InertRoot(brain_id="borrowed", config=SimpleNamespace(hardware_tier="standard", max_seq_len=65536),
            resource_policy=root.resource_policy, current_context={"tokenCount": 0}, engine_path=root.engine_path,
            conversation=SimpleNamespace(summary=lambda: {}))
        execution = object.__new__(ConnectedExecutionSession)
        execution.root, execution.brain, execution.closed = root, source, False
        execution.entry = {"id": "e" * 64, "parentId": "borrowed", "originalTurnId": "birth-turn", "rootTurnId": "turn"}
        execution.original_turn_id, execution.root_turn_id = "birth-turn", "turn"
        execution.prior_action_ids, execution.new_actions, execution.source_actions = set(), set(), {}
        root._connected_execution_active = execution.entry["id"]
        action, selected = selected_fork("birth-turn", operation=operation)
        original_id, mapped_id = action["actionId"], execution.action_id(action["actionId"])
        sha = hashlib.sha256(fixture.params["input"].encode()).hexdigest()
        frontier = {"checkpointId": "c" * 32, "inputSha256": sha, "turnId": "birth-turn", "publishedTokens": 0}
        payload = {"context": {"clean": fixture.params["input"], "normalized_tools": []}}
        initial = ChatToolObservationInbox("borrowed", "birth-turn", lambda _: True)
        manifest = {"frontier": frontier, "minimumContextTokens": 0, "worker": {"brainId": "borrowed", "turnId": "birth-turn",
            "lastStreamSequence": 3, "publishedText": "", "actions": [], "inbox": initial.suspension_state(), "priorLedgerHead": None}}
        initial.close()
        snapshots = []
        def save(_context, _cursor, _continuation, state):
            snapshots.append(state)
            return {"brainId": "fixture", "turnId": "turn", "executionId": execution.entry["id"],
                "suspended": True, "turnCommitted": False, "inheritedNative": True, "publishedText": "",
                "resume": {**frontier, "turnId": "turn"}}
        execution.resuspend = save
        def call(wire, source_manifest, **params):
            fixture.prepare(lambda *_: self.fail("unrelated root decoder selected"), resumed=True)
            fixture.worker._active_request = ("resume_inherited_chat", "rpc")
            with redirect_stdout(SimpleNamespace(buffer=wire)):
                return fixture.worker._chat({**fixture.params, flag: True, **params}, "rpc",
                    resume_payload=payload, resume_manifest=source_manifest, execution_session=execution)
        def produce(_payload, *, stream_callback, suspend_callback, suspension_check, **_kwargs):
            selected.check(action)
            stream_callback("action", {"actionId": original_id, "action": action})
            self.assertTrue(suspension_check())
            self.assertEqual(fixture.session.best_work_effect_handoff, mapped_id)
            with patch("omni_core.unlearning_fence.read_source_fence", return_value=None):
                premature = fixture.worker.dispatch_control({"jsonrpc": "2.0", "id": "premature", "method": "observe_chat_action", "params": {
                    "brainId": "fixture", "streamId": "turn", "settledWithoutResult": mapped_id}})
            self.assertEqual(premature["result"], {"settled": False})
            return suspend_callback({"before_parameters": None}, object(), {"phase": "selected-replay",
                "activity": {"bestWorkEffect": selected.state()}})
        source.resume_chat = produce
        wire = FailableWire()
        held = call(wire, manifest)
        self.assertEqual(held["bestWorkEffectActionId"], mapped_id)
        self.assertEqual(held["resume"], {**frontier, "turnId": "turn"})
        self.assertEqual(snapshots[0]["inbox"]["awaiting"], [original_id])
        one = [json.loads(line)["params"] for line in wire.getvalue().splitlines()]
        self.assertEqual([(event["type"], event["brainId"], event["streamId"], event["actionId"]) for event in one],
            [("chat-action", "fixture", "turn", mapped_id)])

        source.resume_chat = lambda *_args, **_kwargs: self.fail("an unsettled held fork decoded again")
        saved = {**manifest, "worker": snapshots[0]}
        for params in ({}, {"pendingNoResultActions": [original_id]}):
            retry = FailableWire()
            self.assertEqual(call(retry, saved, **params), held)
            self.assertEqual(retry.getvalue(), b"")

        def continue_reply(_payload, *, tool_observation_provider, suspend_callback, **_kwargs):
            self.assertFalse(tool_observation_provider.awaiting)
            [terminal] = tool_observation_provider.drain()
            self.assertEqual((terminal["brainId"], terminal["turnId"], terminal["neuralActionId"]),
                ("borrowed", "birth-turn", original_id))
            self.assertEqual(json.loads(terminal["payloadJson"])["output"], tool_result)
            terminal.release()
            return suspend_callback({"before_parameters": None}, object(), {"phase": "selected-replay"})
        source.resume_chat = continue_reply
        receipt = observation(tool_result, action_id=mapped_id, tool_id="agent.fork", action=operation)
        receipt["brainId"] = "fixture"
        from omni_core.ultra_inherited_tool_timing import observation_identity
        receipt["observationId"] = observation_identity(receipt)
        final = FailableWire()
        self.assertNotIn("bestWorkEffectActionId", call(final, saved, pendingObservations=[receipt]))
        self.assertEqual(final.getvalue(), b"")

    def test_failed_write_keeps_old_frontier_until_next_success_and_saves_pending_text(self):
        wire = FailableWire()
        snapshots, frontiers, conversions = [], [], []
        prior = "A🙂" * 8192

        class SplitDelta:
            def __str__(self):
                conversions.append(True)
                return "local" if len(conversions) == 1 else "wire"

        def produce(stream, _inbox, scope, session):
            stream("token", {"delta": prior, "outputTokens": 1})
            frontiers.append(scope.publication_frontier())
            wire.during_next_write = lambda: snapshots.append(scope.publication_frontier())
            wire.fail_next = True
            with self.assertRaisesRegex(OSError, "interrupted token write"):
                stream("token", {"delta": SplitDelta(), "outputTokens": 2})
            self.assertEqual(scope.publication_frontier(), frontiers[0])
            session.self_wait_requested.set()
            stream("token", {"delta": "not delivered", "outputTokens": 2})
            session.self_wait_requested.clear()
            stream("cognition-progress", {"phase": "ponder", "passes": 1})
            frontiers.append(scope.publication_frontier())
            stream("token", {"delta": "", "outputTokens": 3})
            frontiers.append(scope.publication_frontier())

        self.fixture.prepare(produce)
        result = self.fixture.run(wire)
        self.assertTrue(result["suspended"])
        self.assertEqual(snapshots, [frontiers[0]])
        self.assertEqual(len(conversions), 2)
        self.assertEqual([(p["lastStreamSequence"], p["outputTokens"], p["publishedText"]) for p in frontiers],
            [(0, 1, prior), (1, 1, prior + "local"), (2, 3, prior + "local")])
        self.assertEqual(self.fixture.saved["publishedText"], prior + "local")
        self.assertEqual(self.fixture.saved["lastStreamSequence"], 2)
        events = [json.loads(line)["params"] for line in wire.getvalue().splitlines()]
        self.assertEqual([(e["type"], e["sequence"], e["data"].get("delta")) for e in events],
            [("chat-token", 0, prior), ("chat-cognition", 1, None), ("chat-token", 2, "")])
        self.assertNotIn(_REQUEST_SLOT, self.fixture.brain.__dict__)
        self.assertEqual(self.fixture.worker._live_sensory, {})
        self.assertEqual(self.fixture.worker._exact_memory_inboxes, {})

    def test_resumed_prefix_survives_new_tail_and_old_snapshot_remains_exact(self):
        prefix = "A🐈" * 8192
        initial = FailableWire()
        self.fixture.prepare(lambda stream, *_: stream("token", {"delta": prefix, "outputTokens": 19}))
        self.assertTrue(self.fixture.run(initial)["suspended"])
        saved = self.fixture.saved
        manifest = {"worker": saved, "minimumContextTokens": 0, "frontier": {"publishedTokens": 19}}
        payload = {"context": {"clean": ReplyFixture.params["input"], "normalized_tools": []}}
        observed = []

        def produce(stream, _inbox, scope, _session):
            observed.append(scope.publication_frontier())
            stream("token", {"delta": "", "outputTokens": 20})
            for count in range(21, 2069):
                stream("token", {"delta": "a", "outputTokens": count})
            observed.append(scope.publication_frontier())

        resumed = FailableWire()
        self.fixture.prepare(produce, resumed=True)
        result = self.fixture.run(resumed, resume_payload=payload, resume_manifest=manifest)
        self.assertTrue(result["suspended"])
        self.assertEqual((observed[0]["publishedText"], observed[0]["outputTokens"], observed[0]["lastStreamSequence"]),
            (prefix, 19, 0))
        self.assertEqual((observed[1]["publishedText"], observed[1]["outputTokens"], observed[1]["lastStreamSequence"]),
            (prefix + "a" * 2048, 2068, 2049))
        self.assertEqual(saved["publishedText"], prefix)
        self.assertEqual(self.fixture.saved["publishedText"], observed[1]["publishedText"])
        events = [json.loads(line)["params"] for line in resumed.getvalue().splitlines()]
        self.assertEqual([event["sequence"] for event in events], list(range(1, 2050)))
        self.assertEqual(events[0]["data"]["delta"], "")
        self.assertEqual("".join(event["data"]["delta"] for event in events), "a" * 2048)

    def test_snapshot_failure_does_not_freeze_the_original_request(self):
        wire = FailableWire()
        refused = MemoryError("observation snapshot refused allocation")

        def probe(suspend, inbox, session):
            def fail():
                self.assertTrue(session.suspension_freezing)
                self.assertFalse(self.fixture.worker._live_sensory_current(("fixture", "turn"), session, "rpc"))
                raise refused
            with patch.object(inbox, "suspension_state", fail), self.assertRaises(MemoryError) as failure:
                suspend()
            self.assertIs(failure.exception, refused)
            self.assertIsNone(self.fixture.saved)
            self.assertFalse(session.suspension_freezing)
            self.assertTrue(self.fixture.worker._live_sensory_current(("fixture", "turn"), session, "rpc"))

        self.fixture.prepare(lambda stream, *_: stream("token", {"delta": "kept", "outputTokens": 1}), suspend_probe=probe)
        self.assertTrue(self.fixture.run(wire)["suspended"])
        self.assertEqual(self.fixture.saved["publishedText"], "kept")
        self.assertEqual(self.fixture.saved["lastStreamSequence"], 0)
        self.assertEqual(len(wire.getvalue().splitlines()), 1)
