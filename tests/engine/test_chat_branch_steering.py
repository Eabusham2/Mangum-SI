"""Real reader control with an inert worker owner; no brain is constructed."""
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from omni_core.chat_branch_steering import begin_branch_steering, bind_branch_steering
from omni_core.chat_tool_observation import ChatToolObservationInbox
from stdio_request_admission import AdmittedRequest, RequestAllocationReceipt
from worker import ChatSteeringState, RpcFault, Worker
from worker_lifecycle import RootOwnedObservationInbox


class BestWorkSteerTests(unittest.TestCase):
    def setUp(self):
        self.worker = Worker.__new__(Worker)
        self.worker.worker_role = "neural"
        self.worker._steering_lock = threading.RLock()
        self.worker._cooperative_cancel = threading.Event()
        self.session = ChatSteeringState("brain", "turn", request_id="live-rpc", claimed=True)
        self.worker._chat_steering = {("brain", "turn"): self.session}
        self.worker._get = lambda *_args: self.fail("Best Work steer loaded a brain")

    def bound(self):
        return bind_branch_steering(self.session, self.worker._steering_lock,
            owner_check=lambda: self.worker._chat_steering.get(("brain", "turn")) is self.session)

    def send(self, *, receipt=None, **changes):
        request = {"jsonrpc": "2.0", "id": "steer-control", "method": "steer_best_work", "params": {
            "brainId": "brain", "streamId": "turn", "episodeId": "episode", "text": "focus", **changes}}
        if receipt is not None:
            request = AdmittedRequest(request, receipt)
        return self.worker.dispatch_control(request)["result"]

    def test_broadcasts_reach_late_branches_but_targeted_cues_do_not(self):
        with self.bound(), ThreadPoolExecutor(max_workers=1) as reader:
            episode = begin_branch_steering("episode")
            episode.add_branch(0)
            self.assertFalse(reader.submit(self.send, branchIndex=1).result()["accepted"])
            self.assertTrue(reader.submit(self.send).result()["accepted"])
            self.assertTrue(reader.submit(self.send, branchIndex=0, text="only zero").result()["accepted"])
            episode.add_branch(1)
            self.assertTrue(reader.submit(self.send, text="all again").result()["accepted"])
            self.assertEqual(episode.directions(0), ((1, "focus"), (2, "only zero"), (3, "all again")))
            self.assertEqual(episode.directions(1), ((1, "focus"), (3, "all again")))
            self.assertFalse(self.session.requested.is_set())
            self.assertFalse(self.worker._cooperative_cancel.is_set())
        self.assertIsNone(self.session.best_work_episode)
        self.assertFalse(self.send()["accepted"])

    def test_parent_agent_message_steers_the_actual_live_episode_and_a_late_branch(self):
        def send(**changes):
            return self.worker.dispatch_control({"jsonrpc": "2.0", "id": "agent-control", "method": "steer_agent_best_work", "params": {
                "brainId": "brain", "streamId": "turn", "text": "Agent says use the saved result", **changes}})["result"]
        with self.bound():
            self.assertFalse(send()["accepted"])
            episode = begin_branch_steering("engine-selected-episode")
            episode.add_branch(0)
            self.assertFalse(send(streamId="not-the-live-turn")["accepted"])
            self.assertTrue(send()["accepted"])
            episode.add_branch(1)
            for branch in (0, 1):
                self.assertEqual(episode.directions(branch), ((1, "Agent says use the saved result"),))
            with self.assertRaises(RpcFault): send(branchIndex=0)

    def test_seal_compares_the_last_observed_revision_and_releases_input(self):
        lease = Mock()
        receipt = RequestAllocationReceipt([lease])
        with self.bound():
            episode = begin_branch_steering("episode")
            episode.add_branch(0)
            empty = episode.revision
            self.assertTrue(self.send(receipt=receipt)["accepted"])
            receipt.release()
            lease.release.assert_not_called()
            self.assertFalse(episode.finish(expected_revision=empty))
            self.assertTrue(episode.finish(expected_revision=episode.revision))
            self.assertTrue(episode.finish())
            self.assertFalse(self.send()["accepted"])
            self.assertEqual(episode.directions(0), ((1, "focus"),))
            self.assertTrue(begin_branch_steering("second").add_branch(0))
            self.assertEqual(episode.directions(0), ())
            lease.release.assert_called_once()
        lease.release.assert_called_once()

    def test_wrong_episode_stale_turn_and_invalid_text_never_enqueue(self):
        with self.bound():
            episode = begin_branch_steering("episode")
            episode.add_branch(0)
            for changes in ({"brainId": "other"}, {"streamId": "other"}, {"episodeId": "next"}):
                self.assertFalse(self.send(**changes)["accepted"])
            for changes in ({"branchIndex": True}, {"branchIndex": 17}, {"extra": "field"},
                            {"text": ""}, {"text": "é" * 2049}, {"text": "\0"}, {"text": "\ud800"}):
                with self.assertRaises(RpcFault):
                    self.send(**changes)
            for event in (self.session.requested, self.session.suspension_requested,
                          self.session.self_wait_requested, self.worker._cooperative_cancel):
                event.set()
                self.assertFalse(self.send()["accepted"])
                event.clear()
            self.assertEqual(episode.directions(0), ())

    def test_live_reader_terminal_refusal_releases_only_its_bound_action(self):
        inbox = ChatToolObservationInbox("brain", "turn", lambda _bytes: True)
        action_id, other_id = "a" * 32, "b" * 32
        for identifier in (action_id, other_id):
            inbox.register(identifier, {"kind": "tool", "toolId": "system.files", "action": "read"})
        self.session.observation_inbox = inbox
        def send(**changes):
            return self.worker.dispatch_control({"jsonrpc": "2.0", "id": "settle", "method": "observe_chat_action", "params": {
                "brainId": "brain", "streamId": "turn", "settledWithoutResult": action_id, **changes}})["result"]
        with patch("omni_core.unlearning_fence.read_source_fence", return_value=None):
            self.assertFalse(send(streamId="other")["settled"])
            with self.assertRaises(RpcFault): send(observation={})
            self.assertTrue(send()["settled"])
            self.assertFalse(send()["settled"])
        self.assertEqual(inbox.awaiting, {other_id})
        self.assertEqual(inbox.drain(), [])

    def test_inherited_no_result_settlement_requires_the_exact_projected_action(self):
        inbox = ChatToolObservationInbox("source", "original", lambda _bytes: True)
        source_id, root_id = "a" * 32, "b" * 32
        action = {"actionId": source_id, "kind": "agent", "toolId": "agent.fork", "action": "start",
                  "bestWorkInlineResult": True, "arguments": {"backend": "helper"}}
        inbox.register(source_id, action)
        restored = ChatToolObservationInbox.from_suspension_state(inbox.suspension_state(), "source", "original", lambda _bytes: True)
        owned = RootOwnedObservationInbox(restored, SimpleNamespace(source_actions={root_id: action}))
        self.assertFalse(owned.settle_without_result(source_id))
        self.assertTrue(owned.settle_without_result(root_id))
        self.assertEqual(restored.awaiting, set())
        self.assertEqual(restored.drain(), [])


if __name__ == "__main__":
    unittest.main()
