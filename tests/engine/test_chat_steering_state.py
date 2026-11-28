"""Pure completion/control fixtures; no brain/model is created or run."""
import sys
import threading
import unittest
from inspect import unwrap
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "engine")))
from omni_core.chat_steering import generation_completion, mark_interrupted_turn
from omni_core.brain import AdaptiveBrain
from worker import ChatSteeringState, RpcFault, Worker


class ChatSteeringTests(unittest.TestCase):
    def test_pre_neural_yield_does_not_construct_or_access_a_model(self):
        # An inert namespace intentionally has no decoder/parameters/memory.
        # The method body must yield before any neural work. The real entry
        # decorator separately authenticates a live finalization-source owner.
        owner = SimpleNamespace(brain_id="brain", completed_chat_turns=[],
            config=SimpleNamespace(max_seq_len=256, hardware_tier="personal"), _activity_now=lambda: None,
            _validated_chat_turn_id=AdaptiveBrain._validated_chat_turn_id)
        result = unwrap(AdaptiveBrain.chat)(owner, "original input", turn_id="old", steer_check=lambda: True)
        self.assertTrue(result["zeroTokenYield"])
        self.assertFalse(result["turnCommitted"])
        self.assertEqual(result["text"], "")
    def test_exact_emitted_prefix_has_no_trim_or_fabricated_ending(self):
        result = generation_completion([1, 2], lambda _ids: " actual prefix ", True)
        self.assertEqual({key: result[key] for key in ("text", "steered", "nativeStopped", "zeroTokenYield")},
            {"text": " actual prefix ", "steered": True, "nativeStopped": False, "zeroTokenYield": False})
        binding = result["publicTextBinding"]
        self.assertEqual((binding["normalization"], binding["removedPrefixUtf16"], binding["removedSuffixUtf16"]), ("identity", 0, 0))

    def test_private_candidate_and_empty_yield_never_manufacture_question_mark(self):
        self.assertEqual(generation_completion([1, 2], lambda _ids: "private answer", True, True)["text"], "")
        self.assertTrue(generation_completion([], lambda _ids: "", True)["zeroTokenYield"])

    def test_typed_disposition_preserves_exact_input_and_output(self):
        human, assistant, receipt = {"content": "original input"}, {"content": "actual prefix"}, {"turnId": "old"}
        mark_interrupted_turn(human, assistant, receipt)
        self.assertEqual(human["content"], "original input")
        self.assertEqual(assistant["content"], "actual prefix")
        self.assertEqual(receipt["generationEnd"], "steered")

    def test_native_stop_is_not_a_human_steer_and_has_no_fabricated_empty_answer(self):
        result = generation_completion([], lambda _ids: "", native_stopped=True)
        self.assertTrue(result["zeroTokenYield"])
        self.assertFalse(result["steered"])
        self.assertTrue(result["nativeStopped"])
        self.assertEqual(result["text"], "")

    def worker(self):
        worker = Worker.__new__(Worker)
        worker.worker_role = "neural"
        worker._steering_lock = threading.RLock()
        worker._chat_steering = {}
        worker._cooperative_cancel = threading.Event()
        worker._mcp_sampling_lock = threading.RLock()
        worker._mcp_sampling_records = {}
        return worker

    def steer(self, worker, **params):
        return worker.dispatch_control({"jsonrpc": "2.0", "id": "control", "method": "steer_chat",
            "params": {"brainId": "brain", "streamId": "old", "successorTurnId": "new", **params}})

    def test_control_can_reach_reserved_request_before_neural_dispatch_without_global_cancel(self):
        worker = self.worker()
        worker.reserve_chat_steering({"jsonrpc": "2.0", "id": "rpc-old", "method": "chat",
            "params": {"brainId": "brain", "streamId": "old"}})
        self.assertTrue(self.steer(worker)["result"]["warm"])
        worker._chat = lambda _params, _request, check: {"actualBoundaryStop": check()}
        result = worker.chat({"brainId": "brain", "streamId": "old"}, "rpc-old")
        self.assertTrue(result["actualBoundaryStop"])
        self.assertFalse(worker._cooperative_cancel.is_set())
        self.assertEqual(worker._chat_steering, {})

    def test_mismatched_ownership_does_not_interrupt_another_turn(self):
        worker = self.worker()
        session = ChatSteeringState("brain", "old")
        worker._chat_steering[("brain", "old")] = session
        for params in [{"brainId": "other"}, {"streamId": "other"}, {"successorTurnId": "old"}]:
            with self.assertRaises(RpcFault): self.steer(worker, **params)
        self.assertFalse(session.requested.is_set())

    def test_open_generation_steer_is_exact_and_cannot_be_overwritten(self):
        worker = self.worker()
        session = ChatSteeringState("brain", "old")
        worker._chat_steering[("brain", "old")] = session
        self.assertFalse(self.steer(worker, requireOpen=True)["result"]["requested"])
        self.assertFalse(session.requested.is_set())
        session.claimed = True
        session.generation_open = False
        self.assertFalse(self.steer(worker, requireOpen=True)["result"]["requested"])
        session.generation_open = True
        self.assertEqual(self.steer(worker, requireOpen=True)["result"]["successorTurnId"], "new")
        self.assertFalse(self.steer(worker, successorTurnId="other")["result"]["requested"])
        self.assertEqual(session.successor_id, "new")

    def test_zero_yield_worker_path_does_not_reload_or_invent_committed_response(self):
        worker = self.worker()
        brain = SimpleNamespace(brain_id="brain")
        worker._restore_committed_brain_after_failed_chat = lambda *_args, **_kwargs: self.fail("warm yield reloaded the brain")
        with self.assertRaises(RpcFault) as raised:
            worker._complete_chat_output_result({"steered": True, "zeroTokenYield": True, "turnCommitted": False},
                None, brain, "old", "a" * 64)
        self.assertEqual(raised.exception.code, -32801)
        self.assertTrue(raised.exception.data["zeroTokenYield"])
        self.assertEqual(raised.exception.data["turnId"], "old")
        self.assertFalse(worker._cooperative_cancel.is_set())


if __name__ == "__main__": unittest.main()
