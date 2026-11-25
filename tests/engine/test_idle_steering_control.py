"""Closed flags-only ownership; no neural imports/brain/worker construction."""
import importlib
from pathlib import Path
import sys
import threading
import types
import unittest


PACKAGE = "_omni_idle_steering_control_contract"
if PACKAGE not in sys.modules:
    namespace = types.ModuleType(PACKAGE)
    namespace.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
    sys.modules[PACKAGE] = namespace
I = importlib.import_module(PACKAGE + ".idle_steering")


class IdleSteeringControlCases(unittest.TestCase):
    def setUp(self):
        self.brain = types.SimpleNamespace(brain_id="actual-loaded-id")
        self.worker = types.SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            _active_request=("idle_cycle", "actual-request"))
        self.control = {"format": "omni-idle-speech-steer", "version": 1, "brainId": self.brain.brain_id,
            "controlId": "a" * 32, "successorTurnId": "actual-successor", "inputSha256": "b" * 64,
            "target": {"kind": "active-request", "requestId": "actual-request"}}

    def test_ack_latches_exact_current_request_without_claiming_commit_and_is_idempotent(self):
        with I.idle_request(self.worker, self.brain, "actual-request") as request:
            ack = I.offer_idle_steer(self.worker, self.control)
            self.assertEqual(ack, I.offer_idle_steer(self.worker, self.control))
            self.assertEqual(ack["status"], "requested")
            self.assertNotIn("committed", ack)
            self.assertTrue(request.requested())
            with self.assertRaisesRegex(ValueError, "another successor"):
                I.offer_idle_steer(self.worker, dict(self.control, successorTurnId="other-successor"))
        with self.assertRaises(I.IdleSpeechOwnerUnavailable): I.offer_idle_steer(self.worker, self.control)

    def test_imported_busy_record_is_not_an_actual_control_owner(self):
        self.worker.__dict__[I.SLOT] = {"active": True, "requestId": "actual-request"}
        with self.assertRaises(I.IdleSpeechOwnerUnavailable): I.offer_idle_steer(self.worker, self.control)

    def test_closed_identity_and_boolean_version_are_not_coerced(self):
        for value in (dict(self.control, version=True), dict(self.control, committed=True),
                dict(self.control, inputSha256="wrong"), dict(self.control, target={"kind": "active-request", "requestId": "other"})):
            with I.idle_request(self.worker, self.brain, "actual-request"):
                with self.assertRaises(ValueError): I.offer_idle_steer(self.worker, value)

    def test_changed_loaded_owner_or_retired_request_cannot_receive_a_direction(self):
        with I.idle_request(self.worker, self.brain, "actual-request"):
            self.worker.brains[self.brain.brain_id] = types.SimpleNamespace(brain_id=self.brain.brain_id)
            with self.assertRaises(I.IdleSpeechOwnerUnavailable): I.offer_idle_steer(self.worker, self.control)

    def test_control_thread_only_sets_flags_and_neural_probe_requires_original_thread(self):
        result = []
        with I.idle_request(self.worker, self.brain, "actual-request") as request:
            def offer():
                result.append(I.offer_idle_steer(self.worker, self.control))
                try: request.requested()
                except I.IdleSpeechOwnerUnavailable: result.append("wrong-neural-thread")
            thread = threading.Thread(target=offer); thread.start(); thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result[0]["status"], "requested")
            self.assertEqual(result[1], "wrong-neural-thread")
            self.assertTrue(request.requested())

    def test_caller_or_raw_change_cannot_redirect_a_latched_successor(self):
        with I.idle_request(self.worker, self.brain, "actual-request") as request:
            I.offer_idle_steer(self.worker, self.control)
            self.control["target"]["requestId"] = "changed-caller-copy"
            self.assertTrue(request.requested())
            request._control["target"]["requestId"] = "changed-live-record"
            with self.assertRaisesRegex(ValueError, "changed after admission"): request.requested()

