"""Actual canonical Worker entry over a tiny selected Store source.

Six explicit parameter markers/legacy pointers are NOT a Complete model.
No full constructors, generation, finisher body, learning, CAS or body grant.
The real Store/private receipt/read window and Worker dispatch are exercised.
"""
from contextlib import contextmanager
import threading
import unittest
from unittest.mock import patch

import torch
import test_chat_finalization_sources as fixture
import worker as W

C, Q, R, O = fixture.C, fixture.Q, fixture.R, fixture.O


class WorkerRestoredFinalizationEntryCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.FinalizationSourcesCases(
            methodName="test_selected_store_issues_authenticated_source_and_reuses_same_window_without_rebaseline")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.case.stack.enter_context(patch.object(W.Worker, "__init__", side_effect=AssertionError("full Worker constructor forbidden")))
        store, selected = self.case.saved_source()
        self.manifest, self.payload, self.reader = self.case.restore(store, selected)
        self.brain, self.policy = self.case.brain, self.case.policy
        self.cursor = self.payload["cursor"]
        self.original = self.cursor.restore_origin_record()
        self.source_reader = self.cursor.verified_source_reader()
        self.source_owner = self.source_reader.scope
        self.worker = object.__new__(W.Worker)
        self.worker.worker_role, self.worker.brains = "neural", {self.brain.brain_id: self.brain}
        self.worker._active_request_lock, self.worker._active_request = threading.RLock(), ("resume_chat", "restored-worker-rpc")
        self.worker._steering_lock, self.worker._cooperative_cancel = threading.RLock(), threading.Event()
        self.steering = W.ChatSteeringState(self.brain.brain_id, self.original["turnId"], request_id="restored-worker-rpc", claimed=True)
        self.worker._chat_steering = {(self.brain.brain_id, self.original["turnId"]): self.steering}
        self.events = []
        self.worker.notify = lambda *args, **kwargs: self.events.append((args, kwargs))
        self.params = {"brainId": self.brain.brain_id, "storagePath": str(self.brain.storage_path),
            "checkpointId": self.manifest["checkpointId"], "streamId": self.original["turnId"],
            "toolSchemas": [], "pendingObservations": []}
        for name in ("_get", "_restore_committed_brain_after_failed_chat", "bind_exact_memory_context", "bind_live_sensory"):
            self.case.stack.enter_context(patch.object(self.worker, name, side_effect=AssertionError("sampling/source reload preamble forbidden"), create=True))
        self.case.stack.enter_context(patch.object(self.brain.decoder, "generate", side_effect=AssertionError("no generation"), create=True))
        self.case.stack.enter_context(patch.object(R.FinalizationSourceReader, "for_request", side_effect=AssertionError("no second source window")))

    def enter(self, params=None):
        return self.worker._chat(self.params if params is None else params, "restored-worker-rpc",
            resume_payload=self.payload, resume_manifest=self.manifest)

    def intact(self):
        self.assertEqual(self.cursor.restore_origin_record(), self.original)
        self.assertIs(self.cursor.verified_source_reader(), self.source_reader)
        self.assertIs(self.source_reader.scope, self.source_owner)
        self.assertFalse(self.cursor._closed); self.assertFalse(self.payload["context"]["before_parameters"].closed)
        self.assertTrue(torch.equal(self.cursor.generated, torch.tensor([[1, 100, 68, 69]])))

    def test_actual_worker_early_entry_preserves_old_origin_and_borrows_reader_before_real_predecode_refusal(self):
        reserve = self.policy.reserve_ram
        calls = []
        def deny(size, purpose, *args, **kwargs):
            calls.append(purpose)
            if purpose == "ordinary full-output predecode materialization":
                raise O.NeuralStateResourcePause("controlled same-finisher output pressure", {"paused": True})
            return reserve(size, purpose, *args, **kwargs)
        with patch.object(self.policy, "reserve_ram", deny), self.assertRaises(W.RpcFault) as failed:
            self.enter()
        self.assertEqual(failed.exception.code, -32021)
        self.assertTrue(failed.exception.data["chatFinalizationPending"])
        self.assertTrue(failed.exception.data["sourcePreserved"]); self.assertFalse(failed.exception.data["committed"])
        self.assertEqual(failed.exception.data["originalRequestId"], "original-request")
        self.assertEqual(failed.exception.data["originalMethod"], "chat")
        scope = Q.chat_output_finalization_origin(self.brain)
        self.assertEqual((scope.transport_request_id, scope.transport_method), ("restored-worker-rpc", "resume_chat"))
        self.assertEqual(scope.publication_frontier(), self.original)
        self.assertIs(scope.source_reader, self.source_reader); self.assertIs(scope.permit.finalization_cursor, self.cursor)
        self.assertIsNone(scope.permit.lease); self.assertIsNone(scope.result); self.assertEqual(self.events, [])
        self.assertEqual(calls, ["ordinary full-output predecode materialization"])
        self.intact()

    def test_overrides_new_observations_and_copied_manifest_refuse_before_any_source_admission(self):
        original_config = dict(vars(self.brain.config))
        new_observations = [{"observationId": "not-ingested"}]
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("no quota for rejected transport")):
            for change in ({"onlineLearning": True}, {"config": {"onlineLearning": True}}, {"input": "different"},
                    {"pendingObservations": new_observations}):
                with self.subTest(change=next(iter(change))), self.assertRaises(ValueError): self.enter({**self.params, **change})
                self.assertNotIn(Q._REQUEST_SLOT, self.brain.__dict__)
                self.assertEqual(dict(vars(self.brain.config)), original_config); self.intact()
            with self.assertRaises(ValueError):
                self.worker._chat(self.params, "restored-worker-rpc", resume_payload=self.payload, resume_manifest=dict(self.manifest))
        self.assertEqual(new_observations, [{"observationId": "not-ingested"}])
        self.assertEqual(self.events, []); self.intact()

    def test_ram_origin_preamble_callback_cannot_edit_raw_source_or_force_a_rebaseline(self):
        transaction, attempts = self.policy.shared_ledger._transaction, []
        @contextmanager
        def mutate():
            attempts.append(True)
            self.cursor.generated.data.add_(1)
            with transaction() as database: yield database
        with patch.object(self.policy.shared_ledger, "_transaction", mutate), \
                patch.object(W, "native_activity_call", side_effect=AssertionError("preamble refusal cannot reach finisher")), \
                self.assertRaises(W.RpcFault) as failed:
            self.enter()
        self.assertEqual(failed.exception.code, -32021)
        self.assertTrue(failed.exception.data["sourcePreserved"]); self.assertFalse(failed.exception.data["committed"])
        self.assertEqual(attempts, [True]); self.assertEqual(self.events, [])
        scope = Q.chat_output_finalization_origin(self.brain)
        self.assertIs(scope.source_reader, self.source_reader); self.assertIs(scope.permit.finalization_cursor, self.cursor)
        self.assertIsNone(scope.permit.lease); self.intact()


if __name__ == "__main__": unittest.main()
