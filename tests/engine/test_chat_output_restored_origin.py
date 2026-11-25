"""Store-issued Worker borrow only; no new generation or full constructor.

Real codec/Store/private receipt/source-reader and ResourcePolicy are used.
Parent/compatibility/baseline-import endpoints are deliberately inert. This
does NOT establish Complete-parent, Main cold-origin, CAS or app delivery.
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import torch
import test_chat_finalization_cursor as F


P = F.P
O = importlib.import_module(P + ".chat_output_custody")
C = importlib.import_module(P + ".chat_finalization")
E = importlib.import_module(P + ".execution_checkpoint")
CODEC = importlib.import_module(P + ".execution_state_codec")
D = importlib.import_module(P + ".parameter_diagnostics")
READ = importlib.import_module(P + ".chat_finalization_tensor_reader")


class RestoredOutputOriginCases(unittest.TestCase):
    def setUp(self):
        self.fixture = F.ActualFinalizationRetryCases(
            methodName="test_actual_same_finisher_retains_generated_context_on_predecode_pressure_and_retries_without_neural_draw")
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)

    def restored(self):
        brain, context, _generated, _owner = self.fixture.case.fixture(initial_generation=False)
        context["generated"] = torch.cat((context["prompt_ids"], torch.tensor([[68, 69]])), dim=1)
        context["generation_tokens"], context["entropies"] = 2, [.5, .5]
        brain.working_attention_pager = None
        worker = SimpleNamespace(worker_role="neural", brains={brain.brain_id: brain},
            _active_request_lock=threading.RLock(), _active_request=("chat", "historical-raw-request"))
        original = O.issue_chat_output_request(worker, brain, "historical-raw-request",
            turn_id=context["turn_id"], input_sha256=context["input_sha256"])
        original.note_publication(7, "", 0)
        original.prepare_source_reader()
        cursor = C.capture_chat_finalization_cursor(brain, context)
        continuation = cursor.continuation()
        publication = cursor.restore_origin_record()
        brain._owned_activity_clock().pause()
        store = E.ExecutionCheckpointStore(brain.engine_path, brain.brain_id, policy=brain.resource_policy)
        directory = store._root(create=True) / ("e" * 32); directory.mkdir()
        writer = CODEC.ExecutionStateWriter(directory, policy=brain.resource_policy)
        encoded = writer.encode({"context": {name: value for name, value in context.items() if name != "before_parameters"},
            "cursor": cursor, "continuation": continuation,
            "privateRngOwner": self.fixture.body.CHECKPOINT.private_rng_marker(brain.brain_id),
            "activityClock": brain._owned_activity_clock().snapshot()})
        manifest = {"brainId": brain.brain_id, "checkpointId": "e" * 32, "version": 3,
            "format": store.format, "status": "suspended", "bindingId": "c" * 64, "backend": str(brain.device),
            "phase": C.PHASE, "files": writer.files, "payload": encoded,
            "frontier": {"phase": C.FRONTIER, "turnId": cursor.turn_id, "inputSha256": cursor.input_sha256,
                "sampledTokens": 2, "publishedTokens": 0, "lastStreamSequence": 7},
            "presentation": {"input": context["clean"], "publishedText": ""},
            "journal": {"manifestSha256": "d" * 64}}
        copied_data = C.NativeChatFinalizationCursor.from_record(cursor.record())
        self.addCleanup(copied_data.close)
        cursor.close(); original.leave()
        prepared = brain._parameter_copy(); self.addCleanup(prepared.close)
        with patch.object(store, "current", return_value=manifest), \
                patch.object(store, "require_supported_frontier", return_value=manifest), \
                patch.object(E, "binding_for", return_value=manifest["bindingId"]), \
                patch.object(D.ParameterDeltaJournal, "from_resume_state", return_value=prepared), \
                patch.object(brain.tokenizer, "decode", side_effect=AssertionError("no prefix decode")):
            _manifest, payload, reader = store.restore(brain, manifest["checkpointId"])
        self.addCleanup(reader.close)
        restored = payload["cursor"]; self.addCleanup(restored.close)
        return worker, brain, restored, copied_data, publication

    def test_verified_stored_window_is_borrowed_without_quota_or_rebaseline_and_old_origin_stays_exact(self):
        worker, brain, cursor, copied_data, publication = self.restored()
        original_reader, source_owner = cursor.verified_source_reader(), cursor._source_owner
        worker._active_request = ("resume_chat", "new-transport-request")
        with self.assertRaisesRegex(ValueError, "verified"):
            O.issue_restored_chat_output_request(worker, brain, "new-transport-request", cursor=copied_data)
        self.assertNotIn(O._REQUEST_SLOT, brain.__dict__)
        with patch.object(READ.FinalizationSourceReader, "for_request", side_effect=AssertionError("no replacement byte window")), \
                patch.object(brain.resource_policy, "reserve_ram", side_effect=AssertionError("issuer must not allocate")), \
                patch.object(brain.decoder, "generate", side_effect=AssertionError("no new generation")):
            scope = O.issue_restored_chat_output_request(worker, brain, "new-transport-request", cursor=cursor)
            self.assertIs(scope.prepare_source_reader(), original_reader)
        self.assertIs(original_reader.scope, source_owner)
        self.assertIs(cursor.origin, scope)
        self.assertIs(scope.permit.finalization_cursor, cursor)
        self.assertIsNone(scope.permit.lease)
        self.assertEqual(scope.publication_frontier(), publication)
        self.assertEqual((scope.request_id, scope.method), ("historical-raw-request", "chat"))
        self.assertEqual((scope.transport_request_id, scope.transport_method), ("new-transport-request", "resume_chat"))
        with patch.object(original_reader, "close", side_effect=AssertionError("RPC unwind cannot retire stored cursor")):
            scope.leave()
        self.assertTrue(scope.active)
        with self.assertRaises(O.ChatOutputMaterializationPending) as caught:
            O.require_no_pending_chat_output(brain)
        self.assertEqual(caught.exception.data["originalRequestId"], "historical-raw-request")
        self.assertEqual(caught.exception.data["originalMethod"], "chat")
        self.assertIs(cursor.verified_source_reader(), original_reader)
        cursor.close()  # Known explicit fixture retirement, not a host receipt.
        scope.permit.active = False
        scope.permit, scope.pressure = None, False
        scope.leave()
        self.assertFalse(scope.active)


if __name__ == "__main__": unittest.main()
