"""Closed Stop delta and actual ledger-row semantics; no model or producer."""
from __future__ import annotations

import copy
import hashlib
import importlib
from pathlib import Path
import tempfile
import types
import unittest

import test_ultra_live_clock_checkpoint as fixture


M = importlib.import_module(fixture.PACKAGE + ".ultra_metadata_publication")
L = importlib.import_module(fixture.PACKAGE + ".conversation_ledger")
H = importlib.import_module(fixture.PACKAGE + ".ultra_metadata_history")


class MetadataPublicationCases(unittest.TestCase):
    def sample(self, prefix="seen prefix", conversation=None):
        brain_id, execution = "same-brain", "a" * 64
        pointer = {"format": "omni-ultra-state-pointer", "version": 1,
            "owner": "brain-ultra-complete:" + hashlib.sha256(brain_id.encode()).hexdigest(),
            "generation": "gen-" + "b" * 32, "revision": 3, "manifestSha256": "c" * 64}
        entry = {"id": execution, "rootTurnId": "root-turn", "parentId": "original-parent", "originalTurnId": "source-turn",
            "status": "suspended", "sourceBindingId": "d" * 64, "sourceCheckpointId": "e" * 32, "private": ["preserve"]}
        before = {"brain_id": brain_id, "config": {"gain": 1.0, "permissions": ["ask"]}, "updated_at": "old",
            "ultra_connected": {"original": "opaque fixture closure; not runtime proof"},
            "connected_executions": {"format": "fixture-only", "entries": [entry]},
            "conversation": conversation or {"format": L.NeuralConversationLedger.FORMAT, "formatVersion": 1,
                "totalEntries": 0, "messageCount": 0, "actionCount": 0, "traceCount": 0, "attentionEpoch": 0,
                "headSequence": 0, "headSha256": L.ZERO_HASH},
            "fresh_attention_boundary": {"epoch": 0}, "ultraLiveBoundary": {"old": "not reusable after Stop"}}
        message = None if not prefix else {"id": M._digest(["inherited-stopped-prefix-1", execution]), "role": "brain", "content": prefix,
            "created_at": "2026-10-29T00:00:00+00:00", "turn_id": entry["rootTurnId"], "attention_epoch": 0,
            "generation_end": "stopped", "inheritedNative": {"executionId": execution, "parentId": entry["parentId"], "originalTurnId": entry["originalTurnId"]}}
        result = {"brainId": brain_id, "turnId": entry["rootTurnId"], "executionId": execution, "text": prefix,
            "message": message, "stopped": True, "turnCommitted": False, "actions": [], "inheritedNative": True,
            "inputReceiptRetained": True, "learnedRuntimeResident": False, "idempotentCompletion": False}
        parent = {"format": "omni-ultra-complete-brain-state", "version": 1, "pointer": pointer, "metadataSha256": M._digest(before)}
        path = "engine/connected-executions/" + execution + "/result.json"
        receipt = M.make_metadata_publication(parent, execution, path, M._digest(result), brain_id=brain_id)
        after = copy.deepcopy(before)
        after["connected_executions"]["entries"][0].update(status="stopped", completion={"resultPath": path,
            "sha256": receipt["resultSha256"], "turnId": entry["rootTurnId"]})
        after.update(conversation=M.expected_conversation(before["conversation"], message), updated_at="2026-10-29T00:00:01+00:00")
        after.pop("ultraLiveBoundary"); after[M.FIELD] = receipt
        state = {"format": "fixture-only-host", "version": 2, "brainId": brain_id, "revision": 3,
            "activity": {"typed": (b"same binary state", 1.0, -0.0)}, "metadata": before}
        current = dict(state, metadata=after, revision=5)
        return state, current, receipt, result

    def test_exact_delta_preserves_host_bytes_config_and_original_authorship(self):
        previous, current, receipt, result = self.sample()
        self.assertTrue(M.validate_publication_delta(previous, current, receipt, result, prefix=result["text"]))
        for change in (lambda value: value["metadata"]["config"].update(gain=1),
                lambda value: value["metadata"]["config"]["permissions"].append("unrequested"),
                lambda value: value["activity"].update(typed=[b"same binary state", 1.0, -0.0]),
                lambda value: value["metadata"]["connected_executions"]["entries"][0].update(sourceBindingId="f" * 64)):
            value = copy.deepcopy(current); change(value)
            with self.assertRaises(ValueError): M.validate_publication_delta(previous, value, receipt, result, prefix=result["text"])

    def test_one_visible_prefix_expected_head_matches_actual_sqlite_chain(self):
        with tempfile.TemporaryDirectory(prefix="omni-stop-ledger-delta-") as directory:
            ledger = L.NeuralConversationLedger(Path(directory) / "conversation.sqlite3", "same-brain")
            try:
                ledger.append("message", ({"id": "actual-input", "role": "human", "content": "inert fixture input",
                    "created_at": "2026-10-28T23:00:00+00:00", "attention_epoch": 0},))
                previous, current, receipt, result = self.sample(conversation=ledger.summary())
                ledger.append("message", (result["message"],))
                self.assertEqual(ledger.integrity(), current["metadata"]["conversation"])
                self.assertTrue(M.validate_publication_delta(previous, current, receipt, result, prefix=result["text"]))
            finally: ledger.close()

    def test_empty_prefix_does_not_invent_history_or_turn_completion(self):
        previous, current, receipt, result = self.sample(prefix="")
        self.assertEqual(previous["metadata"]["conversation"], current["metadata"]["conversation"])
        self.assertIsNone(result["message"])
        self.assertTrue(M.validate_publication_delta(previous, current, receipt, result, prefix=""))
        result["turnCommitted"] = True
        with self.assertRaises(ValueError): M.validate_publication_delta(previous, current, receipt, result, prefix="")

    def test_wrong_owner_non_decreasing_revision_and_float_protocol_refuse(self):
        _previous, _current, receipt, _result = self.sample()
        with self.assertRaises(ValueError): M.validate_metadata_publication(receipt, brain_id="foreign", parent_revision=5)
        with self.assertRaises(ValueError): M.validate_metadata_publication(receipt, brain_id="same-brain", parent_revision=3)
        receipt["version"] = 1.0
        receipt["sha256"] = M._digest({key: value for key, value in receipt.items() if key != "sha256"})
        with self.assertRaises(ValueError): M.validate_metadata_publication(receipt, brain_id="same-brain", parent_revision=5)


class MetadataReadCustodyCases(unittest.TestCase):
    def test_method_aware_source_exit_failure_is_retained_beyond_the_loader_stack(self):
        calls = []
        store = types.SimpleNamespace(close=lambda: calls.append("store"))
        resources = types.SimpleNamespace(close=lambda: calls.append("resources"))
        custody = H.UltraMetadataReadCustody(store, resources)
        self.addCleanup(custody.close)
        guard = types.SimpleNamespace(close=lambda: calls.append("guard"))
        def failed_exit():
            custody.retain(guard, method="close")
            raise OSError("source exit acknowledgement lost")
        custody.scopes.callback(failed_exit)
        with self.assertRaisesRegex(RuntimeError, "retains pending cleanup") as failed:
            custody.close()
        self.assertIs(failed.exception.retirement_owner, custody)
        self.assertIsInstance(failed.exception.operation_error, OSError)
        self.assertIn(custody, H._READ_RETIREMENTS)
        self.assertEqual(calls, [])
        H.retry_metadata_read_retirements()
        self.assertEqual(calls, ["store", "guard", "resources"])
        self.assertTrue(custody.closed)
        self.assertNotIn(custody, H._READ_RETIREMENTS)

    def test_lease_release_lost_ack_retries_only_exact_retired_objects(self):
        calls, fail = [], [True]
        custody = H.UltraMetadataReadCustody(types.SimpleNamespace(close=lambda: calls.append("store")),
            types.SimpleNamespace(close=lambda: calls.append("resources")))
        self.addCleanup(custody.close)
        def release():
            calls.append("lease")
            if fail.pop() if fail else False: raise OSError("release acknowledgement lost")
        custody.retain(types.SimpleNamespace(release=release))
        with self.assertRaisesRegex(RuntimeError, "retains pending cleanup") as failed: custody.close()
        self.assertIs(failed.exception.retirement_owner, custody)
        self.assertFalse(failed.exception.committed)
        self.assertEqual(calls, ["store", "lease"])
        H.retry_metadata_read_retirements()
        self.assertEqual(calls, ["store", "lease", "lease", "resources"])
        self.assertTrue(custody.closed)


if __name__ == "__main__": unittest.main()
