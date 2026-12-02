"""Owned-source/receipt contract; no brain, model or training is constructed."""
from hashlib import sha256
import json
import tempfile
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from omni_core.brain import AdaptiveBrain
from omni_core.persistence import BoundedChecksumSource, tensor_checksum
import torch


class _ReceiptState:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class ActionResultReceipt(unittest.TestCase):
    def state(self, folder):
        state = _ReceiptState(engine_path=Path(folder), brain_id="fixture", metrics=lambda: {},
            config=SimpleNamespace(hardware_tier="workstation"),
            _sha256_identifier=AdaptiveBrain._sha256_identifier)
        calls, committed = [], {}
        def ingest(**request):
            calls.append(request)
            key = request["transaction_key"]
            duplicate = key in committed
            committed[key] = {"completionReceipt": {"transactionId": "c" * 64,
                "contentHash": request["expected_hash"], "sourceIdentity": "d" * 64}}
            return {"duplicate": duplicate, "source": committed[key], "metrics": {}}
        state.ingest = ingest
        return state, calls

    def test_lost_ack_reuses_exact_durable_ingestion_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            state, calls = self.state(directory)
            identity = "a" * 64
            path = Path(directory) / "action-result-learning" / "evidence" / (identity + ".jsonl")
            path.parent.mkdir(parents=True)
            path.write_text('{"actualOutput":"observed result"}\n', encoding="utf8")
            args = dict(evidence_id=identity, execution_id="12345678-1234-4234-8234-123456789abc",
                evidence_path=str(path), evidence_sha256="b" * 64,
                provenance={"format": "omni-completed-action-result-v1", "actionEventId": "event",
                    "toolId": "system.files", "action": "read", "completedAt": "2026-09-30T00:00:00Z"})
            first = AdaptiveBrain.learn_action_result(state, **args)
            retry = AdaptiveBrain.learn_action_result(state, **args)
            self.assertTrue(first["processed"] and first["committed"])
            self.assertTrue(retry["duplicate"] and retry["committed"])
            self.assertEqual(calls[0], calls[1])
            self.assertEqual(calls[0]["transaction_key"], identity)
            self.assertFalse(calls[0]["allow_replay"])
            self.assertEqual(calls[0]["kind"], "jsonl")

    def test_unowned_or_symlink_evidence_never_reaches_ingestion(self):
        with tempfile.TemporaryDirectory() as directory:
            state, calls = self.state(directory)
            args = dict(evidence_id="a" * 64, execution_id="12345678-1234-4234-8234-123456789abc",
                evidence_path=str(Path(directory) / "other.jsonl"), evidence_sha256="b" * 64,
                provenance={"format": "omni-completed-action-result-v1", "actionEventId": "event",
                    "toolId": "system.files", "action": "read", "completedAt": "now"})
            with self.assertRaises(ValueError):
                AdaptiveBrain.learn_action_result(state, **args)
            self.assertEqual(calls, [])

    def test_missing_neural_completion_is_not_a_successful_ack(self):
        with tempfile.TemporaryDirectory() as directory:
            state, _ = self.state(directory)
            identity = "a" * 64
            path = Path(directory) / "action-result-learning" / "evidence" / (identity + ".jsonl")
            path.parent.mkdir(parents=True); path.write_text("{}\n")
            state.ingest = lambda **_: {"source": {}}
            with self.assertRaises(RuntimeError):
                AdaptiveBrain.learn_action_result(state, identity,
                    "12345678-1234-4234-8234-123456789abc", str(path), "b" * 64,
                    {"format": "omni-completed-action-result-v1", "actionEventId": "event",
                     "toolId": "system.files", "action": "read", "completedAt": "now"})

    def test_fresh_tool_result_with_an_escaped_forgotten_span_never_starts_ingestion(self):
        from worker import RpcFault, Worker

        omitted = 'private note:\n"tulip"'
        fence = {"selected": [{"id": "old-message", "logicalId": "message:old-message", "sha256": "a" * 64,
            "turnId": "old-turn", "spans": [{"start": 6, "end": 6 + len(omitted),
                "textSha256": sha256(omitted.encode()).hexdigest()}]}]}
        with tempfile.TemporaryDirectory() as directory:
            state, calls = self.state(directory)

            def evidence(sequence, text):
                execution = f"12345678-1234-4234-8234-123456789ab{sequence}"
                evidence_id = sha256(f"fixture\0{execution}\0completed-action-result-v1".encode()).hexdigest()
                path = state.engine_path / "action-result-learning" / "evidence" / (evidence_id + ".jsonl")
                path.parent.mkdir(parents=True, exist_ok=True)
                provenance = {"format": "omni-completed-action-result-v1", "originBrainId": "fixture",
                    "actionEventId": f"new-action-{sequence}", "chatTurnId": f"new-turn-{sequence}",
                    "toolId": "system.files", "action": "read", "completedAt": "2026-09-30T00:00:00Z",
                    "executionState": "complete", "dispatchStarted": True}
                record = {**provenance, "evidenceId": evidence_id, "executionId": execution,
                    "startedAt": "2026-09-29T23:59:00Z", "arguments": {"path": "notes.json"},
                    "outputPresent": True, "output": {"entries": [{"body": "x" * 4096 + text + " (end)"}]}}
                raw = (json.dumps(record).replace(r"\n", r"\u000a") + "\n").encode()
                self.assertNotIn(omitted.encode(), raw)
                path.write_bytes(raw)
                return (evidence_id, execution, str(path), sha256(raw).hexdigest(), provenance)

            blocked = evidence("c", omitted)
            allowed = evidence("d", omitted.replace("tulip", "daisy"))
            with patch("omni_core.unlearning_fence.require_brain_source_fence", return_value=fence):
                with self.assertRaisesRegex(RuntimeError, "excluded.*span"):
                    AdaptiveBrain.learn_action_result(state, *blocked)
                self.assertEqual(calls, [])
                state.learn_action_result = MethodType(AdaptiveBrain.learn_action_result, state)
                worker = Worker()
                fields = ("evidenceId", "executionId", "evidencePath", "evidenceSha256", "provenance")
                try:
                    with (patch.object(worker, "_get", return_value=state),
                          patch.object(worker, "_restore_committed_brain_after_failed_chat") as recover):
                        with self.assertRaises(RpcFault) as excluded:
                            worker.learn_action_result({"brainId": state.brain_id, **dict(zip(fields, blocked))}, "blocked")
                        self.assertEqual(excluded.exception.code, -32062)
                        self.assertEqual(excluded.exception.data, {"automaticActionResultRefused": True,
                            "evidenceId": blocked[0], "reason": "excluded-span"})
                        with (patch("omni_core.unlearning_replay._MAX_TEXT_WINDOWS", 1),
                              self.assertRaises(RpcFault) as unverified):
                            worker.learn_action_result({"brainId": state.brain_id, **dict(zip(fields, allowed))}, "unverified")
                        self.assertEqual(unverified.exception.code, -32062)
                        self.assertEqual(unverified.exception.data, {"automaticActionResultRefused": True,
                            "evidenceId": allowed[0], "reason": "scan-unverified"})
                        recover.assert_not_called()
                        self.assertEqual(calls, [])
                finally:
                    worker.shutdown({}, None)
                self.assertTrue(AdaptiveBrain.learn_action_result(state, *allowed)["committed"])
            self.assertEqual([call["transaction_key"] for call in calls], [allowed[0]])

    def test_bounded_original_checksum_preserves_shape_and_bytes(self):
        original = torch.arange(15, dtype=torch.uint8).reshape(3, 5)
        source = BoundedChecksumSource(tuple(original.shape), original.dtype,
            lambda: iter((original.reshape(-1)[:4], original.reshape(-1)[4:11], original.reshape(-1)[11:])))
        self.assertEqual(tensor_checksum([original]), tensor_checksum([source]))
        incomplete = BoundedChecksumSource(tuple(original.shape), original.dtype,
            lambda: iter((original.reshape(-1)[:4],)))
        with self.assertRaises(ValueError):
            tensor_checksum([incomplete])


if __name__ == "__main__":
    unittest.main()
