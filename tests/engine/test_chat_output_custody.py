"""Actual tensor/policy/SQLite admission with inert request/turn hosts.

No Brain/Decoder construction, sampled generation, finalizer/save, real OS
pressure or delivery claim. These are the predecode ownership controls only.
"""
from contextlib import ExitStack
import importlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import torch
from test_unbounded_generation import PACKAGE, offload, ledger_module, model, brain_module

output = importlib.import_module(PACKAGE + ".chat_output_custody")
continuation = importlib.import_module(PACKAGE + ".chat_continuation")


class ChatOutputMaterializationCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        self.stack.enter_context(patch.object(model.OmniDecoder, "__init__", side_effect=AssertionError("decoder construction forbidden")))
        self.stack.enter_context(patch.object(brain_module.AdaptiveBrain, "__init__", side_effect=AssertionError("brain construction forbidden")))
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-chat-output-"))).resolve()
        reading = offload.ResourceReading(32 * offload.GIB, 31 * offload.GIB, offload.MIB, 128 * offload.GIB, 100 * offload.GIB)
        self.ledger = ledger_module.SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = offload.ResourcePolicy(root, reading_provider=lambda: reading,
            shared_resource_owner_id="chat-fixture", shared_storage_pool_bytes=offload.MIB, shared_ledger=self.ledger)
        self.path = root / "chat-fixture" / "engine"; self.path.mkdir(parents=True)
        self.brain = types.SimpleNamespace(brain_id="chat-fixture", resource_policy=self.policy, engine_path=self.path)
        self.worker = types.SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            _active_request=("chat", "actual-raw-rpc"), _active_request_lock=threading.Lock())
        self.generated = torch.tensor([[1, 260, 68, 69, 70, 71, 72]], dtype=torch.long)
        self.prompt = self.generated[:, :2].clone()
        self.input_sha = hashlib.sha256(b"human input").hexdigest()
        self.context = continuation.final_context({"generated": self.generated, "prompt_ids": self.prompt,
            "input_sha256": self.input_sha, "turn_id": "logical-turn"})
        self.scope = output.issue_chat_output_request(self.worker, self.brain, "actual-raw-rpc", turn_id="logical-turn", input_sha256=self.input_sha)

    def completed(self, text=" exact\n \U0001f30d\t"):
        conversation_module = importlib.import_module(PACKAGE + ".conversation_ledger")
        persistence = importlib.import_module(PACKAGE + ".persistence")
        ledger = conversation_module.NeuralConversationLedger(self.path / "conversation.sqlite3", self.brain.brain_id)
        self.addCleanup(ledger.connection.close)
        human = {"id": "human-id", "role": "human", "content": "human input", "turn_id": "logical-turn", "created_at": "2026-10-29T01:00:00Z"}
        message = {"id": "brain-id", "role": "brain", "content": text, "turn_id": "logical-turn", "created_at": "2026-10-29T01:00:01Z"}
        trace = {"id": "trace-id", "turn_id": "logical-turn", "input_sha256": self.input_sha,
            "parameter_checksum_after": "b" * 64, "created_at": "2026-10-29T01:00:02Z"}
        receipt = {"format": "omni-completed-chat-turn", "formatVersion": 1, "turnId": "logical-turn", "inputSha256": self.input_sha,
            "humanMessageId": human["id"], "brainMessageId": message["id"], "traceId": trace["id"], "inferenceCount": 1,
            "parameterChecksumAfter": "b" * 64, "committedAt": "2026-10-29T01:00:03Z"}
        ledger.append("message", (human, message)); ledger.append("trace", (trace,))
        persistence.atomic_write_json(self.path / "brain.json", {"brain_id": self.brain.brain_id,
            "conversation": ledger.summary(), "completed_chat_turns": [receipt]})
        result = {"brainId": self.brain.brain_id, "turnCommitted": True, "text": text, "response": text, "content": text,
            "humanMessage": human, "message": message, "trace": trace, "turnReceipt": receipt,
            "metrics": {"float": 1.0}, "runtimeCard": {"fixture": True},
            "actions": [{"actionId": "c" * 32, "arguments": {"operand": "do not lose unexecuted original intent"}}]}
        with output.chat_output_materialization(self.brain, self.context) as permit: permit.materialized(result)
        return result, ledger

    def params(self, target, receipt=False):
        return {**target, "format": "omni-chat-result-delivery-receipt" if receipt else target["format"], "storagePath": str(self.path.parent)}

    def test_predecode_pressure_retains_same_tensor_context_and_policy_then_retries_without_neural_work(self):
        reserve = self.policy.reserve_ram
        def deny(size, purpose):
            if purpose == "ordinary full-output predecode materialization":
                raise offload.NeuralStateResourcePause("injected output pressure", {"fixture": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", deny):
            with self.assertRaises(output.ChatOutputMaterializationPending) as failed:
                with output.chat_output_materialization(self.brain, self.context):
                    self.fail("decode/body work must not begin before admission")
        permit = failed.exception.permit
        self.assertIs(permit.context, self.context); self.assertIs(permit.context["generated"], self.generated)
        self.assertIs(self.scope.permit, permit); self.assertIs(failed.exception.retirement_owner, self.scope)
        self.assertFalse(failed.exception.data["committed"]); self.assertNotIn("delivery", failed.exception.data)
        self.assertEqual(self.scope.request_id, "actual-raw-rpc"); self.assertEqual(self.scope.turn_id, "logical-turn")
        with self.assertRaises(output.ChatOutputMaterializationPending): output.require_no_pending_chat_output(self.brain)
        with output.chat_output_materialization(self.brain, self.context) as retried:
            self.assertIs(retried, permit)
            result = {"brainId": self.brain.brain_id, "turnCommitted": True, "text": "exact\n "}
            retried.materialized(result)
        self.assertIs(self.scope.result, result); self.assertTrue(permit.allocated)
        with self.ledger._transaction() as database:
            rows = database.execute("SELECT state,bytes FROM leases WHERE kind='ram'").fetchall()
        self.assertTrue(any(state == "allocated" and size == permit.bytes for state, size in rows))
        self.scope.leave(); self.assertTrue(self.scope.active)
        self.assertNotIn(output._FINALIZATION_SLOT, self.brain.__dict__)

    def test_generation_mutation_during_actual_reservation_is_not_labeled_source_preserved_pressure(self):
        reserve = self.policy.reserve_ram
        def mutate(size, purpose):
            lease = reserve(size, purpose)
            if purpose == "ordinary full-output predecode materialization": self.generated.add_(1)
            return lease
        with patch.object(self.policy, "reserve_ram", mutate):
            with self.assertRaisesRegex(ValueError, "generated/context/policy") as failed:
                with output.chat_output_materialization(self.brain, self.context): self.fail("changed source cannot decode")
        self.assertNotIsInstance(failed.exception, output.ChatOutputMaterializationPending)
        self.assertIsNotNone(self.scope.permit.lease)
        self.scope.permit.lease.release()  # Exact pre-allocation fixture token only.

    def test_forged_scope_or_extra_context_cannot_issue_a_materialization_permit(self):
        with self.assertRaisesRegex(ValueError, "actual Worker invocation"):
            output.ChatOutputRequest({}, self.worker, self.brain, "actual-raw-rpc", turn_id="logical-turn", input_sha256="a" * 64)
        with self.assertRaisesRegex(ValueError, "issued source"):
            output.ChatOutputMaterializationPermit({}, self.brain, self.context)
        with self.assertRaisesRegex(ValueError, "closed finalization context"):
            with output.chat_output_materialization(self.brain, {**self.context, "allowed": True}): self.fail("unissued source")

    def test_changed_prompt_or_input_is_rejected_before_retry_allocates_another_token(self):
        reserve = self.policy.reserve_ram
        def deny(size, purpose):
            if purpose == "ordinary full-output predecode materialization":
                raise offload.NeuralStateResourcePause("injected output pressure", {"fixture": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", deny):
            with self.assertRaises(output.ChatOutputMaterializationPending):
                with output.chat_output_materialization(self.brain, self.context): self.fail("denied")
        self.context["input_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "generated/context/policy"):
            with output.chat_output_materialization(self.brain, self.context): self.fail("changed input")
        self.assertIsNone(self.scope.permit.lease)

    def test_direct_library_nested_finisher_borrows_one_actual_admission_without_a_worker_scope(self):
        self.scope.leave()
        reserve, calls = self.policy.reserve_ram, []
        def count(size, purpose):
            if purpose == "ordinary full-output predecode materialization": calls.append((size, purpose))
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", count):
            with output.chat_output_materialization(self.brain, self.context) as outer:
                with output.chat_output_materialization(self.brain, self.context) as inner:
                    self.assertIs(inner, outer); self.assertEqual(inner.borrows, 2)
                    inner.materialized({"brainId": self.brain.brain_id, "turnCommitted": True, "text": "same result"})
                self.assertEqual(outer.borrows, 1)
        self.assertEqual(len(calls), 1)
        self.assertNotIn(output._MATERIALIZATION_SLOT, self.brain.__dict__)

    def test_exact_committed_body_uses_native_root_chain_and_survives_later_result_mutation_until_host_receipt(self):
        result, _ledger = self.completed()
        owner = output.issue_chat_output_result(self.scope, result)
        original = owner.body
        self.assertEqual(json.loads(original)["message"]["content"], " exact\n \U0001f30d\t")
        self.assertEqual(json.loads(original)["actions"], result["actions"])
        self.assertIn(b'"float":1.0', original)
        result["text"] = "later mutation"; result["metrics"]["float"] = 9.0
        with output.chat_output_wire_source({"id": "actual-raw-rpc", "result": result}) as source:
            self.assertIs(source.body, original)
            self.assertEqual(source.body_raw_sha256, hashlib.sha256(original).hexdigest())
            with self.assertRaisesRegex(ValueError, "still-borrowed"):
                owner.retire()
        self.assertTrue(owner.active)
        received = output.acknowledge_chat_output(self.brain, self.params(owner.target, True))
        self.assertTrue(received["retired"]); self.assertFalse(owner.active); self.assertFalse(self.scope.active)
        self.assertEqual(output.acknowledge_chat_output(self.brain, self.params(owner.target, True)), received)
        self.assertNotIn(output._DELIVERY_SLOT, self.brain.__dict__)

    def test_body_quota_refusal_retains_exact_original_result_and_resumes_only_materialization(self):
        result, _ledger = self.completed()
        reserve, attempts = self.policy.reserve_ram, []
        def deny(size, purpose):
            attempts.append(purpose)
            if purpose == "ordinary committed output immutable full result":
                raise offload.NeuralStateResourcePause("actual output body refusal", {"fixture": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", deny):
            with self.assertRaises(output.ChatOutputSourcePending) as failed:
                output.issue_chat_output_result(self.scope, result)
        self.assertEqual(failed.exception.data["stage"], "result-materialization")
        self.assertEqual(failed.exception.data["resumeId"], self.scope.resume_id)
        self.assertNotIn("delivery", failed.exception.data); self.assertIs(self.scope.result, result)
        params = {"format": "omni-chat-output-resume", "version": 1, "brainId": self.brain.brain_id, "storagePath": str(self.path.parent),
            "originalRequestId": self.scope.request_id, "originalMethod": self.scope.method, "turnId": self.scope.turn_id,
            "inputSha256": self.input_sha, "executionId": None, "resumeId": self.scope.resume_id}
        self.assertIs(output.resume_chat_output(self.worker, self.brain, params, "new-resume-wire"), result)
        self.assertNotIn("ordinary full-output predecode materialization", attempts)
        with self.assertRaisesRegex(ValueError, "another RPC"):
            with output.chat_output_wire_source({"id": "actual-raw-rpc", "result": result}): pass
        with output.chat_output_wire_source({"id": "new-resume-wire", "result": result}) as source:
            self.assertEqual(source.target["originalRequestId"], "actual-raw-rpc")
        output.acknowledge_chat_output(self.brain, self.params(self.scope.custodian.target, True))

    def test_raw_sql_payload_digest_edit_cannot_mint_a_self_consistent_result_under_the_old_head(self):
        result, ledger = self.completed()
        result["message"]["content"] = result["text"] = result["response"] = result["content"] = "forged"
        ledger.connection.execute("UPDATE entries SET payload_sha256=? WHERE entry_key='message:brain-id'",
            (hashlib.sha256(output._canonical(result["message"])).hexdigest(),)); ledger.connection.commit()
        with self.assertRaisesRegex(ValueError, "anchored"):
            output.issue_chat_output_result(self.scope, result)
        self.assertIsNone(self.scope.custodian.target); self.assertTrue(self.scope.retirement_required)

    def test_result_mutation_in_body_quota_callback_is_not_advertised_as_a_resumable_source(self):
        result, _ledger = self.completed()
        reserve = self.policy.reserve_ram
        def mutate(size, purpose):
            lease = reserve(size, purpose)
            if purpose == "ordinary committed output immutable full result": result["metrics"]["float"] = 10.0
            return lease
        with patch.object(self.policy, "reserve_ram", mutate):
            with self.assertRaisesRegex(ValueError, "source changed"):
                output.issue_chat_output_result(self.scope, result)
        self.assertIsNone(self.scope.custodian.target); self.assertTrue(self.scope.retirement_required)

    def test_json_shaped_copy_and_wrong_digest_cannot_borrow_or_retire_the_actual_body(self):
        result, _ledger = self.completed()
        owner = output.issue_chat_output_result(self.scope, result)
        with output.chat_output_wire_source({"id": "actual-raw-rpc", "result": dict(result)}) as source: self.assertIsNone(source)
        params = self.params(owner.target, True); params["resultSha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "another original"):
            output.acknowledge_chat_output(self.brain, params)
        self.assertTrue(owner.active)
        retry = output.retry_chat_output(self.brain, self.params(owner.target), "retry-wire")
        with output.chat_output_wire_source({"id": "retry-wire", "result": retry}) as source:
            self.assertIs(source.owner, owner); self.assertIs(source.body, owner.body)
        output.acknowledge_chat_output(self.brain, self.params(owner.target, True))

    def test_zero_text_yield_retires_request_without_a_body_or_committed_target(self):
        with output.chat_output_materialization(self.brain, self.context) as permit:
            permit.uncommitted_yield({"brainId": self.brain.brain_id, "turnCommitted": False, "zeroTokenYield": True,
                "text": "", "response": "", "actions": [], "steered": True, "nativeStopped": False, "inputSha256": self.input_sha})
        self.scope.leave()
        self.assertFalse(self.scope.active); self.assertNotIn(output._DELIVERY_SLOT, self.brain.__dict__)

    def test_profile_frames_string_lengths_so_embedded_delimiters_cannot_hide_same_size_source_mutation(self):
        values = {"first": "A\0ssecond\0sC", "second": "B"}
        before, forecast = output._json_profile(values)
        values["first"], values["second"] = "A", "C\0ssecond\0sB"
        after, changed_forecast = output._json_profile(values)
        self.assertEqual(forecast, changed_forecast)
        self.assertNotEqual(before, after)


if __name__ == "__main__": unittest.main()
