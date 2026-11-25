"""NEW guard/routing boundaries, NOT positive inherited Source issuance.

Draft-only until Root GO. No Brain/Decoder construction or sampled work.
The quota case reuses the real Policy/SQLite Single-output fixture with
explicitly synthetic capacity readings; no native/connected positive claim.
"""
import ast
import importlib
from pathlib import Path
import types
import unittest
from contextlib import ExitStack
import hashlib
import json
import os
import shutil
import tempfile
import threading
from unittest.mock import patch

import test_chat_output_custody as single_fixture


ROOT = Path(__file__).resolve().parents[2]
handoffs = importlib.import_module(single_fixture.PACKAGE + ".root_result_handoff")


class RootResultHandoffBoundaryCases(unittest.TestCase):
    def test_private_handoff_pending_and_constructor_reject_json_authority(self):
        shaped = types.SimpleNamespace(result={"turnCommitted": True}, data={"sourcePreserved": True},
            permit=types.SimpleNamespace(lease=object()), _state="local")
        with self.assertRaises(TypeError): handoffs.RootResultHandoffPending({}, shaped, RuntimeError("fake"))
        with self.assertRaises(TypeError): handoffs.UltraRootResultHandoff({}, shaped, shaped, shaped)
        with self.assertRaises(TypeError): handoffs.ConnectedRootResultHandoff({}, shaped, shaped, shaped)

    def test_local_cursor_route_is_exact_registry_and_suffix_has_no_child_neural_call(self):
        source = ast.parse((ROOT / "engine/omni_core/chat_finalization.py").read_bytes())
        cursor = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "NativeChatFinalizationCursor")
        finish = next(node for node in cursor.body if isinstance(node, ast.FunctionDef) and node.name == "finish")
        local = next(node for node in finish.body if isinstance(node, ast.If) and "local" in ast.unparse(node.test))
        calls = {ast.unparse(node.func) for node in ast.walk(local) if isinstance(node, ast.Call)}
        self.assertIn("root_result_handoff_for", calls)
        self.assertIn("handoff.finish", calls)
        self.assertFalse(any("_finish_chat" in name or "generate" in name for name in calls))
        module = ast.parse((ROOT / "engine/omni_core/ultra_connected_execution.py").read_bytes())
        session = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "UltraInheritedExecutionSession")
        suffix = next(node for node in session.body if isinstance(node, ast.FunctionDef) and node.name == "_continue_root_result_handoff")
        names = {ast.unparse(node.func) for node in ast.walk(suffix) if isinstance(node, ast.Call)}
        self.assertFalse(any("_finish_chat" in name or "resume_chat" in name or "generate_modality" in name for name in names))
        self.assertIn("observer.retry_notification", names)

    def test_unrelated_real_single_permit_failure_keeps_original_cleanup_not_root_retry(self):
        output = single_fixture.output
        offload, ledger_module = single_fixture.offload, single_fixture.ledger_module
        root = Path(tempfile.mkdtemp(prefix="omni-root-result-negative-")).resolve()
        actual = token = ledger = None
        passed = cleanup_ack = False
        cleanup_error = None
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {}, clear=True))
                stack.enter_context(patch.object(single_fixture.model.OmniDecoder, "__init__", side_effect=AssertionError("decoder construction forbidden")))
                stack.enter_context(patch.object(single_fixture.brain_module.AdaptiveBrain, "__init__", side_effect=AssertionError("brain construction forbidden")))
                reading = offload.ResourceReading(32 * offload.GIB, 31 * offload.GIB, offload.MIB, 128 * offload.GIB, 100 * offload.GIB)
                ledger = ledger_module.SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _pid: True)
                policy = offload.ResourcePolicy(root, reading_provider=lambda: reading,
                    shared_resource_owner_id="chat-fixture", shared_storage_pool_bytes=offload.MIB, shared_ledger=ledger)
                engine = root / "chat-fixture" / "engine"; engine.mkdir(parents=True)
                brain = types.SimpleNamespace(brain_id="chat-fixture", resource_policy=policy, engine_path=engine)
                worker = types.SimpleNamespace(worker_role="neural", brains={brain.brain_id: brain},
                    _active_request=("chat", "actual-raw-rpc"), _active_request_lock=threading.Lock())
                generated = single_fixture.torch.tensor([[1, 260, 68, 69, 70, 71, 72]], dtype=single_fixture.torch.long)
                input_sha = hashlib.sha256(b"human input").hexdigest()
                context = single_fixture.continuation.final_context({"generated": generated, "prompt_ids": generated[:, :2].clone(),
                    "input_sha256": input_sha, "turn_id": "logical-turn"})
                scope = output.issue_chat_output_request(worker, brain, "actual-raw-rpc", turn_id="logical-turn", input_sha256=input_sha)
                with self.assertRaisesRegex(RuntimeError, "unrelated single failure") as raised:
                    with output.chat_output_materialization(brain, context) as permit:
                        actual = permit
                        self.assertIsInstance(actual.lease._lease, ledger_module.SharedAllocationLease)
                        token = actual.lease._lease.token
                        self.assertIsNone(handoffs.root_result_handoff_pending(scope, RuntimeError("flags do not issue a root handoff")))
                        raise RuntimeError("unrelated single failure")
                self.assertNotIsInstance(raised.exception, handoffs.RootResultHandoffPending)
                self.assertTrue(scope.retirement_required)
                self.assertIs(scope.permit, actual)
                with ledger._transaction() as database:
                    self.assertEqual(database.execute("SELECT kind,state,bytes FROM leases WHERE token=?", (token,)).fetchone(),
                        ("ram", "pending", actual.bytes))
            passed = True  # Includes successful ExitStack/patch teardown, not only the body.
        finally:
            try:
                # No result/body was allocated. Only this exact actual pending
                # token can retire; a missing return ACK keeps all FS evidence.
                if actual is not None and actual.lease is not None:
                    actual.lease.release(); actual.lease = None
                if token is not None and ledger is not None:
                    with ledger._transaction() as database:
                        self.assertIsNone(database.execute("SELECT token FROM leases WHERE token=?", (token,)).fetchone())
                        self.assertEqual(database.execute("SELECT COUNT(*) FROM leases WHERE kind='ram'").fetchone()[0], 0)
                    cleanup_ack = True
            except BaseException as error:
                cleanup_error = repr(error)
                raise
            finally:
                report = {"path": str(root), "passed": passed, "cleanupAck": cleanup_ack, "token": token,
                    "cleanupError": cleanup_error, "capacityReadings": "synthetic", "sourceAuthorityClaim": False}
                if passed and cleanup_ack:
                    self.assertFalse(root.is_symlink())
                    self.assertTrue(root.name.startswith("omni-root-result-negative-"))
                    shutil.rmtree(root)
                    report["removedAfterVerifiedRetirement"] = True
                else:
                    single_fixture.importlib.import_module(single_fixture.PACKAGE + ".persistence").atomic_write_json(root / "boundary-proof.json", report)
                    report["retained"] = True
                print("ROOT_RESULT_BOUNDARY " + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__": unittest.main()
