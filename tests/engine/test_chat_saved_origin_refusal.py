"""Actual native resume prefix/metadata cleanup, never a model or cold turn.

No Brain/Decoder/Worker constructor, Load, generation, training or effects.
Policy/SQLite/Store/normal lifecycle method are real; selector provenance and
resource readings are controlled. Main's private nonce/file proof is separate.
"""
from contextlib import ExitStack
import hashlib
import importlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ENGINE = str(Path(__file__).resolve().parents[2] / "engine")
if ENGINE not in sys.path: sys.path.insert(0, ENGINE)
W = importlib.import_module("worker")
E = importlib.import_module("omni_core.execution_checkpoint")
R = importlib.import_module("omni_core.chat_saved_origin_refusal")
P = importlib.import_module("omni_core.offload")
L = importlib.import_module("omni_core.shared_resource_ledger")


def native_prefix_worker(brain_directory, policy, *, brain_id="brain", request_id="actual-prefix-rpc"):
    """Minimal actual uninitialized actors for a real stdin harness too.

    Does not create source files or install any fake refusal issuer. Call the
    real Worker.resume_chat with its actual current raw request id/params.
    """
    directory = Path(brain_directory).resolve()
    brain = object.__new__(W.AdaptiveBrain)
    brain.brain_id, brain.storage_path, brain.engine_path = brain_id, directory, directory / "engine"
    brain.resource_policy = policy
    worker = object.__new__(W.Worker)
    worker.worker_role, worker.brains = "neural", {brain_id: brain}
    worker._active_request_lock = threading.RLock()
    worker._active_request = ("resume_chat", request_id)
    return worker, brain


class NativeSavedOriginRefusalCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        for owner in (W.AdaptiveBrain, W.Worker, importlib.import_module("omni_core.model").OmniDecoder):
            self.stack.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden")))
        self.stack.enter_context(patch.object(W.Worker, "_get", side_effect=AssertionError("implicit Load forbidden")))
        self.stack.enter_context(patch.object(W.Worker, "_chat", side_effect=AssertionError("prefix must not enter chat")))
        self.stack.enter_context(patch.object(E.ExecutionCheckpointStore, "restore", side_effect=AssertionError("prefix must not decode")))
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-saved-origin-prefix-"))).resolve()
        self.directory = root / "brain"; engine = self.directory / "engine"
        checkpoint = engine / ".execution" / ("e" * 32); checkpoint.mkdir(parents=True)
        reading = P.ResourceReading(32 * P.GIB, 31 * P.GIB, P.MIB, 128 * P.GIB, 100 * P.GIB)
        self.ledger = L.SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = P.ResourcePolicy(root, reading_provider=lambda: reading, shared_resource_owner_id="brain",
            shared_storage_pool_bytes=P.MIB, shared_ledger=self.ledger)
        self.worker, self.brain = native_prefix_worker(self.directory, self.policy)
        parent = E.canonical({"brain_id": "brain", "config": {"hardware_tier": "personal"}})
        # Origin selection is not native-runtime eligibility. This real file
        # is intentionally rejected by Store.current before any decoder.
        manifest = E.canonical({"format": "deliberately-not-an-executable-capsule"})
        manifest_sha = hashlib.sha256(manifest).hexdigest()
        (engine / "brain.json").write_bytes(parent)
        (checkpoint / ("m-" + manifest_sha + ".json")).write_bytes(manifest)
        (engine / ".execution" / "active.json").write_bytes(E.canonical({"brainId": "brain", "checkpointId": "e" * 32,
            "manifestSha256": manifest_sha}))
        self.params = {"brainId": "brain", "storagePath": str(self.directory), "checkpointId": "e" * 32,
            "savedOriginAttempt": {"format": "omni-chat-saved-origin-attempt", "version": 1,
                "attemptNonce": "d" * 64, "brainId": "brain", "checkpointId": "e" * 32,
                "sourceParentSha256": hashlib.sha256(parent).hexdigest(), "manifestSha256": manifest_sha}}

    def ram_tokens(self):
        with self.ledger._transaction() as db:
            return db.execute("SELECT token FROM leases WHERE kind='ram'").fetchall()

    def test_actual_normal_resume_emits_only_correlated_prefix_refusal_after_real_metadata_cleanup(self):
        unrelated = self.policy.reserve_ram(1024, "unrelated actual reservation")
        before = self.ram_tokens()
        with self.assertRaises(W.RpcFault) as failed:
            self.worker.resume_chat(self.params, "actual-prefix-rpc")
        error = failed.exception
        self.assertEqual(error.code, -32026)
        self.assertEqual(set(error.data), {"chatOutputSavedOriginRefusal"})
        row = error.data["chatOutputSavedOriginRefusal"]
        self.assertEqual(row, {**self.params["savedOriginAttempt"], "format": "omni-chat-saved-origin-refusal",
            "requestId": "actual-prefix-rpc", "method": "resume_chat", "stage": "before-source-and-finisher", "cleanup": "settled"})
        self.assertEqual(self.ram_tokens(), before)
        self.assertNotIn(R._SLOT, self.brain.__dict__)
        self.assertNotIn("turnCommitted", row); self.assertNotIn("sourcePreserved", row)
        unrelated.release()

    def test_absent_attempt_or_wrong_raw_or_extra_field_cannot_mint_a_refusal(self):
        without = {name: value for name, value in self.params.items() if name != "savedOriginAttempt"}
        with self.assertRaises(ValueError): self.worker.resume_chat(without, "actual-prefix-rpc")
        for params, raw in ((self.params, "foreign-raw"),
                ({**self.params, "savedOriginAttempt": {**self.params["savedOriginAttempt"], "trusted": True}}, "actual-prefix-rpc")):
            with self.subTest(raw=raw), self.assertRaises(ValueError): self.worker.resume_chat(params, raw)
        self.assertNotIn(R._SLOT, self.brain.__dict__); self.assertEqual(self.ram_tokens(), [])

    def test_unknown_reservation_return_never_becomes_a_settled_refusal(self):
        with patch.object(self.policy, "reserve_ram", side_effect=ValueError("injected pre-return reservation fault")):
            with self.assertRaises(ValueError) as failed: self.worker.resume_chat(self.params, "actual-prefix-rpc")
        attempt = self.brain.__dict__[R._SLOT]
        self.assertIs(failed.exception.retirement_owner, attempt)
        self.assertTrue(attempt.reserve_unresolved); self.assertEqual(attempt.state, "cleanup-pending")
        self.assertIsNone(attempt.refusal(ValueError("not a witness")))
        with self.assertRaisesRegex(RuntimeError, "unresolved"): R.require_no_pending_saved_origin_refusal(self.brain)
        self.assertEqual(self.ram_tokens(), [])

    def test_lost_metadata_exit_ack_keeps_exact_real_lease_until_only_its_cleanup_retry(self):
        reserve, calls = self.policy.reserve_ram, []
        class LostExitAck:
            def __init__(self, lease): self.lease, self.failed = lease, False
            def __enter__(self): return self.lease.__enter__()
            def __exit__(self, *args):
                result = self.lease.__exit__(*args)
                if not self.failed:
                    self.failed = True; raise ValueError("controlled metadata close acknowledgement lost")
                return result
        def wrapped(*args):
            calls.append(args); return LostExitAck(reserve(*args))
        with patch.object(self.policy, "reserve_ram", wrapped):
            with self.assertRaises(ValueError): self.worker.resume_chat(self.params, "actual-prefix-rpc")
        attempt = self.brain.__dict__[R._SLOT]
        self.assertEqual(len(attempt.leases), 1); self.assertEqual(attempt.state, "cleanup-pending")
        self.assertIsNone(attempt.refusal(ValueError("not a cleanup receipt")))
        attempt.retry_cleanup()
        self.assertEqual(len(calls), 1); self.assertEqual(attempt.state, "closed")
        self.assertNotIn(R._SLOT, self.brain.__dict__); self.assertEqual(self.ram_tokens(), [])


if __name__ == "__main__": unittest.main()
