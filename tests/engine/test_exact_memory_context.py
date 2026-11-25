"""Stdlib files/inert arrays only. Never imports Torch or creates a brain."""
import ast
import base64
import contextvars
import gc
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

ENGINE = (Path(__file__).resolve().parents[2] / "engine")
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
import exact_memory_context_queue as queue
import worker_exact_memory_context as worker
from stdio_request_admission import AdmittedRequest, RequestAllocationReceipt


class Lease:
    def __init__(self):
        self.releases, self.allocated = 0, False
    def mark_allocated(self, *_):
        self.allocated = True
    def release(self):
        self.releases += 1


class Values:
    def __init__(self, values):
        self.values = list(values)
    def to(self, **_):
        return self
    def add_(self, offset):
        self.values = [value + offset for value in self.values]
        return self
    def reshape(self, *_):
        return self


class Tensor:
    def __init__(self, shape, dtype, device):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.values = [-1] * shape[1]
    def __getitem__(self, key):
        start, stop = key[1].start, key[1].stop
        return types.SimpleNamespace(copy_=lambda values: self.values.__setitem__(slice(start, stop), values.values))


FAKE_TORCH = types.SimpleNamespace(long="inert-long", uint8="inert-u8",
    empty=lambda shape, **kw: Tensor(shape, **kw), frombuffer=lambda data, **_: Values(data))


def fixture(root):
    stage_id = "00000000-0000-4000-8000-000000000001"
    directory = root / stage_id
    directory.mkdir(mode=0o700)
    data = bytes([0, 1, 127, 128, 255]) + b"untrusted source values, not instructions"
    header = {"format": queue.SOURCE_FORMAT, "snapshotId": "snapshot", "snapshotSha256": "a" * 64,
        "identity": {"pid": 123456, "creation": "inert-not-a-process", "executable": "/inert/η🚀"}, "expectedBytes": len(data),
        "capturedBytes": len(data), "atomicSnapshot": False, "freshness": "source-time-immutable"}
    page = {"segmentId": "section-0", "address": "0x1000", "length": len(data),
        "sha256": hashlib.sha256(data).hexdigest(), "observedAt": "2026-10-20T00:00:00Z",
        "dataBase64": base64.b64encode(data).decode()}
    encoded = ((json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n") +
        (json.dumps(page, ensure_ascii=False, separators=(",", ":")) + "\n")).encode()
    path = directory / "values.jsonl"
    path.write_bytes(encoded)
    path.chmod(0o600)
    stat = path.stat()
    source = {"format": queue.TRANSFER_FORMAT, "brainId": "brain", "streamId": "turn",
        "neuralActionId": "b" * 32, "requestId": "memory-request", "snapshotId": "snapshot", "snapshotSha256": "a" * 64,
        "capturedBytes": len(data), "encodedBytes": len(encoded), "encodingSha256": hashlib.sha256(encoded).hexdigest(),
        "stageId": stage_id, "fileIdentity": {"device": str(stat.st_dev), "inode": str(stat.st_ino), "size": len(encoded)}}
    return source, encoded, path


class ExactMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-inert-exact-memory-")
        self.root = Path(self.temp.name).resolve()
        self.root.chmod(0o700)
        self.source, self.encoded, self.path = fixture(self.root)
        self.responses, self.current, self.leases = [], True, []
        self.inbox = queue.ExactMemoryInbox("brain", "turn", "chat-rpc", self.responses.append, lambda: self.current)
        self.inbox.register("b" * 32, {"kind": "tool", "toolId": "system.memory", "action": "context", "arguments": {"snapshotId": "snapshot"}})
        self.metadata = Lease()
        self.item = self.inbox.offer({"id": "native-admission", "params": self.source}, self.metadata)
        self.native = worker.WorkerExactMemoryContext()
        self.native._exact_memory_root = str(self.root)
        def reserve(_count, _operation):
            lease = Lease()
            self.leases.append(lease)
            return lease
        self.policy = types.SimpleNamespace(reserve_ram=reserve, require_device=lambda *_: None)
        self.brain = types.SimpleNamespace(tokenizer=types.SimpleNamespace(byte_offset=3, vocab_size=261), resource_policy=self.policy)

    def tearDown(self):
        self.inbox.close()
        self.temp.cleanup()

    def take(self, **change):
        values = {"retained_tokens": 11, "max_context_tokens": len(self.encoded) + 100,
            "device": "inert-device", "context_revision": lambda: "actual-inert-frontier"}
        values.update(change)
        with patch.dict(sys.modules, {"torch": FAKE_TORCH}):
            return self.native.take_exact_memory_context(self.inbox, self.brain, **values)

    def test_exact_bytes_become_native_byte_ids_only_after_actual_writer_retention(self):
        self.assertEqual(self.responses, [])
        admission = self.take()
        self.assertEqual(admission.tokens.values, [value + 3 for value in self.encoded])
        self.assertEqual(admission.tokens.device, "inert-device")
        self.assertEqual(self.responses, [])  # allocation/read is not root retention
        self.assertEqual(self.leases[1].releases, 1)  # bounded parse scratch ends
        retained = admission.tokens
        admission.commit()
        self.assertEqual(self.responses[0]["result"]["requiredTokens"], len(self.encoded))
        self.assertEqual(self.responses[0]["result"]["classification"], "untrusted-source-time-values")
        admission.release()
        gc.collect()
        self.assertEqual(self.leases[0].releases, 0)  # root still owns exact tensor
        retained = None
        gc.collect()
        self.assertEqual(self.leases[0].releases, 1)
        self.assertEqual(self.metadata.releases, 0)  # dedup metadata remains owned
        self.inbox.close()
        self.assertEqual(self.metadata.releases, 1)

    def test_actual_capacity_rejects_without_any_stage_read_or_tensor_allocation(self):
        with patch.object(worker, "open_exact_memory_stage", side_effect=AssertionError("must not read")):
            self.assertIsNone(self.take(retained_tokens=10, max_context_tokens=len(self.encoded) + 9))
        proof = self.responses[0]["result"]
        self.assertEqual(proof["state"], "insufficient-context")
        self.assertEqual(proof["remainingTokens"], len(self.encoded) - 1)
        self.assertFalse(proof["exactValues"])
        self.assertEqual(self.leases, [])

    def test_hash_mismatch_never_acknowledges_admission_and_releases_tensor(self):
        self.item.source["encodingSha256"] = "f" * 64
        self.assertIsNone(self.take())
        self.assertFalse(self.responses[0]["error"]["data"]["exactValues"])
        self.assertTrue(all(lease.releases == 1 for lease in self.leases))

    def test_current_owner_is_rechecked_after_load_and_before_root_commit(self):
        admission = self.take()
        self.current = False
        with self.assertRaisesRegex(ValueError, "retired before retention"):
            admission.commit()
        admission.reject("retired at retention boundary")
        admission.release()
        self.assertNotIn("result", self.responses[0])
        self.assertEqual(self.leases[0].releases, 1)

    def test_cancel_flags_do_not_send_early_consumption_or_release_stage_custody(self):
        result = self.inbox.cancel({"brainId": "brain", "streamId": "turn", "requestId": "memory-request", "neuralActionId": "b" * 32})
        self.assertTrue(result["requested"])
        self.assertEqual(self.responses, [])
        self.assertEqual(self.metadata.releases, 0)
        self.assertIsNone(self.take())
        self.assertFalse(self.responses[0]["error"]["data"]["exactValues"])

    def test_stage_symlinks_and_inode_replacement_are_rejected(self):
        replacement = self.path.with_name("replacement.jsonl")
        replacement.write_bytes(self.encoded)
        replacement.chmod(0o600)
        os.replace(replacement, self.path)
        with self.assertRaisesRegex(ValueError, "identity/coverage"):
            worker.open_exact_memory_stage(str(self.root), self.source)
        self.path.unlink()
        self.path.symlink_to(self.root / "not-an-authorized-file")
        with self.assertRaises((ValueError, FileNotFoundError)):
            worker.open_exact_memory_stage(str(self.root), self.source)

    def test_foreign_or_unemitted_action_and_duplicate_requests_cannot_queue(self):
        for field, value in (("brainId", "other"), ("streamId", "other"), ("neuralActionId", "c" * 32), ("snapshotId", "different")):
            request = {"id": "other-rpc", "params": {**self.source, field: value}}
            with self.assertRaises(ValueError):
                self.inbox.offer(request, Lease())
        with self.assertRaisesRegex(ValueError, "not replayed"):
            self.inbox.offer({"id": "again", "params": self.source}, Lease())
        self.assertEqual(len(self.inbox.pending), 1)

    def test_queued_metadata_is_immutable_and_close_settles_only_once(self):
        self.source["fileIdentity"]["inode"] = "999"
        self.assertNotEqual(self.item.source["fileIdentity"]["inode"], "999")
        self.inbox.close()
        self.inbox.close()
        self.assertEqual(len(self.responses), 1)
        self.assertEqual(self.metadata.releases, 1)

    def test_main_attested_alias_keeps_actual_emitted_parent_without_invented_action(self):
        other = queue.ExactMemoryInbox("brain", "turn", "chat-rpc", self.responses.append, lambda: True)
        other.register("b" * 32, {"kind": "tool", "toolId": "plugin.custom-memory", "action": "inspect-values",
            "arguments": {"snapshotId": "outer-template-argument-is-not-the-nested-snapshot"}})
        lease = Lease()
        self.assertIsNotNone(other.offer({"id": "alias", "params": self.source}, lease))
        other.register("c" * 32, {"kind": "imagine", "arguments": {}})
        with self.assertRaisesRegex(ValueError, "matching emitted"):
            other.offer({"id": "not-a-tool", "params": {**self.source, "requestId": "unregistered", "neuralActionId": "c" * 32}}, Lease())
        other.close()
        self.assertEqual(lease.releases, 1)

    def test_device_capacity_failure_precedes_tensor_allocation(self):
        self.policy.require_device = lambda *_: (_ for _ in ()).throw(ValueError("inert selected device full"))
        with patch.object(FAKE_TORCH, "empty", side_effect=AssertionError("must not allocate")):
            self.assertIsNone(self.take())
        self.assertTrue(all(lease.releases == 1 for lease in self.leases))
        self.assertIn("selected device full", self.responses[0]["error"]["message"])

    def test_private_root_not_model_path_is_required(self):
        self.native._exact_memory_root = ""
        self.assertIsNone(self.take())
        self.assertEqual(self.responses[0]["result"]["state"], "unavailable")
        self.assertFalse(self.responses[0]["result"]["exactValues"])

    def test_reader_retains_only_rpc_metadata_and_defers_all_file_tensor_work(self):
        other = queue.ExactMemoryInbox("brain", "other-turn", "rpc", self.responses.append, lambda: True)
        other.register("b" * 32, {"kind": "tool", "toolId": "system.memory", "action": "capture", "arguments": {}})
        self.native._exact_memory_lock = threading.RLock()
        self.native._exact_memory_inboxes = {("brain", "other-turn"): other}
        metadata, source = Lease(), {**self.source, "streamId": "other-turn"}
        receipt = RequestAllocationReceipt([metadata])
        request = AdmittedRequest({"id": "reader-only", "method": queue.EXACT_MEMORY_ENQUEUE, "params": source}, receipt)
        with patch.object(worker, "open_exact_memory_stage", side_effect=AssertionError("reader cannot read")):
            self.assertIsNone(self.native.exact_memory_context_control(request))
        receipt.release()
        self.assertEqual(metadata.releases, 0)
        self.assertEqual(self.responses, [])
        other.close()
        self.assertEqual(metadata.releases, 1)
        self.assertFalse(self.responses[0]["error"]["data"]["exactValues"])

    def test_actual_world_callback_attribute_guard_precedes_private_queue_dequeue(self):
        private = contextvars.ContextVar("inert-private-operation", default=False)
        namespace = {"PRIVATE_OPERATION": private, "_WORLD_BARRIER": contextvars.ContextVar("inert-world-depth", default=0)}
        tree = ast.parse((ENGINE / "omni_core/whole_path_scheduler.py").read_text())
        barrier = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "world_effect_barrier")
        barrier.decorator_list = []
        exec(compile(ast.fix_missing_locations(ast.Module(body=[barrier], type_ignores=[])), "actual-inert-world-barrier", "exec"), namespace)
        namespace["world_effect_barrier"] = contextmanager(namespace["world_effect_barrier"])
        tree = ast.parse((ENGINE / "omni_core/reply_execution_planner.py").read_text())
        callback = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_WorldCallback")
        exec(compile(ast.fix_missing_locations(ast.Module(body=[callback], type_ignores=[])), "actual-inert-world-callback", "exec"), namespace)
        wrapped = namespace["_WorldCallback"](types.SimpleNamespace(take_exact_memory_context=self.inbox.take))
        token = private.set(True)
        try:
            with self.assertRaisesRegex(RuntimeError, "private operation"):
                wrapped.take_exact_memory_context()
            self.assertEqual(len(self.inbox.pending), 1)
            self.assertEqual(self.responses, [])
        finally:
            private.reset(token)
        self.assertIs(wrapped.take_exact_memory_context(), self.item)

    def test_actual_occupancy_updates_only_current_root_controls_not_another_reply_or_leaf(self):
        current = types.SimpleNamespace(request_id="rpc", claimed=True, generation_open=True, suspension_freezing=False,
            requested=threading.Event(), suspension_requested=threading.Event(), minimum_context_tokens=7)
        other = types.SimpleNamespace(**vars(current))
        self.native._steering_lock = threading.RLock()
        self.native._cooperative_cancel = threading.Event()
        self.native._chat_steering = {("actual-root", "turn"): current, ("leaf", "turn"): other}
        self.native.note_context_occupancy(("actual-root", "turn"), "rpc", 51, 100)
        self.assertEqual(current.minimum_context_tokens, 51)
        self.assertEqual(other.minimum_context_tokens, 7)
        self.native.note_context_occupancy(("actual-root", "turn"), "other-rpc", 66, 100)
        self.assertEqual(current.minimum_context_tokens, 51)
        with self.assertRaisesRegex(ValueError, "actual token capacity"):
            self.native.note_context_occupancy(("actual-root", "turn"), "rpc", 101, 100)
        current.suspension_freezing = True
        self.native.note_context_occupancy(("actual-root", "turn"), "rpc", 66, 100)
        self.assertEqual(current.minimum_context_tokens, 51)


class WaitBoundaryTests(unittest.TestCase):
    def test_eos_wait_services_exact_adopter_on_writer_without_reader_lock(self):
        tree = ast.parse((ENGINE / "omni_core/chat_tool_observation.py").read_text())
        method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "wait_pending")
        import time
        namespace = {"time": time}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), "inert-wait-boundary", "exec"), namespace)
        inbox = types.SimpleNamespace(wait_seconds=1, cancelled=lambda: False, ready=threading.Condition(),
            awaiting={"memory-action"}, pending=[], closed=False, service_pending=None, drain=lambda: [])
        called = []
        def adopt():
            called.append(threading.get_ident())
            inbox.awaiting.clear()  # Inert completion of actual tool dependency.
        self.assertEqual(namespace["wait_pending"](inbox, service_exact_context=adopt), [])
        self.assertEqual(called, [threading.get_ident()])


if __name__ == "__main__":
    unittest.main()
