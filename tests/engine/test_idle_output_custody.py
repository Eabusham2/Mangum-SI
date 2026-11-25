"""Actual tiny generation/result custody and bounded wire; no model build.

The inherited controlled-logit fixture is not a learned brain. These cases
exercise the real idle FSM, ResourcePolicy escrow, SQLite parent fate and
issued immutable result delivery, including lost writes and host receipts.
"""
import ast
import base64
import copy
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import patch
from typing import Any, Dict, Optional

import test_idle_speech_steering as base

idle = base.idle
delivery = importlib.import_module(base.PACKAGE + ".idle_output_custody")


class _ReadyWriter:
    """Test Main flags receiver; actual Worker frames remain in the sink."""
    def __init__(self, worker, sink, on_begin=None):
        self.worker, self.sink, self.pending, self.on_begin = worker, sink, bytearray(), on_begin

    def write(self, value):
        count = self.sink.write(value)
        raw = value[:count].encode("utf8") if type(value) is str else bytes(value[:count])
        self.pending.extend(raw)
        while b"\n" in self.pending:
            line, _, remainder = self.pending.partition(b"\n")
            self.pending = bytearray(remainder)
            message = json.loads(line)
            params = message.get("params", {})
            if message.get("method") == "idle_output_receive" and params.get("phase") == "begin":
                control = {**params, "phase": "control", "receiveId": "9" * 32, "status": "ready"}
                if self.on_begin is not None: self.on_begin(control)
                else: delivery.offer_idle_output_receive(self.worker, control)
        return count

    def flush(self): return self.sink.flush()


def _decoded_frames(raw):
    lines = [json.loads(line) for line in raw.splitlines()]
    begin = lines[0]["params"]
    body, offset = bytearray(), 0
    for line in lines[1:]:
        params = line["params"]
        if params["phase"] == "chunk":
            if params["offset"] != offset: raise AssertionError("test pipe lost exact offset")
            chunk = base64.b64decode(params["dataBase64"], validate=True)
            if len(chunk) > 32768: raise AssertionError("test pipe exceeded bounded raw frame")
            body.extend(chunk); offset += len(chunk)
        elif params["phase"] == "end":
            if params["bodyBytes"] != len(body) or params["bodyRawSha256"] != hashlib.sha256(body).hexdigest():
                raise AssertionError("test pipe lost exact raw body proof")
    value = json.loads(body)
    return {"result": value if begin["requestId"] == begin["delivery"]["originalRequestId"] else {"result": value}}


class IdleOutputCustodyCases(unittest.TestCase):
    retire_history = staticmethod(base.IdleSpeechSteeringCases.retire_history)
    drop_cursor = base.IdleSpeechSteeringCases.drop_cursor
    publish_parent = base.IdleSpeechSteeringCases.publish_parent
    notify = base.IdleSpeechSteeringCases.notify

    def setUp(self):
        base.IdleSpeechSteeringCases.setUp(self)

    def close_session(self):
        owner = self.brain.__dict__.get(delivery._SLOT)
        if owner is not None:
            delivery.acknowledge_idle_output(self.brain, {**owner.target, "format": "omni-idle-speech-result-receipt",
                "storagePath": str(self.brain.engine_path.parent)})
        base.IdleSpeechSteeringCases.close_session(self)

    def completed(self, text=" \n" + "€" * 12000 + "\t"):
        raw = text.encode("utf8")
        self.decoder.byte_ids = [byte + 3 for byte in raw]
        self.decoder.eos_after = len(raw)
        with base.steering.idle_request(self.worker, self.brain, "original-idle") as request:
            session = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request)
            result = session.advance()
        return session, result, text

    def params(self, owner, *, receipt=False):
        return {**owner.target, **({"format": "omni-idle-speech-result-receipt"} if receipt else {}),
            "storagePath": str(self.brain.engine_path.parent)}

    def ready_stream(self, stream, on_begin=None):
        binary = getattr(stream, "buffer", None)
        writer = _ReadyWriter(self.worker, binary if binary is not None else stream, on_begin)
        return types.SimpleNamespace(buffer=writer) if binary is not None else writer

    def wire(self, result, request_id, stream):
        with delivery.idle_output_wire({"jsonrpc": "2.0", "id": request_id, "result": result}) as allocation:
            self.assertIsNotNone(allocation)
            allocation.write(self.ready_stream(stream), threading.Lock())

    def test_materialization_is_admitted_before_decode_and_retry_never_generates_or_repeats_cognition(self):
        text = " \n" + "€" * 1700 + "\t"
        raw = text.encode("utf8")
        self.decoder.byte_ids, self.decoder.eos_after = [value + 3 for value in raw], len(raw)
        reserve = self.policy.reserve_ram
        def denied(size, purpose):
            if purpose == "idle full-output materialization and committed delivery body":
                self.assertGreaterEqual(size, len(raw) * 96)
                raise base.lifecycle.capsule.offload.NeuralStateResourcePause("test full output admission", {"fixture": True})
            return reserve(size, purpose)
        with base.steering.idle_request(self.worker, self.brain, "original-idle") as request:
            session = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request)
            with patch.object(self.policy, "reserve_ram", denied), patch.object(self.brain.tokenizer, "decode",
                    side_effect=AssertionError("decode must follow real output-sized admission")):
                with self.assertRaisesRegex(base.lifecycle.capsule.offload.NeuralStateResourcePause, "full output admission") as failed:
                    session.advance()
            self.assertIs(failed.exception.retirement_owner, session)
            self.assertEqual(session.phase, "finishing")
            self.assertFalse(session._prepared)
            self.assertEqual(self.saves, 0)
            self.assertEqual(self.brain.messages, [])
            calls = self.decoder.calls
            result = session.advance()
        self.assertEqual(self.decoder.calls, calls)
        self.assertEqual(calls, len(raw) + 1)
        self.assertEqual(result["actions"][0]["arguments"]["message"], text)
        self.assertEqual(self.saves, 1)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 1)
        self.assertTrue(session._output_materialization_allocated)
        token = session._output_materialization_lease._lease.token
        with self.ledger._transaction() as db:
            row = db.execute("SELECT state,bytes FROM leases WHERE token=?", (token,)).fetchone()
        self.assertEqual(row, ("allocated", session._output_materialization_bytes))

    def test_partial_wire_failure_keeps_exact_immutable_result_until_real_host_receipt(self):
        session, result, text = self.completed()
        owner = self.brain.__dict__[delivery._SLOT]
        calls, saves, cycles = self.decoder.calls, self.saves, self.brain.counters["idle_cognition_cycles"]
        class Partial:
            def __init__(self): self.data, self.parts = bytearray(), []
            def write(self, part):
                self.parts.append(len(part))
                if len(self.parts) == 3: raise OSError("lost stdout after an actual partial result")
                self.data.extend(part); return len(part)
            def flush(self): pass
        partial = Partial()
        with self.assertRaises(delivery.IdleOutputDeliveryPending) as failed:
            self.wire(result, "original-idle", types.SimpleNamespace(buffer=partial))
        self.assertTrue(failed.exception.committed)
        self.assertEqual(failed.exception.data["delivery"], owner.target)
        self.assertTrue(partial.data)
        self.assertTrue(all(size <= 32768 for size in partial.parts))
        self.assertIs(self.brain.__dict__[delivery._SLOT], owner)
        self.assertTrue(owner.active)
        # A later mutable result/metrics edit cannot rewrite the actual original
        # immutable body selected before its first attempted delivery.
        result["actions"][0]["arguments"]["message"] = "not the original result"
        result["metrics"]["fixture"] = "changed after issue"
        retry = delivery.retry_idle_output(self.brain, self.params(owner), "exact-retry-wire")
        binary = io.BytesIO()
        self.wire(retry, "exact-retry-wire", types.SimpleNamespace(buffer=binary))
        decoded = _decoded_frames(binary.getvalue())
        self.assertEqual(decoded["result"]["result"]["actions"][0]["arguments"]["message"], text)
        self.assertIs(decoded["result"]["result"]["metrics"]["fixture"], True)
        self.assertEqual((self.decoder.calls, self.saves, self.brain.counters["idle_cognition_cycles"]), (calls, saves, cycles))
        # A complete stdout line is still not host acknowledgement.
        self.assertTrue(owner.active)
        with self.assertRaises(delivery.IdleOutputDeliveryPending): delivery.require_no_pending_idle_output(self.brain)
        bad = {**self.params(owner, receipt=True), "resultSha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "another result"): delivery.acknowledge_idle_output(self.brain, bad)
        params = self.params(owner, receipt=True)
        ack = delivery.acknowledge_idle_output(self.brain, params)
        self.assertTrue(ack["retired"])
        self.assertEqual(delivery.acknowledge_idle_output(self.brain, params), ack)
        self.assertFalse(owner.active)
        self.assertNotIn(delivery._SLOT, self.brain.__dict__)
        self.assertTrue(session.closed)

    def test_wire_admission_failure_writes_nothing_and_retains_the_original_result(self):
        _session, result, text = self.completed("exact original output")
        owner = self.brain.__dict__[delivery._SLOT]
        reserve, binary = self.policy.reserve_ram, io.BytesIO()
        def denied(size, purpose):
            if purpose == "idle exact result bounded wire transfer":
                raise base.lifecycle.capsule.offload.NeuralStateResourcePause("test wire admission", {"fixture": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", denied):
            with self.assertRaises(delivery.IdleOutputDeliveryPending):
                self.wire(result, "original-idle", types.SimpleNamespace(buffer=binary))
        self.assertEqual(binary.getvalue(), b"")
        self.assertTrue(owner.active)
        retry = delivery.retry_idle_output(self.brain, self.params(owner), "exact-retry-wire")
        self.wire(retry, "exact-retry-wire", types.SimpleNamespace(buffer=binary))
        self.assertEqual(_decoded_frames(binary.getvalue())["result"]["result"]["actions"][0]["arguments"]["message"], text)

    def test_text_only_writer_uses_bounded_incremental_unicode_instead_of_a_full_fallback_copy(self):
        _session, result, text = self.completed(" "+ "𐐀€" * 6000 + "\n")
        class Text(io.StringIO):
            def __init__(self): super().__init__(); self.lengths = []
            def write(self, value): self.lengths.append(len(value.encode("utf8"))); return super().write(value)
        stream = Text()
        self.wire(result, "original-idle", stream)
        self.assertEqual(_decoded_frames(stream.getvalue())["result"]["actions"][0]["arguments"]["message"], text)
        self.assertGreater(len(stream.lengths), 2)
        self.assertTrue(all(size <= 32771 for size in stream.lengths))

    def test_real_worker_send_uses_issued_bounded_body_and_rejects_copied_json_authority(self):
        _session, result, text = self.completed(" \n€ exact issued result\t")
        worker_path = Path(__file__).resolve().parents[2] / "engine" / "worker.py"
        tree = ast.parse(worker_path.read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        method = copy.deepcopy(next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "_send"))
        method.decorator_list = []
        fault = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RpcFault")
        namespace = {"Any": Any, "Dict": Dict, "json": json, "sys": sys, "_STDOUT_LOCK": threading.Lock()}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fault, method], type_ignores=[])), str(worker_path), "exec"), namespace)
        root = types.ModuleType("omni_core"); root.__path__ = [str(worker_path.parent / "omni_core")]
        binary = io.BytesIO()
        with patch.dict(sys.modules, {"omni_core": root, "omni_core.idle_output_custody": delivery}), patch.object(sys, "stdout", self.ready_stream(types.SimpleNamespace(buffer=binary))):
            namespace[method.name]({"jsonrpc": "2.0", "id": "original-idle", "result": result})
            with self.assertRaisesRegex(ValueError, "cannot issue"):
                namespace[method.name]({"jsonrpc": "2.0", "id": "forged-wire", "result": copy.deepcopy(result)})
        self.assertEqual(_decoded_frames(binary.getvalue())["result"]["actions"][0]["arguments"]["message"], text)

    def test_receive_control_is_exact_flags_only_and_waiting_does_not_hold_stdout_lock(self):
        _session, result, text = self.completed("exact output awaiting actual Main admission")
        owner = self.brain.__dict__[delivery._SLOT]
        binary, lock, controls, threads, errors = io.BytesIO(), threading.Lock(), [], [], []
        calls, saves = self.decoder.calls, self.saves
        def on_begin(control):
            def main_control():
                acquired = lock.acquire(timeout=1.)
                controls.append(acquired)
                try:
                    foreign = types.SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain})
                    with self.assertRaisesRegex(ValueError, "exact issued"):
                        delivery.offer_idle_output_receive(foreign, control)
                    ack = delivery.offer_idle_output_receive(self.worker, control)
                    self.assertEqual(ack["status"], "requested")
                    self.assertEqual(delivery.offer_idle_output_receive(self.worker, control), ack)
                    with self.assertRaisesRegex(ValueError, "another receive decision"):
                        delivery.offer_idle_output_receive(self.worker, {**control, "receiveId": "8" * 32})
                except BaseException as error:
                    errors.append(error)
                    # Ensure a failed assertion cannot strand the test thread.
                    delivery.offer_idle_output_receive(self.worker, control)
                finally:
                    if acquired: lock.release()
            thread = threading.Thread(target=main_control); threads.append(thread); thread.start()
        with delivery.idle_output_wire({"jsonrpc": "2.0", "id": "original-idle", "result": result}) as allocation:
            allocation.write(self.ready_stream(types.SimpleNamespace(buffer=binary), on_begin), lock)
        for thread in threads: thread.join(timeout=2.)
        if errors: raise errors[0]
        self.assertEqual(controls, [True])
        self.assertEqual(_decoded_frames(binary.getvalue())["result"]["actions"][0]["arguments"]["message"], text)
        self.assertEqual((self.decoder.calls, self.saves), (calls, saves))
        with self.assertRaisesRegex(ValueError, "no actual waiting wire"):
            delivery.offer_idle_output_receive(self.worker, {"requestId": "original-idle"})
        self.assertTrue(owner.active)

    def test_actual_worker_retirement_preserves_committed_output_until_host_receipt(self):
        _session, _result, _text = self.completed("exact completed output before unload")
        owner = self.brain.__dict__[delivery._SLOT]
        worker_path = Path(__file__).resolve().parents[2] / "engine" / "worker.py"
        tree = ast.parse(worker_path.read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        methods = [copy.deepcopy(node) for node in worker.body if isinstance(node, ast.FunctionDef)
            and node.name in {"unload", "reload", "_require_pending_idle_output_settled"}]
        fault = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RpcFault")
        calls = []
        namespace = {"Any": Any, "Dict": Dict, "Optional": Optional,
            "AdaptiveBrain": types.SimpleNamespace(load=lambda *_args, **_kwargs: calls.append("load")),
            "bind_trusted_backend_brain": lambda *_args: None}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fault, *methods], type_ignores=[])), str(worker_path), "exec"), namespace)
        host = types.SimpleNamespace(brains={self.brain.brain_id: self.brain},
            _brain_id=lambda _params: self.brain.brain_id, _storage=lambda *_args: self.brain.engine_path.parent,
            _owner_lease=lambda *_args: calls.append("owner lease"),
            _discard_inline_generations=lambda *_args: calls.append("discard"),
            _clear_inline_staging=lambda *_args: calls.append("clear"),
            _release_owner_lease=lambda *_args: calls.append("release"))
        host._require_pending_idle_output_settled = types.MethodType(namespace["_require_pending_idle_output_settled"], host)
        root = types.ModuleType("omni_core"); root.__path__ = [str(worker_path.parent / "omni_core")]
        before = self.decoder.calls, self.saves, self.brain.counters["idle_cognition_cycles"]
        with patch.dict(sys.modules, {"omni_core": root, "omni_core.idle_output_custody": delivery}):
            for name in ("unload", "reload"):
                with self.assertRaises(namespace["RpcFault"]) as caught:
                    namespace[name](host, {}, None)
                self.assertEqual(caught.exception.code, -32021)
                self.assertEqual(caught.exception.data, {"outputDeliveryPending": True, "recoverable": True,
                    "sourcePreserved": True, "committed": True, "cognitionRepeated": False, "delivery": owner.target})
                self.assertIs(host.brains[self.brain.brain_id], self.brain)
                self.assertIs(self.brain.__dict__[delivery._SLOT], owner)
                self.assertEqual(calls, [])
            delivery.acknowledge_idle_output(self.brain, self.params(owner, receipt=True))
            with patch.object(self.brain, "close", lambda: calls.append("close"), create=True):
                result = namespace["unload"](host, {}, None)
        self.assertEqual(result, {"brainId": self.brain.brain_id, "unloaded": True})
        self.assertEqual(calls, ["discard", "close", "release"])
        self.assertEqual(host.brains, {})
        self.assertEqual(before, (self.decoder.calls, self.saves, self.brain.counters["idle_cognition_cycles"]))


if __name__ == "__main__": unittest.main()
