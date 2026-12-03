"""Actual issued native-ledger custodian through the real Worker._send body.

Synthetic completed turns, no sampled inference/model constructors/root save
or Main receipt claim. Reuses setup only, never reruns its existing tests.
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
from typing import Any, Dict
import unittest
from unittest.mock import patch

from test_chat_output_custody import output, PACKAGE
import test_chat_output_custody as _fixture_chat_output_custody

wire = importlib.import_module(PACKAGE + ".chat_output_wire")


class ChatOutputWirePositive(unittest.TestCase):
    setUp = _fixture_chat_output_custody.ChatOutputMaterializationCases.setUp
    completed = _fixture_chat_output_custody.ChatOutputMaterializationCases.completed
    params = _fixture_chat_output_custody.ChatOutputMaterializationCases.params

    def sender(self):
        path = Path(__file__).resolve().parents[2] / "engine" / "worker.py"
        tree = ast.parse(path.read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        send = copy.deepcopy(next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "_send"))
        send.decorator_list = []
        fault = copy.deepcopy(next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RpcFault"))
        lock = threading.Lock()
        namespace = {"Any": Any, "Dict": Dict, "json": json, "sys": sys, "_STDOUT_LOCK": lock}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fault, send], type_ignores=[])), str(path), "exec"), namespace)
        root = types.ModuleType("omni_core"); root.__path__ = [str(path.parent / "omni_core")]
        self.stack.enter_context(patch.dict(sys.modules, {"omni_core": root, "omni_core.chat_output_wire": wire,
            "omni_core.chat_output_custody": output}))
        return namespace[send.name], namespace["RpcFault"], lock

    def stream(self, lock, status="ready"):
        case = self
        class Binary:
            def __init__(self):
                self.value, self.pending = io.BytesIO(), bytearray()
                self.lengths, self.frames, self.threads, self.errors, self.unlocked = [], [], [], [], []
            def write(self, part):
                self.lengths.append(len(part)); self.value.write(part); self.pending.extend(part)
                return len(part)
            def flush(self):
                while b"\n" in self.pending:
                    line, _, rest = self.pending.partition(b"\n"); self.pending = bytearray(rest)
                    params = json.loads(line)["params"]; self.frames.append(params)
                    if params["phase"] != "begin": continue
                    control = {**params, "phase": "control", "receiveId": "7" * 32, "status": status}
                    def offer():
                        acquired = lock.acquire(timeout=2.0); self.unlocked.append(acquired)
                        try:
                            foreign = types.SimpleNamespace(worker_role="neural", brains={case.brain.brain_id: case.brain})
                            with case.assertRaisesRegex(ValueError, "waiting Worker/result owner"):
                                wire.offer_chat_output_receive(foreign, control)
                            ack = wire.offer_chat_output_receive(case.worker, control)
                            case.assertEqual(ack["status"], "requested")
                        except BaseException as error:
                            self.errors.append(error)
                            # An assertion must not leave the neural test thread
                            # waiting forever for a flags-only receive decision.
                            wire.offer_chat_output_receive(case.worker, control)
                        finally:
                            if acquired: lock.release()
                    thread = threading.Thread(target=offer); self.threads.append(thread); thread.start()
            def finish(self):
                for thread in self.threads: thread.join(timeout=3.0)
                case.assertTrue(all(not thread.is_alive() for thread in self.threads))
                if self.errors: raise self.errors[0]
        binary = Binary()
        return types.SimpleNamespace(buffer=binary), binary

    def test_issued_original_body_uses_bounded_actual_send_and_flags_thread_without_stdout_lock(self):
        text = "€a\n" * 2048
        result, _ledger = self.completed(text)
        owner = output.issue_chat_output_result(self.scope, result)
        send, _fault, lock = self.sender(); stream, binary = self.stream(lock)
        with patch.object(sys, "stdout", stream):
            send({"jsonrpc": "2.0", "id": "actual-raw-rpc", "result": result})
        binary.finish()
        self.assertEqual(binary.unlocked, [True]); self.assertTrue(all(size <= 32768 for size in binary.lengths))
        begin, end = binary.frames[0], binary.frames[-1]
        self.assertEqual((begin["phase"], end["phase"]), ("begin", "end"))
        chunks = [row for row in binary.frames if row["phase"] == "chunk"]
        self.assertGreaterEqual(len(chunks), 2)
        body = b"".join(base64.b64decode(row["dataBase64"]) for row in chunks)
        self.assertIs(owner.body, owner._body); self.assertEqual(body, owner.body)
        self.assertEqual(hashlib.sha256(body).hexdigest(), begin["bodyRawSha256"])
        self.assertEqual(json.loads(body)["message"]["content"], text)
        self.assertEqual(json.loads(body)["actions"], result["actions"]); self.assertIn(b'"float":1.0', body)
        self.assertTrue(owner.active); self.assertFalse(wire._WAITING); self.assertFalse(wire._RETIREMENTS)
        output.acknowledge_chat_output(self.brain, self.params(owner.target, True))
        self.assertFalse(owner.active)

    def test_denied_main_receive_keeps_same_body_then_actual_serial_retry_changes_only_wire_rpc(self):
        result, _ledger = self.completed("exact denied source\n€")
        owner = output.issue_chat_output_result(self.scope, result); body, target = owner.body, owner.target
        send, fault, lock = self.sender(); denied, first = self.stream(lock, "denied")
        with patch.object(sys, "stdout", denied), self.assertRaises(fault) as failed:
            send({"jsonrpc": "2.0", "id": "actual-raw-rpc", "result": result})
        first.finish()
        self.assertEqual(failed.exception.code, -32021); self.assertTrue(failed.exception.data["chatOutputDeliveryPending"])
        self.assertEqual(failed.exception.data["delivery"], target); self.assertIs(owner.body, body)
        self.assertEqual([row["phase"] for row in first.frames], ["begin"])
        self.assertTrue(owner.active); self.assertFalse(wire._WAITING)
        retry = output.retry_chat_output(self.brain, self.params(target), "retry-raw-rpc")
        ready, second = self.stream(lock)
        with patch.object(sys, "stdout", ready):
            send({"jsonrpc": "2.0", "id": "retry-raw-rpc", "result": retry})
        second.finish()
        self.assertEqual(second.frames[0]["requestId"], "retry-raw-rpc")
        self.assertEqual(second.frames[0]["delivery"]["originalRequestId"], "actual-raw-rpc")
        self.assertEqual(b"".join(base64.b64decode(row["dataBase64"]) for row in second.frames if row["phase"] == "chunk"), body)
        self.assertIs(owner.body, body); self.assertFalse(wire._WAITING); self.assertFalse(wire._RETIREMENTS)
        output.acknowledge_chat_output(self.brain, self.params(target, True))


if __name__ == "__main__":
    unittest.main()
