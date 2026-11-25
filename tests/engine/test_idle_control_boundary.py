"""Actual flags-only worker method, with no neural imports/worker constructor."""
import ast
from typing import Any, Dict
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "engine" / "worker.py"
TREE = ast.parse(SOURCE.read_text())
WORKER = next(node for node in TREE.body if isinstance(node, ast.ClassDef) and node.name == "Worker")


class IdleControlBoundaryCases(unittest.TestCase):
    def test_selected_handoff_status_uses_both_real_control_whitelists_and_file_only_handler(self):
        dispatch = next(node for node in WORKER.body if isinstance(node, ast.FunctionDef) and node.name == "dispatch_control")
        namespace = {"Any": Any, "Dict": Dict, "LIVE_SENSORY_CONTROL": "enqueue_live_observation",
            "MCP_SAMPLING_CONTROLS": (), "EXACT_MEMORY_CONTROLS": ()}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[dispatch], type_ignores=[])), str(SOURCE), "exec"), namespace)
        calls = []
        owner = SimpleNamespace(worker_role="neural", idle_speech_handoff_status=lambda params, request_id:
            calls.append((params, request_id)) or {"found": False})
        request = {"jsonrpc": "2.0", "id": "read-only-status", "method": "idle_speech_handoff_status", "params": {"exact": "source"}}
        result = namespace[dispatch.name](owner, request)
        self.assertEqual(result, {"jsonrpc": "2.0", "id": "read-only-status", "result": {"found": False}})
        self.assertEqual(calls, [(request["params"], request["id"])])
        transport = ast.parse(SOURCE.with_name("worker_transport.py").read_text())
        allowed = [node for node in ast.walk(transport) if isinstance(node, ast.Compare)
            and any(isinstance(operation, ast.In) for operation in node.ops)
            and any(isinstance(value, ast.Set) and any(isinstance(item, ast.Constant) and item.value == "idle_speech_steer"
                for item in value.elts) for value in node.comparators)]
        self.assertEqual(len(allowed), 1)
        self.assertTrue(any(isinstance(item, ast.Constant) and item.value == "idle_speech_handoff_status"
            for item in allowed[0].comparators[0].elts))

    def test_actual_flags_only_cancel_method_accepts_idle_without_neural_execution(self):
        method = next(node for node in WORKER.body if isinstance(node, ast.FunctionDef) and node.name == "request_cooperative_cancel")
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(SOURCE), "exec"), namespace)
        owner = SimpleNamespace(_active_request_lock=threading.Lock(),
            _active_request=("idle_cycle", "original-idle-request"), _cooperative_cancel=threading.Event())
        self.assertTrue(namespace[method.name](owner))
        self.assertTrue(owner._cooperative_cancel.is_set())
        owner._cooperative_cancel.clear()
        owner._active_request = ("workspace", "not-mutable")
        self.assertFalse(namespace[method.name](owner))
        self.assertFalse(owner._cooperative_cancel.is_set())

    def test_dispatch_also_registers_idle_as_the_actual_cooperative_request_owner(self):
        dispatch = next(node for node in WORKER.body if isinstance(node, ast.FunctionDef) and node.name == "dispatch")
        assignment = next(node for node in ast.walk(dispatch) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "cooperatively_cancellable" for target in node.targets))
        evaluate = compile(ast.fix_missing_locations(ast.Expression(body=assignment.value)), str(SOURCE), "eval")
        self.assertTrue(eval(evaluate, {"method": "idle_cycle", "SPARSE_READ_METHODS": ()}))
        self.assertFalse(eval(evaluate, {"method": "workspace", "SPARSE_READ_METHODS": ()}))

