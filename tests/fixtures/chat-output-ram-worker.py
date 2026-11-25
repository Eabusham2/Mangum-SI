"""Constructor-forbidden actual output/RAM protocol host, not a learned brain.

The retained Tensor and committed native turn are the existing synthetic
custody fixture. Worker numeric memory reading is deliberately inert; Main
uses a real OS process collector independently after explicit RAM review.
"""
import ast
import copy
import importlib
import json
from pathlib import Path
import queue
import sys
import threading
import types
from typing import Any, Dict, Optional

import test_chat_output_custody as fixture


def main():
    repository, storage, shared = (Path(value).resolve() for value in sys.argv[1:4])
    case = fixture.ChatOutputMaterializationCases(); case.setUp()
    try:
        case.scope.leave()
        case.path = storage / "engine"; case.path.mkdir(parents=True, exist_ok=True)
        case.brain.engine_path = case.path
        case.policy._shared_ledger_instance = fixture.ledger_module.SharedResourceLedger(shared)
        case.policy._shared_owner_registered = False
        case.policy.shared_storage_pool_bytes = fixture.offload.GIB
        case.policy.shared_ledger
        output = fixture.output
        wire = importlib.import_module(fixture.PACKAGE + ".chat_output_wire")
        ram = importlib.import_module(fixture.PACKAGE + ".chat_output_ram")
        worker_path = repository / "engine" / "worker.py"
        tree = ast.parse(worker_path.read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        names = {"_send", "dispatch_control", "chat_output_ram_source", "chat_output_review_ram", "chat_output_resume",
            "chat_result_delivery", "chat_result_delivery_receipt"}
        methods = [copy.deepcopy(node) for node in worker.body if isinstance(node, ast.FunctionDef) and node.name in names]
        for method in methods: method.decorator_list = []
        fault = copy.deepcopy(next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RpcFault"))
        namespace = {"Any": Any, "Dict": Dict, "Optional": Optional, "json": json, "sys": sys, "Path": Path,
            "_STDOUT_LOCK": threading.Lock(), "LIVE_SENSORY_CONTROL": "enqueue_live_observation", "MCP_SAMPLING_CONTROLS": (), "EXACT_MEMORY_CONTROLS": ()}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fault, *methods], type_ignores=[])), str(worker_path), "exec"), namespace)
        root = types.ModuleType("omni_core"); root.__path__ = [str(repository / "engine" / "omni_core")]
        sys.modules.update({"omni_core": root, "omni_core.chat_output_custody": output,
            "omni_core.chat_output_wire": wire, "omni_core.chat_output_ram": ram})
        host, send = case.worker, namespace["_send"]
        for name in names - {"_send"}: setattr(host, name, types.MethodType(namespace[name], host))
        commands, errors = queue.Queue(), []

        def error_response(request, error):
            value = {"code": getattr(error, "code", -32021), "message": str(error)}
            if getattr(error, "data", None) is not None: value["data"] = error.data
            send({"jsonrpc": "2.0", "id": request.get("id"), "error": value})

        def read_commands():
            try:
                for line in sys.stdin:
                    request = json.loads(line)
                    if request.get("method") == "chat_output_receive_control":
                        try: send(host.dispatch_control(request))
                        except BaseException as error: error_response(request, error)
                    else: commands.put(request)
            except BaseException as error: errors.append(error)
            finally: commands.put(None)

        threading.Thread(target=read_commands, daemon=True).start()
        built, original_result_id, original_tensor = 0, None, id(case.generated)
        while True:
            request = commands.get()
            if request is None: break
            method, request_id, params = request["method"], request["id"], request.get("params", {})
            host._active_request = method, request_id
            try:
                if method == "fixture_status":
                    owner = case.brain.__dict__.get(output._DELIVERY_SLOT)
                    result = {"brainId": case.brain.brain_id, "syntheticTurnsBuilt": built, "tensorIdentity": id(case.generated),
                        "sameTensor": id(case.generated) == original_tensor, "originalResultIdentity": original_result_id,
                        "currentResultIdentity": id(case.scope.result) if case.scope.active and case.scope.result is not None else None,
                        "pending": case.scope.active, "bodyRetained": owner is not None,
                        "policyShare": case.policy.configured_system_ram_share_percent, "policyIdentity": id(case.policy)}
                elif method == "chat":
                    if built: raise AssertionError("same original output must never create another synthetic turn")
                    case.scope = output.issue_chat_output_request(host, case.brain, request_id,
                        turn_id="logical-turn", input_sha256=case.input_sha)
                    case.scope.prepare_source_reader()
                    result, _native = case.completed(" \nOriginal reviewed output 𐐀€\t")
                    built += 1; original_result_id = id(result)
                    output.issue_chat_output_result(case.scope, result)
                    raise AssertionError("the deliberately small initial ledger ceiling must deny the body")
                elif method in names - {"_send", "dispatch_control"}:
                    result = getattr(host, method)(params, request_id)
                elif method == "shutdown":
                    send({"jsonrpc": "2.0", "id": request_id, "result": {"stopped": True}}); break
                else: raise AssertionError("fixture accepts only exact output/RAM metadata methods")
                send({"jsonrpc": "2.0", "id": request_id, "result": result})
            except BaseException as error:
                error_response(request, error)
            finally: host._active_request = None
        if errors: raise errors[0]
    finally: case.stack.close()


if __name__ == "__main__": main()
