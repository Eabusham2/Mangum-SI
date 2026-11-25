"""Test-only controlled idle source over actual Worker transport methods.

No Worker/Brain/OmniDecoder constructor is invoked. The inherited fixture bans
the model constructors, supplies controlled logits and real parent/SQLite/RCC
custody. This is protocol composition, not learned-brain capability evidence.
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

import test_idle_output_custody as fixture


def main():
    repository, storage, shared = map(lambda value: Path(value).resolve(), sys.argv[1:4])
    case = fixture.IdleOutputCustodyCases()
    case.setUp()
    try:
        # The source owner is still the exact controlled fixture. Only its
        # test-owned parent directory and ledger are shared with the host.
        engine = storage / "engine"
        engine.mkdir(parents=True, exist_ok=True)
        case.brain.engine_path = engine
        case.brain.conversation.close()
        case.brain.conversation = fixture.base.ledger.NeuralConversationLedger(
            engine / "conversation.sqlite3", case.brain.brain_id)
        case.scope.callback(case.brain.conversation.close)
        native_ledger = fixture.base.lifecycle.capsule.ledger_module.SharedResourceLedger(shared)
        case.policy._shared_ledger_instance = native_ledger
        case.policy._shared_owner_registered = False
        case.policy.shared_ledger
        case.brain.metrics = lambda: {"fixture": True, "exactPythonFloat": 1.0}

        worker_path = repository / "engine" / "worker.py"
        tree = ast.parse(worker_path.read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        names = {"_send", "notify", "dispatch_control", "idle_speech_result_delivery", "idle_speech_result_receipt"}
        methods = [copy.deepcopy(node) for node in worker.body if isinstance(node, ast.FunctionDef) and node.name in names]
        for method in methods: method.decorator_list = []
        fault = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RpcFault")
        namespace = {"Any": Any, "Dict": Dict, "Optional": Optional, "json": json, "sys": sys, "Path": Path,
            "_STDOUT_LOCK": threading.Lock(), "LIVE_SENSORY_CONTROL": "enqueue_live_observation",
            "MCP_SAMPLING_CONTROLS": (), "EXACT_MEMORY_CONTROLS": ()}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fault, *methods], type_ignores=[])), str(worker_path), "exec"), namespace)
        root = types.ModuleType("omni_core")
        root.__path__ = [str(repository / "engine" / "omni_core")]
        sys.modules.update({"omni_core": root, "omni_core.idle_output_custody": fixture.delivery,
            "omni_core.idle_steering": fixture.base.steering})
        host, send = case.worker, namespace["_send"]
        host._send = send
        for name in names - {"_send"}: setattr(host, name, types.MethodType(namespace[name], host))
        commands = queue.Queue()
        thread_errors = []

        def error_response(request, error):
            code = getattr(error, "code", -32000)
            data = getattr(error, "data", None)
            value = {"code": code, "message": str(error)}
            if data is not None: value["data"] = data
            send({"jsonrpc": "2.0", "id": request.get("id"), "error": value})

        def read_commands():
            try:
                for line in sys.stdin:
                    request = json.loads(line)
                    if request.get("method") == "idle_output_receive_control":
                        try: send(host.dispatch_control(request))
                        except BaseException as error: error_response(request, error)
                    else: commands.put(request)
            except BaseException as error:
                thread_errors.append(error)
            finally: commands.put(None)

        reader = threading.Thread(target=read_commands, daemon=True)
        reader.start()
        text = " \nExact composed output 𐐀€\t"
        generated = False
        while True:
            request = commands.get()
            if request is None: break
            try:
                method, params, request_id = request["method"], request.get("params", {}), request["id"]
                host._active_request = (method, request_id)
                if method == "fixture_status":
                    owner = case.brain.__dict__.get(fixture.delivery._SLOT)
                    result = {"brainId": case.brain.brain_id, "storagePath": str(storage),
                        "forwardCalls": case.decoder.calls, "saves": case.saves,
                        "cycles": case.brain.counters["idle_cognition_cycles"], "messages": len(case.brain.messages),
                        "pending": owner is not None, "delivery": dict(owner.target) if owner is not None else None,
                        "lastReceipt": case.brain.__dict__.get(fixture.delivery._LAST)}
                elif method == "idle_cycle":
                    fixture.delivery.require_no_pending_idle_output(case.brain)
                    if generated: raise AssertionError("composition must never run another idle generation")
                    if params.get("brainId") != case.brain.brain_id or Path(params.get("storagePath", "")).resolve() != storage:
                        raise AssertionError("composition selected another test source")
                    generated = True
                    raw = text.encode("utf8")
                    case.decoder.byte_ids, case.decoder.eos_after = [value + 3 for value in raw], len(raw)
                    with fixture.base.steering.idle_request(host, case.brain, request_id) as direction:
                        result = fixture.idle.IdleSpeechSession(case.brain, case.continuation, handoff=direction).advance()
                elif method in ("idle_speech_result_delivery", "idle_speech_result_receipt"):
                    result = getattr(host, method)(params, request_id)
                else: raise AssertionError("fixture only accepts exact idle delivery/control/status methods")
                send({"jsonrpc": "2.0", "id": request_id, "result": result})
            except BaseException as error: error_response(request, error)
            finally: host._active_request = None
        if thread_errors: raise thread_errors[0]
    finally:
        case.doCleanups()


if __name__ == "__main__": main()
