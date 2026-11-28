"""Cross-language test transport; only the temporary Main ledger carries authority."""
import json
import os
from pathlib import Path
import sys

from worker import Worker


storage = Path(sys.argv[1])
brain_id = storage.name
worker = Worker()
worker._send = lambda _message: None


def rpc(method, request_id, params):
    return worker.dispatch({"jsonrpc": "2.0", "id": request_id, "method": method,
        "accelerationEnabled": False, "params": {"brainId": brain_id, "storagePath": str(storage), **params}})["result"]


print(json.dumps({"ready": True, "workerPid": os.getpid()}), flush=True)
try:
    for command in sys.stdin:
        value = json.loads(command)
        try:
            loaded = rpc("load", value["requestId"], value.get("params", {}))
            brain = worker.brains[brain_id]
            payer = brain.resource_policy
            assert payer.execution_device == "cpu" and payer.shared_resource_owner_id == brain_id
            assert not payer.include_accelerator_memory and payer.probe_path == storage / "engine"
            assert brain._mini_connected_mount.request.plan.scratch_bytes == 0
            assert rpc("unload", "fixture-unload", {})["unloaded"] is True
            print(json.dumps({"ok": True, "connected": loaded["connectedMini"], "poolBytes": payer.shared_storage_pool_bytes}), flush=True)
        except Exception as error:
            print(json.dumps({"ok": False, "message": str(error)}), flush=True)
finally:
    worker.shutdown({}, None)
