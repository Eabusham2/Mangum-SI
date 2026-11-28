"""Emit one actual retained Worker chat body, keeping Worker ownership live."""
from base64 import b64encode
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from omni_core.chat_output_custody import chat_output_wire_source
from tests.engine.test_mini_connected_chat_input import _load
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import Worker


root = Path(sys.argv[1]).resolve(strict=True)
originals = parents.__wrapped__(SimpleNamespace(mktemp=lambda name: root / name))
storage, policy, _, _, roots = selected_minis.__wrapped__(root, originals)
worker = Worker()
worker._send = lambda _message: None
try:
    brain = _load(worker, storage, policy, roots[storage / "engine" / "brain.json"])
    brain.config.best_work_enabled = False
    print(json.dumps({"storage": str(storage), "workerPid": os.getpid(), "brainId": storage.name}), flush=True)
    if sys.stdin.readline() != "chat\n":
        raise ValueError("Fixture needs its live Main grant before ordinary chat")
    message = worker.dispatch({"jsonrpc": "2.0", "id": "original-mini-output", "method": "chat", "accelerationEnabled": False,
        "params": {"brainId": storage.name, "storagePath": str(storage), "input": "hi", "maxNewTokens": 1, "seed": 7,
            "streamId": "selected-mini-output", "onlineLearning": False, "toolObservationWaitMs": 0}})
    with chat_output_wire_source(message) as source:
        assert source is not None and message["result"]["turnCommitted"] is True
        receipt = rpc(worker, storage, "chat_receipt", turnId=source.target["turnId"], inputSha256=source.target["inputSha256"], minimumInferenceCount=0)
        print(json.dumps({"storage": str(storage), "workerPid": os.getpid(), "body": b64encode(source.body).decode("ascii"),
            "recoveryReceipt": receipt,
            "begin": {"format": "omni-chat-output-receive", "version": 1, "phase": "begin", "requestId": source.request_id,
                     "delivery": source.target, "bodyBytes": len(source.body), "bodyRawSha256": source.body_raw_sha256}}), flush=True)
    sys.stdin.readline()
    delivered = rpc(worker, storage, "chat_result_delivery_receipt", **{
        **message["result"]["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})
    assert delivered["retired"] is True
    assert rpc(worker, storage, "unload")["unloaded"] is True
finally:
    worker.shutdown({}, None)
