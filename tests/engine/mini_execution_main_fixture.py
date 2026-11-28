"""Create one disposable Mini checkpoint for the Main interop test only."""
from dataclasses import replace
from pathlib import Path
import sys

from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.offload import MIB
from tests.engine.test_mini_descriptor_boundary import descriptor
from worker import Worker


def main(storage):
    identity, turn = storage.name, "mini-main-private-search"
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
        native_architecture=descriptor(), best_work_enabled=True, best_work_exploration_branches=2)
    brain = construct_mini_application(identity, storage, config)
    try:
        brain.save()
    finally:
        brain.close()
    worker = Worker()
    stop_requested = False

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": method, "method": method, "accelerationEnabled": False,
            "params": {"brainId": identity, "storagePath": str(storage), **params}})["result"]

    def watch(message):
        nonlocal stop_requested
        notification = message["params"]
        progress = notification.get("data") or {}
        if (not stop_requested and notification["type"] == "chat-cognition" and progress.get("phase") == "best-work"
                and progress.get("active") is True and progress.get("totalCandidateTokens", 0) > 0):
            stop_requested = worker.dispatch_control({"jsonrpc": "2.0", "id": "suspend", "method": "suspend_chat",
                "params": {"brainId": identity, "streamId": turn}})["result"]["requested"]

    worker._send = watch
    try:
        dispatch("load")
        saved = dispatch("chat", input="hi", maxNewTokens=5, seed=7, streamId=turn,
            onlineLearning=False, toolObservationWaitMs=0)
        assert stop_requested and saved["suspended"] and not saved["turnCommitted"]
        frontier = saved["resume"]
        assert frontier["phase"] == "native-private-search-boundary"
        assert dispatch("suspend_instance", expectedCheckpointId=frontier["checkpointId"])["unloaded"]
    finally:
        if identity in worker.brains:
            dispatch("unload")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
