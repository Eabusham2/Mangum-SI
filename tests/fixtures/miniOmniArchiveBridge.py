"""Generate/reopen disposable real native Mini owners for desktop archive tests."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import sys
import tempfile

import torch

from omni_core.brain import AdaptiveBrain
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.mini_creation_origin import copy_mini_application_origin
from omni_core.offload import MIB
from tests.engine.test_mini_descriptor_boundary import descriptor


def private_continuation(storage, phase):
    from worker import Worker

    worker, requested, turn = Worker(), False, "mini-archive-private-turn"

    def dispatch(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": method, "method": method,
            "accelerationEnabled": False,
            "params": {"brainId": storage.name, "storagePath": str(storage), **params}})["result"]

    def watch(message):
        nonlocal requested
        event = message["params"]
        progress = event.get("data") or {}
        if (phase == "pause" and not requested and event["type"] == "chat-cognition"
                and progress.get("phase") == "best-work" and progress.get("active") is True
                and progress.get("totalCandidateTokens", 0) > 0):
            requested = worker.dispatch_control({"jsonrpc": "2.0", "id": "pause", "method": "suspend_chat",
                "params": {"brainId": storage.name, "streamId": turn}})["result"]["requested"]

    worker._send = watch
    try:
        if phase == "pause":
            dispatch("load")
            saved = dispatch("chat", input="hi", maxNewTokens=5, seed=7, streamId=turn,
                             onlineLearning=False, toolObservationWaitMs=0)
            assert requested and saved["suspended"] and not saved["turnCommitted"]
            frontier = saved["resume"]
            assert frontier["phase"] == "native-private-search-boundary"
            assert dispatch("suspend_instance", expectedCheckpointId=frontier["checkpointId"])["unloaded"]
            return frontier
        cold = dispatch("instance_status")
        assert not cold["learnedRuntimeResident"] and cold["resumeCompatibility"] == {"compatible": True}
        dispatch("load")
        result = dispatch("resume_chat", checkpointId=cold["resume"]["checkpointId"], streamId=turn)
        assert result["turnCommitted"] and result["trace"]["best_work"]["searchActivated"]
        assert dispatch("chat_result_delivery_receipt", **{
            **result["chatDelivery"], "format": "omni-chat-result-delivery-receipt"})["retired"]
        return {"resume": cold["resume"], "text": result["text"]}
    finally:
        if storage.name in worker.brains:
            dispatch("unload")


phase, directory, *arguments = sys.argv[1:]
storage = Path(directory).resolve()
if phase in {"pause", "resume"}:
    print(json.dumps(private_continuation(storage, phase)))
    sys.exit(0)
if phase == "create":
    staging = tempfile.TemporaryDirectory(dir=storage.parent.parent)
    staged = Path(staging.name) / storage.name
    config = replace(OmniConfig.micro(liquid_steps=4), name=arguments[0], device="cpu",
                     storage_pool_bytes=64 * MIB, native_architecture=descriptor(), best_work_enabled=True,
                     best_work_exploration_branches=2)
    brain = construct_mini_application(storage.name, staged, config)
else:
    brain = AdaptiveBrain.load(storage, expected_brain_id=storage.name)
try:
    if phase == "create":
        brain.save()
        origin = copy_mini_application_origin(brain, brain.engine_path / "origin")
        brain._apply_supervised_dialogue("synthetic fixture", "ok")
        brain.memory.learn("synthetic archive recall cue", source_label="Mini archive fixture")
        brain.replay.append(torch.arange(32, dtype=torch.float32))
        brain.paged_working_memory.append(torch.arange(64, dtype=torch.float32) / 64, {"assemblyId": "mini-archive"})
        brain.conversation.append("message", [{"id": "mini-archive-message", "content": "fixture only"}])
        brain.save()
        assert brain.parameter_checksum() != origin["parameterChecksum"]
    elif phase == "mutate":
        brain._apply_supervised_dialogue("a different private cue", "no")
        brain.replay.append(torch.ones(32, dtype=torch.float32))
        brain.paged_working_memory.clear()
        brain.save()
    facts = {"checksum": brain.parameter_checksum(), "replayCount": len(brain.replay),
             "conversation": brain.conversation.payload_by_id("message", "mini-archive-message")}
    with torch.no_grad():
        logits = brain.decoder(torch.tensor([[3, 7, 19]]))["logits"]
    facts["logitsSha256"] = hashlib.sha256(logits.detach().numpy().tobytes()).hexdigest()
    facts["replay"] = brain.replay[0].tolist() if len(brain.replay) else None
    facts["coldPages"] = [brain.paged_working_memory.read(page, touch=False)[0].tolist()
                          for page in brain.paged_working_memory.page_ids()]
    facts["assemblies"] = sorted(item["id"] for item in brain.memory.assemblies)
    if phase == "create":
        facts["originChecksum"] = origin["parameterChecksum"]
    print(json.dumps(facts))
finally:
    brain.close()
if phase == "create":
    assert not (storage / "engine").exists()
    (staged / "engine").rename(storage / "engine")
    staging.cleanup()
