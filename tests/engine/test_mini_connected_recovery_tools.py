from copy import deepcopy
from hashlib import sha256

from omni_core.mini_connected_recovery_tools import certify_settled_read_only_tools


def test_settled_utility_recovery_requires_an_exact_already_used_receipt():
    brain, turn, action = "brain-a", "turn-a", "a" * 32
    receipt = {"format": "omni-chat-tool-observation-v1", "brainId": brain, "turnId": turn,
        "neuralActionId": action, "actionEventId": "action-1", "executionId": "tool-run-1",
        "toolId": "utility.calculate", "action": "evaluate", "completedAt": "2026-11-27T12:00:00Z",
        "payloadSha256": sha256(b'{"output":2,"outputPresent":true}').hexdigest()}
    receipt["observationId"] = sha256("\0".join(receipt.values()).encode()).hexdigest()
    key = receipt["observationId"]
    proposal = {"kind": "tool", "toolId": "utility.calculate", "action": "evaluate", "actionId": action,
        "arguments": {"expression": "1+1"}}
    worker = {"brainId": brain, "turnId": turn, "actions": [proposal], "inbox": {
        "format": "omni-chat-observation-frontier", "version": 2, "brainId": brain, "turnId": turn,
        "awaiting": [], "pending": [], "expected": {action: ["utility.calculate", "evaluate"]},
        "seen": [key], "receipts": {key: receipt}}}
    manifest = {"phase": "single-pass", "binding": {}, "worker": worker}
    used = {name: value for name, value in receipt.items() if name not in ("brainId", "turnId", "format")}
    used.update(nativeDecodingUsed=True, generationStep=3, tokenOffset=3)
    metadata = {"last_generation_tool_observations": [used], "last_generation_observations": [used],
        "last_generation_sensory_observations": [], "last_generation_exact_memory_context": []}
    proof = certify_settled_read_only_tools(manifest, metadata, brain, turn)
    assert proof is not None and proof.action_ids == {action}
    assert proof.matches_final_trace({"proposed_action_kinds": ["tool"], "tool_observations_used": [used], "sensory_observations_used": []})
    assert not proof.matches_final_trace({"proposed_action_kinds": ["tool"], "tool_observations_used": [used, used], "sensory_observations_used": []})

    changed = deepcopy(manifest)
    changed["worker"]["inbox"]["receipts"][key]["payloadSha256"] = "b" * 64
    assert certify_settled_read_only_tools(changed, metadata, brain, turn) is None
    assert certify_settled_read_only_tools(manifest, {**metadata, "last_generation_observations": []}, brain, turn) is None
    changed = deepcopy(manifest)
    changed["worker"]["actions"][0]["parentPonderActionId"] = "c" * 32
    assert certify_settled_read_only_tools(changed, metadata, brain, turn) is None
