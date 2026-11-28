"""Closed paused-manifest identity checks, with no neural construction."""
from copy import deepcopy
from contextlib import nullcontext
from hashlib import sha256

import pytest

from omni_core.activity_clock import ActivityClock
from omni_core.mini_connected_execution_selection import (
    FIELD, FORMAT, _canonical, mini_connected_execution_neural_files,
    mini_connected_execution_source, require_mini_connected_execution_manifest,
)
from omni_core.mini_connected_paused_identity import rebind_mini_pause_identity, stage_rebound_mini_pause


def _map(**values):
    return {"kind": "map", "entries": [[key, item] for key, item in values.items()]}


def _list(*items):
    return {"kind": "list", "items": list(items)}


def _encode(value):
    if type(value) is dict:
        return _map(**{key: _encode(item) for key, item in value.items()})
    if type(value) is list:
        return _list(*(_encode(item) for item in value))
    return value


def _fixtures():
    def receipt(path, digit):
        return {"path": path, "bytes": 100, "sha256": digit * 64}

    source = {"format": "omni-mini-connected-engine", "brain_id": "old-owner",
              "architectureSha256": "a" * 64, "selectedLinkBank": receipt("old-bank", "a"),
              "selectedRegions": [{"order": 0, "core": receipt("learned-core", "b"), "activity": receipt("learned-activity", "c")}],
              "applicationState": {"conversation": receipt("old-conversation", "d")}}
    destination = {**source, "brain_id": "new-owner", "architectureSha256": "e" * 64,
                   "selectedLinkBank": receipt("new-bank", "e"),
                   "applicationState": {"conversation": receipt("new-conversation", "f")}}
    binding = {"brainId": "old-owner", "turnId": "turn", "attentionEpoch": 0,
               "connectedMiniSourceSha256": mini_connected_execution_source(source),
               "connectedMiniRuntimeSha256": "1" * 64}
    binding_id = sha256(_canonical(binding)).hexdigest()
    checkpoint = "2" * 32
    journal = {"format": "omni-core-delta-resume-1", "bindingId": binding_id, "owners": [],
               "parallelTopology": [], "sparseContainers": [],
               "files": {key: {"bytes": 100, "sha256": "e" * 64} for key in ("changed.sqlite", "controls.safetensors")}}
    clock = ActivityClock()
    clock.pause()
    clean = "Keep this exact text."
    input_sha = sha256(clean.encode()).hexdigest()
    learned_input = {"turnId": "turn", "inputSha256": input_sha, "humanMessageId": "human", "attentionEpoch": 0}
    manifest = {
        "format": "omni-native-execution-checkpoint", "version": 2, "brainId": "old-owner", "status": "suspended",
        "phase": "single-pass", "backend": "cpu", "minimumContextTokens": 2048, "checkpointId": checkpoint,
        "binding": binding, "bindingId": binding_id,
        "frontier": {"checkpointId": checkpoint, "turnId": "turn", "phase": "native-text-token-boundary",
                     "exactSupportedResume": True, "inputSha256": input_sha, "publishedTokens": 1, "sampledTokens": 1},
        "worker": {"brainId": "old-owner", "turnId": "turn", "publishedText": "Text", "actions": [],
                   "lastStreamSequence": 1, "imaginationGrant": "off",
                   "inbox": {"format": "omni-chat-observation-frontier", "version": 2, "brainId": "old-owner",
                             "turnId": "turn", "expected": {}, "seen": [], "awaiting": [], "pending": [],
                             "receipts": {}, "waitSeconds": 0}},
        "presentation": {"input": clean, "publishedText": "Text", "actions": [], "inputReceipt": learned_input},
        "files": {},
        "payload": _map(activityClock=_map(**clock.snapshot()),
                        context=_map(admitted_input=_map(**learned_input), normalized_tools=_list()),
                        cursor={"kind": "generation", "fields": _map(resumed_conditioning=None,
                                exact_context_tokens=None, exact_context_proof=None,
                                pending_activity=None, metadata=_map())},
                        continuation=_map(phase="single-pass", ledger=_map(turnId="turn", actions=_map()),
                                          initialActions=_list())),
        "journal": {"format": journal["format"], "bindingId": binding_id, "ownerCount": 0,
                    "manifestSha256": sha256(_canonical(journal)).hexdigest(), "bytes": 200 + len(_canonical(journal))},
        "neuralFiles": mini_connected_execution_neural_files(source),
    }
    _seal(source, manifest)
    return source, destination, manifest, journal, learned_input


def _seal(root, manifest):
    raw = _canonical(manifest)
    root[FIELD] = {"format": FORMAT, "version": 1, "checkpointId": manifest["checkpointId"], "turnId": "turn",
                   "manifestSha256": sha256(raw).hexdigest(), "bytes": len(raw),
                   "sourceRootSha256": mini_connected_execution_source(root)}


def test_rebinds_one_effect_free_pause_to_exact_selected_new_root_without_altering_payload():
    source, destination, paused, journal, accepted = _fixtures()
    original = deepcopy((source, destination, paused, journal))
    root, checkpoint, diagnostics = rebind_mini_pause_identity(source, destination, paused, journal, accepted)
    assert require_mini_connected_execution_manifest(root, checkpoint) == checkpoint
    assert checkpoint["worker"]["inbox"]["brainId"] == "new-owner"
    assert checkpoint["payload"] == paused["payload"]
    assert checkpoint["presentation"] == paused["presentation"]
    assert diagnostics["bindingId"] == checkpoint["bindingId"] != paused["bindingId"]
    assert diagnostics["files"] == journal["files"]
    assert (source, destination, paused, journal) == original


@pytest.mark.parametrize("defect", ["tool", "capture", "receipt", "geometry", "diagnostic"])
def test_refuses_unsupported_or_changed_pause_before_rebinding(defect):
    source, destination, paused, journal, accepted = _fixtures()
    if defect == "tool":
        paused["worker"]["inbox"]["pending"].append({"toolId": "fixture"})
    elif defect == "capture":
        paused["payload"]["entries"][2][1]["fields"]["entries"][0][1] = _map()
    elif defect == "receipt":
        accepted = {**accepted, "humanMessageId": "other"}
    elif defect == "geometry":
        destination["selectedRegions"] = []
    else:
        journal["bindingId"] = "9" * 64
    _seal(source, paused)
    with pytest.raises(ValueError):
        rebind_mini_pause_identity(source, destination, paused, journal, accepted)


def test_copies_sealed_paused_payload_and_rejects_a_substituted_member(tmp_path, monkeypatch):
    source, destination, paused, journal, accepted = _fixtures()
    payloads = {"t-0.safetensors": b"synthetic cursor fixture",
                "diagnostic/changed.sqlite": b"synthetic journal",
                "diagnostic/controls.safetensors": b"synthetic controls"}
    engine, rebound_engine, refused_engine = (tmp_path / name for name in ("original", "rebound", "refused"))
    capsule = f".execution/{paused['checkpointId']}"
    for name, data in payloads.items():
        path = engine / capsule / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        receipt = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
        if "/" in name:
            journal["files"][name.split("/")[1]] = receipt
        else:
            paused["files"][name] = receipt
    journal_raw = _canonical(journal)
    (engine / capsule / "diagnostic/manifest.json").write_bytes(journal_raw)
    paused["journal"].update(manifestSha256=sha256(journal_raw).hexdigest(),
                             bytes=len(journal_raw) + sum(item["bytes"] for item in journal["files"].values()))
    _seal(source, paused)
    (engine / capsule / f"m-{source[FIELD]['manifestSha256']}.json").write_bytes(_canonical(paused))

    class FileBudget:
        def reserve_ram(self, _amount, _label):
            return nullcontext()

        def require_disk(self, _amount, _label):
            pass

    # The application-image lookup is separate from the sealed file transfer
    # under test; its outcome is the exact canonical pre-checked input.
    monkeypatch.setattr("omni_core.mini_connected_paused_identity._accepted_from_image", lambda *_: accepted)
    rebound = stage_rebound_mini_pause(engine, rebound_engine, source, destination, FileBudget(), None)
    assert rebound[FIELD]["manifestSha256"] != source[FIELD]["manifestSha256"]
    for name, data in payloads.items():
        assert (rebound_engine / capsule / name).read_bytes() == data
    (engine / capsule / "t-0.safetensors").write_bytes(b"x" * len(payloads["t-0.safetensors"]))
    with pytest.raises(ValueError, match="checksum"):
        stage_rebound_mini_pause(engine, refused_engine, source, destination, FileBudget(), None)
    assert not list(refused_engine.rglob("m-*.json"))


def test_rebinds_already_consumed_readonly_tool_without_restoring_a_pending_effect():
    from omni_core.ultra_inherited_tool_timing import observation_identity

    source, destination, paused, journal, accepted = _fixtures()
    action = "a" * 32
    proposal = {"kind": "tool", "toolId": "utility.calculate", "action": "evaluate",
                "actionId": action, "arguments": {"expression": "1+1"}}
    receipt = {"format": "omni-chat-tool-observation-v1", "brainId": "old-owner", "turnId": "turn",
               "neuralActionId": action, "actionEventId": "step", "executionId": "calculation",
               "toolId": proposal["toolId"], "action": proposal["action"], "completedAt": "2026-11-27T12:00:00Z",
               "payloadSha256": "f" * 64}
    old_id = receipt["observationId"] = observation_identity(receipt)
    used = {key: value for key, value in receipt.items() if key not in ("brainId", "turnId", "format")}
    used.update(nativeDecodingUsed=True, generationStep=0, tokenOffset=0)
    paused["worker"]["actions"] = paused["presentation"]["actions"] = [proposal]
    paused["worker"]["inbox"].update(expected={action: [proposal["toolId"], proposal["action"]]},
                                    seen=[old_id], receipts={old_id: receipt})
    payload = dict(paused["payload"]["entries"])
    context = dict(payload["context"]["entries"])
    context["normalized_tools"] = _encode([{"id": proposal["toolId"], "actions": [proposal["action"]], "grant": "auto"}])
    payload["context"] = _map(**context)
    cursor = dict(payload["cursor"]["fields"]["entries"])
    cursor["metadata"] = _encode({"last_generation_observations": [used], "last_generation_tool_observations": [used]})
    payload["cursor"]["fields"] = _map(**cursor)
    payload["continuation"] = _encode({"phase": "single-pass", "ledger": {"turnId": "turn", "actions": {action: proposal}},
                                        "initialActions": [], "activity": {"cue": None, "decisionIndex": 1}})
    paused["payload"] = _map(**payload)
    _seal(source, paused)
    root, checkpoint, _ = rebind_mini_pause_identity(source, destination, paused, journal, accepted)
    assert require_mini_connected_execution_manifest(root, checkpoint) == checkpoint
    inbox = checkpoint["worker"]["inbox"]
    assert inbox["pending"] == inbox["awaiting"] == []
    new_id, = inbox["seen"]
    assert new_id != old_id
    assert inbox["receipts"][new_id] == {**receipt, "brainId": "new-owner", "observationId": new_id}
    assert checkpoint["presentation"]["actions"] == [proposal]
