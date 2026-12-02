"""Constructor-free Root history and replay evidence contracts."""
from copy import deepcopy
from hashlib import sha256

import pytest

from omni_core.mini_connected_expert_growth_state import (
    advance_mini_connected_expert_growth, checked_mini_connected_expert_growth,
    mini_connected_expert_replay_evidence,
)


def _wire():
    return {"format": "omni-mini-connected-expert-growth", "version": 1, "noveltyStreak": 2,
            "regions": [{"parentRootSha256": "a" * 64, "retainedExpertCount": 1},
                        {"parentRootSha256": "b" * 64, "retainedExpertCount": 3}],
            "births": [{"regionIndex": 1, "expertIndex": 3, "evidenceSha256": "d" * 64}]}


def test_exact_retained_frontiers_and_one_append():
    old = checked_mini_connected_expert_growth(_wire(), parent_roots=("a" * 64, "b" * 64), retained_counts=(1, 3))
    assert old.current_counts == (1, 4)
    new = advance_mini_connected_expert_growth(old, novelty_streak=0, birth=(0, "f" * 64))
    assert new.current_counts == (2, 4)
    assert new.to_wire()["births"] == _wire()["births"] + [{"regionIndex": 0, "expertIndex": 1, "evidenceSha256": "f" * 64}]


@pytest.mark.parametrize("damage", ["wrong-parent", "invented-retained", "skipped-ordinal", "reuse-event", "boolean-streak"])
def test_inexact_growth_never_grants_an_overlay(damage):
    value = deepcopy(_wire())
    if damage == "wrong-parent": value["regions"][0]["parentRootSha256"] = "e" * 64
    elif damage == "invented-retained": value["regions"][0]["retainedExpertCount"] = 2
    elif damage == "skipped-ordinal": value["births"][0]["expertIndex"] = 4
    elif damage == "reuse-event": value["births"].append({"regionIndex": 1, "expertIndex": 4, "evidenceSha256": "d" * 64})
    else: value["noveltyStreak"] = True
    with pytest.raises(ValueError, match="Connected Mini"):
        checked_mini_connected_expert_growth(value, parent_roots=("a" * 64, "b" * 64), retained_counts=(1, 3))


def _app_replay():
    provenance = {"kind": "mcp-app", "sourceBrainId": "historical-parent", "serverId": "server-a",
        "serverLabel": "Reviewed app", "endpoint": "https://example.invalid/mcp", "resourceUri": "app://receipt",
        "artifactId": "artifact-a", "originalCallBrainId": "historical-parent", "toolId": "reports",
        "reviewId": "review-a", "observationId": "observed-a", "streamId": "stream-a", "ordinal": 1,
        "captureSha256": "a" * 64, "recordSha256": "b" * 64, "dataSha256": "c" * 64,
        "nativeFrontierSha256": "d" * 64, "inputSha256": "e" * 64}
    return {"jobId": "f" * 64, "evidenceRole": "mcp-app", "turnId": "app-observed-a", "inputSha256": "e" * 64,
            "inputProvenance": provenance}


def test_app_replay_expert_birth_keeps_its_original_event_on_fork():
    record = _app_replay()
    wire = b"omni-mini-connected-expert-replay-v1\x00mcp-app\x00app-observed-a\x00" + b"e" * 64
    expected = sha256(wire).hexdigest()
    assert mini_connected_expert_replay_evidence(record) == expected
    assert mini_connected_expert_replay_evidence({**record, "jobId": "0" * 64}) == expected


@pytest.mark.parametrize("damage", ["missing", "wrong-hash", "wrong-observation", "false-human", "invalid-owner"])
def test_app_replay_expert_birth_rejects_unbound_provenance(damage):
    record = _app_replay()
    if damage == "missing": del record["inputProvenance"]
    elif damage == "wrong-hash": record["inputProvenance"]["inputSha256"] = "c" * 64
    elif damage == "wrong-observation": record["turnId"] = "app-another"
    elif damage == "false-human": record["evidenceRole"] = "human"
    else: record["inputProvenance"]["sourceBrainId"] = "not:a-mini"
    with pytest.raises(ValueError):
        mini_connected_expert_replay_evidence(record)
