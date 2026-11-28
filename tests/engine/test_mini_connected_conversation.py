from importlib.util import find_spec
from shutil import copytree

import pytest

from omni_core.brain import AdaptiveBrain
from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.persistence import atomic_write_json
from omni_core.unlearning_fence import SourceCleanupRequired, marker_for
from omni_core.unlearning_ledger import apply_redactions, prepare_redactions, record_learning_exclusions
from tests.engine.test_mini_connected_sources import _raw_sha, parents, policy
from tests.engine.test_unlearning_fence import fence_for, message_selection


_REMOVED = "fixture partly removed text, retain the other side"
_INELIGIBLE = "fixture visible but explicitly barred from learning"
_SHARED = {"id": "shared-message", "role": "human", "content": "fixture shared exactly", "created_at": "2026-01-01"}


@pytest.fixture
def history(tmp_path, parents, policy, monkeypatch):
    installation = tmp_path / "installation-policy"
    installation.mkdir()
    monkeypatch.setenv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", str(installation))
    sources = []
    for index, (parent, *_rest) in enumerate(parents):
        storage = tmp_path / ("parent-copy-" + str(index)) / parent["brainId"]
        copytree(parent["enginePath"], storage / "engine")
        brain = AdaptiveBrain.load(storage, expected_brain_id=parent["brainId"])
        try:
            ledger = brain.conversation
            ledger.append("message", [_SHARED])
            if index == 0:
                ledger.append("message", [{"id": "removed", "role": "human", "content": _REMOVED},
                    {"id": "excluded", "role": "human", "content": _INELIGIBLE}])
                ledger.append("trace", [{"id": "removed-trace", "turn_id": "forgotten-turn", "message": "fixture hidden trace"},
                    {"id": "kept-trace", "turn_id": "visible-turn", "message": "fixture visible trace"}])
                raw_trace = ledger.payload_by_id("trace", "removed-trace")
                trace_selection = {"store": "native-trace", "id": "trace:removed-trace", "logicalId": "trace:removed-trace",
                    "turnId": "forgotten-turn", "sha256": ledger._payload_sha(raw_trace), "suppress": True}
                cleaned = [row["selection"] for row in prepare_redactions(ledger,
                    [message_selection(ledger, "removed", 0, 14), trace_selection])]
                apply_redactions(ledger, cleaned, revision=2)
                excluded = {"store": "native-message", "id": "message:excluded", "logicalId": "message:excluded",
                    "sha256": ledger._payload_sha(ledger.payload_by_id("message", "excluded")), "eligibilityOnly": True, "suppress": True}
                record_learning_exclusions(ledger, [excluded], revision=2, retained=True)
                fence = fence_for(brain.brain_id, selected=[*cleaned, excluded])
                brain.unlearningSourceFence = marker_for(fence)
                atomic_write_json(installation / (brain.brain_id + ".json"), fence)
            else:
                ledger.append("message", [{"id": "independent-copy-of-removed", "role": "human", "content": _REMOVED}])
                ledger.append("trace", [{"id": "copy-of-forgotten-turn", "turn_id": "forgotten-turn", "message": "fixture same removed turn"}])
                ledger.append("action", [{"id": "kept-action", "state": "completed", "updatedAt": "2026-01-02"}])
            brain.save()
            sources.append({"brainId": brain.brain_id, "enginePath": brain.engine_path,
                "rootSha256": _raw_sha(brain.engine_path / "brain.json")})
        finally:
            brain.close()
    stage = tmp_path / "original-history-stage"
    architecture = stage_mini_connected_sources(stage, "joined-conversation", tuple(sources), policy=policy)
    paths = [parent["enginePath"] / name for parent in sources for name in ("brain.json", "conversation.sqlite3")]
    paths += [stage / region["path"] / name for region in architecture["regions"] for name in ("brain.json", "conversation.sqlite3")]
    witness = {path: (path.stat().st_mtime_ns, _raw_sha(path)) for path in paths}
    return stage, architecture, witness, installation, fence


def _adopt(ledger, history, policy, cancelled=None):
    assert find_spec("omni_core.mini_connected_conversation") is not None, "verified format9 stage has no safe conversation adoption"
    from omni_core.mini_connected_conversation import adopt_mini_connected_conversation

    stage, architecture, _witness, _installation, _fence = history
    return adopt_mini_connected_conversation(ledger, architecture, stage, payer=policy, cancelled=cancelled)


def test_mini_adopts_effective_eligible_parent_history_without_resurrecting_exclusions(tmp_path, history, policy):
    target = NeuralConversationLedger(tmp_path / "target" / "conversation.sqlite3", "joined-conversation")
    try:
        receipt = _adopt(target, history, policy)
        assert receipt["counts"] == {"original": 11, "imported": 5, "inserted": 5,
            "skipped": {"suppressed": 1, "redacted": 1, "learningExcluded": 1, "sourceExcluded": 2, "duplicate": 1}}
        records = target.page(limit=30)
        by_original = {row["payload"]["mergeOriginal"]["id"]: row for row in records}
        assert set(by_original) == {"left-mini-history", "right-mini-history", "shared-message", "kept-trace", "kept-action"}
        assert by_original["shared-message"]["payload"]["content"] == _SHARED["content"]
        assert by_original["kept-trace"]["kind"] == "trace"
        assert by_original["kept-action"]["kind"] == "action"
        before = target.integrity()
        repeated = _adopt(target, history, policy)
        assert repeated["counts"] == {**receipt["counts"], "inserted": 0}
        assert target.integrity() == before
        assert [(parent, count) for parent, count in target.connection.execute(
            "SELECT parent_id,COUNT(*) FROM mini_connected_conversation_sources GROUP BY parent_id ORDER BY parent_id"
        )] == [("left-mini", 3), ("right-mini", 3)]
        assert _REMOVED.encode() not in target.path.read_bytes() and _INELIGIBLE.encode() not in target.path.read_bytes()
        _stage, _architecture, witness, _installation, _fence = history
        assert {path: (path.stat().st_mtime_ns, _raw_sha(path)) for path in witness} == witness
    finally:
        target.close()


def test_mini_conversation_stop_and_changed_installation_fence_never_commit_a_prefix(tmp_path, history, policy):
    target = NeuralConversationLedger(tmp_path / "target" / "conversation.sqlite3", "joined-conversation")
    try:
        with pytest.raises(InterruptedError, match="conversation"):
            _adopt(target, history, policy, cancelled=lambda: target.counts()["totalEntries"] > 0)
        assert target.integrity()["totalEntries"] == 0
        _stage, _architecture, _witness, installation, fence = history
        atomic_write_json(installation / "left-mini.json", {**fence, "state": "committing", "nativeClean": False})
        with pytest.raises(SourceCleanupRequired):
            _adopt(target, history, policy)
        assert target.integrity()["totalEntries"] == 0
    finally:
        target.close()
