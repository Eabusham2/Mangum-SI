from copy import deepcopy
from hashlib import sha256

import pytest

from omni_core.mini_connected_practice_proof import verify_practice_owner_change


def _saved_seals():
    def seal(revision=4):
        # Packed factors, FP32 masters, and optional packed bias are independent streams.
        return [revision, ["a" * 64, "b" * 64, "c" * 64]]

    decision = {"decoder.action_argument_head.condition": seal(),
        "decoder.action_argument_head.output": seal(), "decoder.action_argument_head.transition": seal(),
        "decoder.tool_route_head.candidate": seal(), "decoder.tool_route_head.internal_query": seal()}
    return {"links": {"argument_exchange": seal()},
        "mini-region-0": {**deepcopy(decision), "decoder.readout": seal()},
        "mini-region-1": {**deepcopy(decision), "decoder.readout": seal()}}


_OUTPUT = "decoder.action_argument_head.output"


def test_practice_binds_one_regional_native_update_and_every_protected_owner():
    original = _saved_seals()
    candidate = deepcopy(original)
    candidate["mini-region-1"][_OUTPUT] = [5, ["d" * 64, "e" * 64, "c" * 64]]
    result = verify_practice_owner_change(1, original, candidate)
    assert result["selectedRegion"] == 1
    assert result["changedOwners"] == [_OUTPUT]
    assert result["selectedBeforeSha256"] != result["selectedAfterSha256"]
    assert len(result["protectedSha256"]) == 64


@pytest.mark.parametrize("scope,owner", [("links", "argument_exchange"),
    ("mini-region-0", _OUTPUT), ("mini-region-1", "decoder.readout")])
def test_practice_never_installs_changes_to_links_neighbors_or_nontargets(scope, owner):
    original = _saved_seals()
    candidate = deepcopy(original)
    candidate["mini-region-1"][_OUTPUT] = [5, ["d" * 64, "e" * 64, "c" * 64]]
    candidate[scope][owner] = [5, ["f" * 64, "e" * 64, "c" * 64]]
    with pytest.raises(ValueError, match="protected"):
        verify_practice_owner_change(1, original, candidate)


@pytest.mark.parametrize("bad", [[5, ["a" * 64, "b" * 64, "c" * 64]],
    [6, ["d" * 64, "e" * 64, "c" * 64]], [4, ["d" * 64, "e" * 64, "c" * 64]],
    [5, ["a" * 64, "e" * 64, "c" * 64]], [5, ["d" * 64, "b" * 64, "c" * 64]]])
def test_practice_requires_one_real_published_packed_change_not_master_only_or_revision_jump(bad):
    original = _saved_seals()
    candidate = deepcopy(original)
    candidate["mini-region-1"][_OUTPUT] = bad
    with pytest.raises(ValueError):
        verify_practice_owner_change(1, original, candidate)


def test_connected_decision_credit_binds_joined_activity_into_executed_action_digest():
    from omni_core.autonomous_practice_proof import _decision_terms, proof_sha256
    from omni_core.autonomous_practice_tasks import create_practice_contract
    from tests.engine.test_autonomous_practice_proof import decision

    contract = create_practice_contract(11, "json-ledger")
    task = {"family": "json-ledger", "seed": 11, "contractSha256": contract.digest}
    record = decision({"action": "finish"}, contract, 0)
    record["connectedActivitySha256"] = "d" * 64
    record["decisionSha256"] = proof_sha256({key: value for key, value in record.items()
        if key not in {"policySha256", "decisionSha256"}})
    receipt = {"decisionSha256s": [record["decisionSha256"]], "policySha256": record["policySha256"],
        "steps": [{"actionSha256": sha256(b'{"action":"finish"}').hexdigest()}]}
    recipe = {"temperature": 1., "maxArgumentBytes": 512}

    assert _decision_terms(record, 0, receipt, task, "reinforce", 1., recipe, joined=True) == (1, 1)
    with pytest.raises(ValueError):
        _decision_terms(record, 0, receipt, task, "reinforce", 1., recipe)
    record["connectedActivitySha256"] = "e" * 64
    with pytest.raises(ValueError, match="host-executed"):
        _decision_terms(record, 0, receipt, task, "reinforce", 1., recipe, joined=True)


def test_practice_result_replays_private_files_and_binds_selected_owner_bytes(monkeypatch):
    from types import SimpleNamespace
    from omni_core.autonomous_practice_proof import proof_sha256
    from omni_core.mini_connected_practice_proof import verify_practice_task_result
    from tests.engine import test_autonomous_practice_proof as fixtures

    # Use the existing constructor-free solver fixture, but have the actual
    # file runner record the joined decision digest in every action receipt.
    case = fixtures.PracticeProofCases()
    case.setUp()
    try:
        make_decision, digest = fixtures.decision, fixtures.sha

        def joined(*args, **kwargs):
            row = make_decision(*args, **kwargs)
            row["connectedActivitySha256"] = "d" * 64
            row["decisionSha256"] = proof_sha256({key: value for key, value in row.items()
                if key not in {"policySha256", "decisionSha256"}})
            return row

        monkeypatch.setattr(fixtures, "decision", joined)
        _, training, _, _, _ = case.fixture()
        prepared = case.prepared
        old = _saved_seals()
        new = deepcopy(old)
        new["mini-region-1"][_OUTPUT] = [5, ["d" * 64, "e" * 64, "c" * 64]]
        change = verify_practice_owner_change(1, old, new)
        names = sorted(name for name in old["mini-region-1"] if name != "decoder.readout")
        layouts = {name: (SimpleNamespace(rows=2, cols=2), True) for name in names}
        paths = ["decoder.regions.1." + name for name in names]
        geometry = [{"path": path, "family": "mini-connected", "rows": 2, "columns": 2, "bias": True} for path in paths]
        owners = [{"name": path, "family": "mini-connected", "shape": [2, 2], "bias": True} for path in paths]
        practice = training["practice"]
        practice["targetPaths"] = paths
        update = practice["nativeUpdate"]
        update.update(selectedOwners=owners, ownerDescriptors=owners, beforeSelectedSha256=change["selectedBeforeSha256"],
            afterSelectedSha256=change["selectedAfterSha256"])
        practice["creditProof"].update(targetPaths=paths, geometryBefore=geometry, geometryAfter=geometry, nativeUpdate=update)

        def holdouts(success):
            rows = [case.episode(task, "holdout", success=index == 0 and success)[0]
                for index, task in enumerate(prepared["holdoutTasks"])]
            return {"manifestSha256": prepared["manifestSha256"], "policySha256": rows[0]["policySha256"],
                "episodes": rows, "strictSuccesses": int(success), "complete": True, "parametersUnchanged": True}

        before = holdouts(False)
        monkeypatch.setattr(fixtures, "sha", lambda value: digest("candidate-policy" if value == "original-policy" else value))
        after = holdouts(True)

        def verify():
            return verify_practice_task_result(case.directory, prepared, training, before, after, owner_change=change,
                selected_layouts=layouts, parent_parameter_sha256=digest("parent"), candidate_parameter_sha256=digest("candidate"),
                policy=case.policy)

        proof, paths_seen = verify()
        assert proof["verifiedDiscoverySuccesses"] == 1
        assert len(paths_seen) == 15  # Three discovery attempts and six holdouts per arm.
        update["afterSelectedSha256"] = digest("substituted-installed-state")
        with pytest.raises(ValueError, match="installed native bytes"):
            verify()
    finally:
        case.doCleanups()
