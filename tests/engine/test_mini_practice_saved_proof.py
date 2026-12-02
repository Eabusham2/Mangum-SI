"""Format-8 proof/installation checks on DATA and packed-file fixtures, not a brain."""
from copy import deepcopy
from hashlib import sha256
import json
import struct
from unittest.mock import patch

import pytest
import torch

from omni_core import autonomous_practice_proof as proof
from omni_core import mini_factor_installation as install
from omni_core.bounded_tensor_io import atomic_save_tensors_bounded
from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_practice_credit import mini_practice_stream_digest
from omni_core.offload import ResourcePolicy


TARGETS = {
    "decoder.action_argument_head.condition": ([8, 1032], True),
    "decoder.action_argument_head.output": ([257, 8], True),
    "decoder.action_argument_head.transition": ([8, 16], True),
    "decoder.tool_route_head.candidate": ([96, 1024], False),
    "decoder.tool_route_head.internal_query": ([96, 8], True),
}


def _sha(value):
    return sha256(value.encode()).hexdigest()


def _state():
    return {"family": "mini", "targets": [dict(path=path, family="mini", rows=shape[0], columns=shape[1], bias=bias)
        for path, (shape, bias) in TARGETS.items()],
        "selectedOwners": [dict(name=name, shape=shape, bias=bias, family="mini") for name, (shape, bias) in TARGETS.items()],
        "targetAliases": list(TARGETS), "selectedParameterSha256": _sha("selected-before"),
        "protectedParameterSha256": _sha("protected"), "modelGraph": [], "nativeOwners": [], "tensorLayout": {},
        "selectedContactPages": {}, "growth": None, "retainedAdditionalMemory": None}


def test_solo_mini_state_accepts_only_existing_decision_owner_geometry():
    before = _state()
    after = deepcopy(before)
    after["selectedParameterSha256"] = _sha("updated-selected")
    assert proof._unchanged_model(before, after, {}, {})
    after["protectedParameterSha256"] = _sha("unrelated-owner-change")
    with pytest.raises(ValueError, match="protected learned state"):
        proof._unchanged_model(before, after, {}, {})
    before["selectedOwners"][-1]["name"] = "decoder.unrelated"
    with pytest.raises(ValueError, match="Mini"):
        proof._state(before)


def test_native_practice_selection_cannot_borrow_factor_approval(tmp_path):
    identity = dict(rootSha256=_sha("root"), stateChecksum=_sha("state"), parameterChecksum=_sha("parameter"))
    candidate_id = "a" * 32
    operation_id = "00000000-0000-4000-8000-000000000000"
    selected = install._selection("brain", candidate_id, operation_id, "promote", dict(parent=identity,
        candidate={**identity, "rootSha256": _sha("candidate-root")},
        recordSha256=_sha("record"), baselineSha256=_sha("baseline"), evaluationFileSha256=_sha("evaluation-file"),
        evaluationSha256=_sha("evaluation"), practiceTrainingProofSha256=_sha("practice-proof")))
    assert selected["practiceTrainingProofSha256"] == _sha("practice-proof")
    assert "factorJournalSha256" not in selected
    assert install._checked_selection(selected) == selected
    with pytest.raises(ValueError):
        install._checked_selection({**selected, "factorJournalSha256": _sha("other-method")})
    # Only the file reader is doubled; the real closed approval/argument validation runs.
    arguments = '{"candidateId":"' + candidate_id + '","selectionSha256":"' + selected["selectionSha256"] + '"}'
    document = {"format": "omni-authorized-tool-intent", "formatVersion": 1, "state": "authorized-before-side-effects",
        "id": operation_id, "brainId": "brain", "requestId": operation_id, "toolId": "brain.weights", "action": "promote",
        "startedAt": "2026-12-02T00:00:00Z", "permission": "ask", "permissionRevision": "fixture",
        "argumentKeys": ["candidateId", "selectionSha256"], "argumentSha256": _sha(arguments), "rawArgumentValuesRetained": False}
    with patch.object(install, "_document", return_value=(document, _sha("intent-file"))):
        with pytest.raises(PermissionError):
            install._original_intent(tmp_path, selected, _sha("intent-file"), None)
        document["toolId"] = "source.self-modify"
        install._original_intent(tmp_path, selected, _sha("intent-file"), None)


def test_native_practice_checkpoint_cannot_smuggle_an_unrelated_controller_change():
    parent = {"metadata": {"counters": {"training_steps": 51, "teacher_steps": 7}, "workspace_items": ["existing"]},
        "generation": {"roles": {"core": "original core", "plasticity": "same plasticity", "optimizer": "same optimizer"},
            "metadata": {"trainingSteps": 51, "parameterChecksum": _sha("before")}, "optimizerStructure": {}}}
    candidate = deepcopy(parent)
    candidate["metadata"]["counters"]["training_steps"] = 52
    candidate["generation"]["metadata"] = {"trainingSteps": 52, "parameterChecksum": _sha("after")}
    candidate["generation"]["roles"]["core"] = "updated core"
    install._unchanged_shell(parent, candidate, practice=True)
    candidate["metadata"]["workspace_items"].append("smuggled")
    with pytest.raises(ValueError, match="unrelated persisted state"):
        install._unchanged_shell(parent, candidate, practice=True)
    candidate["metadata"]["workspace_items"].pop()
    candidate["metadata"]["counters"]["teacher_steps"] = 8
    with pytest.raises(ValueError, match="unrelated persisted state"):
        install._unchanged_shell(parent, candidate, practice=True)


def test_cold_mini_checks_packed_master_pair_even_when_each_stream_is_resealed(tmp_path):
    name = "decoder.tool_route_head.candidate"
    target = tmp_path / "core.safetensors"
    layout = MiniLayout(2, 3, (1,))
    packed = pack_payload(layout, (MiniPath((2, -3), (.5, 2, -1), (.25,), (1, -1), (1, -1, 1)),))
    masters = (2, -3, .5, 2, -1, .25, 1, -1, 1, -1, 1)

    def fixture(master_values):
        raw = struct.pack("<11f", *master_values)
        values = {f"forest.{name}.owner._mini_packed_weights": packed,
            f"forest.{name}.owner._mini_fp32_masters": raw, "memory_topology": b"fixture"}
        atomic_save_tensors_bounded(target, {key: torch.tensor(list(value), dtype=torch.uint8) for key, value in values.items()},
            metadata={"format": "omni-mini-native-host-1", "plan": _sha("fixture-geometry"),
                "owners": json.dumps({name: [1, [sha256(packed).hexdigest(), sha256(raw).hexdigest()]]}),
                "controls": json.dumps({"memory_topology": _sha("fixture")})})

    policy = ResourcePolicy(tmp_path)
    fixture(masters)
    _, rows, _ = install._native_core_rows(target, policy, None, selected_layouts={name: (layout, False)})
    assert rows[name][0] == 1
    fixture((4, *masters[1:]))
    with pytest.raises(ValueError, match="packed projection does not match"):
        install._native_core_rows(target, policy, None, selected_layouts={name: (layout, False)})


def test_cold_mini_rejects_a_separately_resealed_non_target_and_revision_jump():
    states = [_state(), _state()]
    before = {name: (5, [("_mini_packed_weights", _sha(name + "packed")), ("_mini_fp32_masters", _sha(name + "master"))]
        + ([("_mini_packed_bias", _sha(name + "bias"))] if bias else [])) for name, (_shape, bias) in TARGETS.items()}
    before["memory.vectors.0"] = (3, [("_mini_packed_weights", _sha("memory"))])
    after = deepcopy(before)
    selected_name = next(iter(TARGETS))
    after[selected_name] = (6, [("_mini_packed_weights", _sha("changed factor")), *before[selected_name][1][1:]])

    def fill_state(state, rows):
        state["selectedParameterSha256"] = mini_practice_stream_digest((name, *value) for name, value in rows.items() if name in TARGETS)
        state["protectedParameterSha256"] = mini_practice_stream_digest(((name, *value) for name, value in rows.items()
            if name not in TARGETS), include_revisions=True)

    fill_state(states[0], before)
    fill_state(states[1], after)
    install._practice_native_rows(before, after, *states)
    after[selected_name] = (7, after[selected_name][1])
    with pytest.raises(ValueError, match="invalid native decision publication"):
        install._practice_native_rows(before, after, *states)
    after[selected_name] = (6, after[selected_name][1])
    after["memory.vectors.0"] = (4, [("_mini_packed_weights", _sha("smuggled memory"))])
    fill_state(states[1], after)
    with pytest.raises(ValueError, match="unrelated native owner change"):
        install._practice_native_rows(before, after, *states)
