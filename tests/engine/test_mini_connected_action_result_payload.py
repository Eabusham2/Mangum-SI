"""Actual bound evidence decoder, without a Worker, brain, or trainer."""
from contextlib import nullcontext
from hashlib import sha256
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from omni_core import mini_connected_action_result as action_result
from omni_core.mini_connected_action_result import _matched_payload


_EXECUTION = "a89db586-0713-4c07-bde1-7343b2624b8d"
_EVIDENCE = sha256(("saved-mini\0" + _EXECUTION + "\0completed-action-result-v1").encode()).hexdigest()
_PROVENANCE = {"format": "omni-completed-action-result-v1", "originBrainId": "saved-mini", "actionEventId": "original-action",
    "neuralActionId": "a" * 32, "chatTurnId": "original-turn", "toolId": "system.time", "action": "now",
    "completedAt": "2026-10-05T11:12:13.458Z", "executionState": "complete", "dispatchStarted": True}
_CLOCK = {"epochMilliseconds": 1791198733456, "utc": "2026-10-05T11:12:13.456Z", "local": "2026-10-05, 06:12:13",
    "timeZone": "America/Chicago", "utcOffsetMinutes": -300, "monotonicMilliseconds": 5432.125,
    "sessionId": "b06f8d2c-6b69-481e-bfaa-4989df89bfa1"}


def _payload(output):
    return json.dumps({"output": output, "outputPresent": True}, sort_keys=True, separators=(",", ":"))


def _match(output, *, original=None, args=None):
    body = {**_PROVENANCE, "evidenceId": _EVIDENCE, "executionId": _EXECUTION, "startedAt": "2026-10-05T11:12:13.450Z",
        "arguments": {"timeZone": "US/Central"} if args is None else args, "outputPresent": True,
        "output": output if original is None else original}
    return _matched_payload(body, _PROVENANCE, _EVIDENCE, _EXECUTION, _payload(output))


def test_accepts_exact_observed_stock_clock_payload_bytes():
    assert _match(_CLOCK) == _payload(_CLOCK).encode()


@pytest.mark.parametrize("changed", [
    {"utc": "2026-10-05T11:12:13.459Z"}, {"utcOffsetMinutes": 0}, {"local": "06:12:13"},
    {"sessionId": "not a clock session identifier"}, {"monotonicMilliseconds": -0.5}, {"token": "unexpected extra field"},
])
def test_rejects_untyped_or_inconsistent_clock_evidence(changed):
    with pytest.raises(ValueError, match="typed successful"):
        _match({**_CLOCK, **changed})


def test_does_not_substitute_a_newly_sampled_clock_value_or_hidden_arguments():
    advanced = {**_CLOCK, "epochMilliseconds": _CLOCK["epochMilliseconds"] + 1, "utc": "2026-10-05T11:12:13.457Z"}
    with pytest.raises(ValueError, match="immutable completed host output"):
        _match(advanced, original=_CLOCK)
    with pytest.raises(ValueError, match="typed successful"):
        _match(_CLOCK, args={"timeZone": "US/Central", "path": "not a clock argument"})


def test_new_bound_calculation_cannot_relearn_a_forgotten_decoded_expression(tmp_path):
    omitted = "2 +\n 4"
    fence = {"selected": [{"id": "old-message", "logicalId": "message:old-message", "sha256": "a" * 64,
        "turnId": "old-turn", "spans": [{"start": 3, "end": 3 + len(omitted),
            "textSha256": sha256(omitted.encode()).hexdigest()}]}]}
    worker = object()
    mount = SimpleNamespace(request=SimpleNamespace(worker=worker), checkpoint=SimpleNamespace(selected_root={}),
        require_checkpoint_authority=lambda *_args: None, retiring=False)
    brain = SimpleNamespace(brain_id="saved-mini", engine_path=tmp_path.resolve(), config=SimpleNamespace(online_learning=True),
        resource_policy=SimpleNamespace(reserve_ram=lambda *_args: nullcontext()))

    def original_evidence(sequence, expression_part, value):
        execution = _EXECUTION[:-1] + sequence
        evidence_id = sha256(f"saved-mini\0{execution}\0completed-action-result-v1".encode()).hexdigest()
        provenance = {**_PROVENANCE, "actionEventId": "new-action-" + sequence, "chatTurnId": "new-turn-" + sequence,
            "toolId": "utility.calculate", "action": "evaluate"}
        expression = f"3 * ({expression_part})"
        output = {"format": "omni-utility-calculation", "version": 1, "expression": expression, "value": value,
            "angleUnit": "radian", "arithmetic": "IEEE-754-binary64"}
        body = {**provenance, "evidenceId": evidence_id, "executionId": execution, "startedAt": "2026-10-05T11:12:13.450Z",
            "arguments": {"expression": expression}, "outputPresent": True, "output": output}
        path = brain.engine_path / "action-result-learning" / "evidence" / (evidence_id + ".jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = (json.dumps(body) + "\n").encode()
        path.write_bytes(raw)
        payload = _payload(output)
        assert omitted not in payload
        return dict(evidence_id=evidence_id, execution_id=execution, evidence_path=str(path), evidence_sha=sha256(raw).hexdigest(),
            provenance=provenance, payload_json=payload, expected_root_sha="b" * 64, cancelled=lambda: False)

    blocked = original_evidence("a", omitted, 18)
    allowed = original_evidence("b", omitted.replace("4", "5"), 21)
    with (patch("omni_core.unlearning_fence.require_brain_source_fence", return_value=fence),
          patch.object(action_result, "_mounted_graph", return_value=(mount, ())),
          patch.object(action_result, "_open_selected_completed_turn_ledger",
                       side_effect=LookupError("reached original consumption boundary"))):
        with pytest.raises(RuntimeError, match="excluded.*span"):
            action_result.learn_connected_mini_action_result(worker, brain, **blocked)
        assert not mount.retiring
        with pytest.raises(LookupError, match="reached original consumption boundary"):
            action_result.learn_connected_mini_action_result(worker, brain, **allowed)
