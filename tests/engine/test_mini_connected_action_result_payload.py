"""Actual bound evidence decoder, without a Worker, brain, or trainer."""
from hashlib import sha256
import json

import pytest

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
