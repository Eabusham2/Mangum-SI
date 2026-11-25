"""Closed physical tool interval receipts, separate from internal computation."""
from __future__ import annotations

import json
import uuid

FORMAT = "omni-ultra-monotonic-tool-interval"
FIELDS = {"format", "version", "brainId", "executionId", "clockId", "dispatchMicros", "completedMicros", "elapsedMicros"}


def validate_tool_timing(value, *, brain_id=None, execution_id=None):
    if (type(value) is not dict or set(value) != FIELDS or value["format"] != FORMAT
            or type(value["version"]) is not int or value["version"] != 1
            or type(value["brainId"]) is not str or not value["brainId"] or "\0" in value["brainId"]
            or brain_id is not None and value["brainId"] != brain_id
            or execution_id is not None and value["executionId"] != execution_id):
        raise ValueError("Ultra tool interval lost its exact execution source")
    for key in ("executionId", "clockId"):
        part = value[key]
        if type(part) is not str:
            raise ValueError("Ultra tool interval has an invalid clock/execution identity")
        try:
            if str(uuid.UUID(part)).lower() != part.lower(): raise ValueError()
        except ValueError:
            raise ValueError("Ultra tool interval has an invalid clock/execution identity") from None
    for key in ("dispatchMicros", "completedMicros", "elapsedMicros"):
        if type(value[key]) is not int or not 0 <= value[key] <= (1 << 53) - 1:
            raise ValueError("Ultra physical tool ticks must be exact nonnegative microseconds")
    if value["completedMicros"] - value["dispatchMicros"] != value["elapsedMicros"]:
        raise ValueError("Ultra physical tool interval moved backwards or changed duration")
    return dict(value)


def tool_timing_canonical(value):
    return json.dumps(validate_tool_timing(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def tool_elapsed_seconds(value, *, brain_id, execution_id):
    return validate_tool_timing(value, brain_id=brain_id, execution_id=execution_id)["elapsedMicros"] / 1_000_000.
