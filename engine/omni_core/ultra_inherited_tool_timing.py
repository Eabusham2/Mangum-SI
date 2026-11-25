"""Foreign tool timing requires exact inherited source/session custody.

Mapping a root receipt inward changes its observation routing/hash, never
the author, dispatch ticks, clock identity or physical interval itself.
Ordinary/current-brain validation remains unchanged and needs no delegation.
"""
from __future__ import annotations

import hashlib

from .ultra_tool_timing import validate_tool_timing, tool_timing_canonical


class UltraInheritedTimingAuthorityUnavailable(ValueError): pass


def observation_identity(value):
    """One hash algorithm shared by real inbox, saved receipts and mapping."""
    keys = ("format", "brainId", "turnId", "neuralActionId", "actionEventId",
        "executionId", "toolId", "action", "completedAt", "payloadSha256")
    if (type(value) is not dict or value.get("format") != "omni-chat-tool-observation-v1"
            or any(type(value.get(key)) is not str or not value[key] or "\0" in value[key] for key in keys)):
        raise ValueError("tool observation hash needs its exact routed receipt identity")
    fields = [value[key] for key in keys]
    if "ultraTiming" in value: fields.append(tool_timing_canonical(value["ultraTiming"]))
    return hashlib.sha256("\0".join(fields).encode("utf-8")).hexdigest()


def _exact_authority(value):
    from .ultra_inherited_authority import UltraInheritedObservationAuthority
    if type(value) is UltraInheritedObservationAuthority: return value
    if (type(value).__name__ != "UltraInheritedExecutionSession"
            or type(value).__module__ != __package__ + ".ultra_connected_execution"):
        raise ValueError("foreign tool timing cannot use a boolean, callback or serialized authority claim")
    from .ultra_connected_execution import UltraInheritedExecutionSession
    if type(value) is not UltraInheritedExecutionSession:
        raise ValueError("foreign tool timing cannot use a boolean, callback or serialized authority claim")
    return value


def validate_observation_timing(observation, *, brain_id, turn_id, brain=None, authority=None):
    if (not isinstance(observation, dict) or observation.get("brainId") != brain_id
            or observation.get("turnId") != turn_id or brain is not None and brain.brain_id != brain_id):
        raise ValueError("tool timing observation belongs to another actual brain/turn")
    timing = validate_tool_timing(observation.get("ultraTiming"), execution_id=observation.get("executionId"))
    if timing["brainId"] == brain_id:
        return timing
    if authority is None and brain is not None:
        authority = brain.__dict__.get("_ultra_inherited_execution_session")
    if authority is None:
        raise UltraInheritedTimingAuthorityUnavailable("foreign physical tool timing awaits its original exact source custody")
    issuer = _exact_authority(authority)
    original = issuer.require_observation_authority(dict(observation), brain_id=brain_id, turn_id=turn_id, brain=brain)
    if (type(original) is not tuple or len(original) != 2
            or original != (timing["brainId"], observation["executionId"])):
        raise ValueError("inherited physical tool receipt lost its exact original dispatch author/execution")
    return validate_tool_timing(timing, brain_id=original[0], execution_id=original[1])


__all__ = ["UltraInheritedTimingAuthorityUnavailable", "observation_identity", "validate_observation_timing"]
