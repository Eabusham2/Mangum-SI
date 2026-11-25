"""Pure native pending-region exclusivity, never a replacement neural state.

An inherited cursor resumes its actual registered source subtree. Two live
frontiers therefore cannot own the same subtree or an ancestor/descendant
pair: finalizing one would invalidate the other's exact source binding. Normal
app mutation guards maintain this antichain; copy/import/adoption also check
it explicitly rather than losing a pending turn or inventing another model.
"""
from __future__ import annotations

from collections.abc import Mapping
import re


_REGION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_PENDING = frozenset(("queued", "suspended"))
_STATUSES = _PENDING | {"complete", "stopped"}
_END = object()


def pending_region_antichain(queue):
    """Check only region ownership; existing queue validators own full schema.

    The input is never edited or filtered. Historical complete/stopped rows
    retain their exact paths but no longer own a pending neural frontier.
    """
    if queue is None:
        return ()
    if (not isinstance(queue, Mapping)
            or set(queue) != {"format", "formatVersion", "entries"}
            or queue["format"] != "omni-connected-execution-queue"
            or type(queue["formatVersion"]) is not int or queue["formatVersion"] != 1
            or type(queue["entries"]) is not list):
        raise ValueError("Ultra pending ownership needs the exact connected execution queue")
    trie, paths = {}, []
    for entry in queue["entries"]:
        if (not isinstance(entry, Mapping) or type(entry.get("status")) is not str
                or entry["status"] not in _STATUSES):
            raise ValueError("Ultra pending region has an invalid execution status")
        path = entry.get("regionPath")
        if (type(path) is not list or not path
                or any(type(part) is not str or _REGION.fullmatch(part) is None for part in path)):
            raise ValueError("Ultra pending region lost its exact registered ownership path")
        if entry["status"] not in _PENDING:
            continue
        node = trie
        for part in path:
            if _END in node:
                raise ValueError("overlapping Ultra pending regions require their original independent source owners")
            node = node.setdefault(part, {})
        if node:
            raise ValueError("overlapping Ultra pending regions require their original independent source owners")
        node[_END] = True
        paths.append(tuple(path))
    return tuple(paths)


def validate_native_pending_ownership(metadata):
    """Reject an overlapping authenticated native parent before any adoption.

    ``ultra_execution`` and ``ultra_idle_speech`` declare whole-root durable
    continuation kinds. Neither can coexist with an inherited live subtree.
    This is an ownership invariant, not executable compatibility or permission
    to resume a capsule; those separate strict validators remain mandatory.
    """
    if not isinstance(metadata, Mapping):
        raise ValueError("Ultra pending ownership needs its actual parent metadata")
    paths = pending_region_antichain(metadata.get("connected_executions"))
    if paths and any(metadata.get(name) is not None for name in ("ultra_execution", "ultra_idle_speech")):
        raise ValueError("whole-root Ultra continuation overlaps its inherited pending regions")
    return paths


__all__ = ["pending_region_antichain", "validate_native_pending_ownership"]
