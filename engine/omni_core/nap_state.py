"""Current Nap activation/cadence DATA, separate from immutable construction.

Basic and Ultra use this one saved state. Rank, width and expert ownership are
checked against their genuine receiving-memory tree/birth-growth declaration.
A saved tree with Nap contacts MUST carry this state: silently activating all
slots would resurrect capacity explicitly reset/deactivated by consolidation.
Fresh construction may start with class defaults; capture makes them explicit
before the first save. These helpers never change learned contact bytes.
"""
from __future__ import annotations

import re


FORMAT = "omni-nap-state"
VERSION = 1
MAX_INTEGER = (1 << 53) - 1
_PATH = re.compile(r"decoder(?:\.regions\.(?:0|[1-9][0-9]*)\.decoder)*\.blocks\.(?:0|[1-9][0-9]*)\.feed_forward\Z")


def _counter(value):
    if type(value) is not int or not 0 <= value <= MAX_INTEGER:
        raise ValueError("Nap state counters require bounded nonnegative exact integers")
    return value


def counts_from_layout(layout):
    return {} if layout is None else {row["modulePath"]: tuple(level["experts"] for level in row["levels"])
        for row in layout["feedForwards"]}


def validate_nap_state(value, counts):
    """Validate current DATA against exact known FFN/level expert counts."""
    if type(counts) is not dict or any(type(path) is not str or not _PATH.fullmatch(path)
            or type(levels) is not tuple or not levels or any(type(count) is not int or not 1 <= count <= MAX_INTEGER for count in levels)
            for path, levels in counts.items()):
        raise ValueError("Nap state needs exact native receiving-memory count declarations")
    if value is None:
        if counts: raise ValueError("saved Nap contact owners require their exact nap_state; active masks cannot be invented")
        return None
    if (type(value) is not dict or set(value) != {"format", "version", "feedForwards"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != VERSION
            or type(value["feedForwards"]) is not list or len(value["feedForwards"]) != len(counts) or not counts):
        raise ValueError("Nap current state has another closed versioned receiving-memory schema")
    rows, previous = [], ""
    for row in value["feedForwards"]:
        if type(row) is not dict or set(row) != {"modulePath", "levels"}:
            raise ValueError("Nap state FFN has another closed schema")
        path = row["modulePath"]
        if type(path) is not str or path not in counts or path <= previous or type(row["levels"]) is not list or len(row["levels"]) != len(counts[path]):
            raise ValueError("Nap state omitted/reordered an actual FFN or memory level")
        levels = []
        for level, count in zip(row["levels"], counts[path]):
            fields = {"activeExperts", "observedTokens", "lastUpdateTokens", "resetCount"}
            if type(level) is not dict or set(level) not in (fields, fields | {"temporaryExperts"}):
                raise ValueError("Nap state level has another closed activation/cadence schema")
            active = level["activeExperts"]
            if (type(active) is not list or not active or active[0] != 0 or len(active) > count or any(type(index) is not int or not 0 <= index < count for index in active)
                    or any(right <= left for left, right in zip(active, active[1:]))):
                raise ValueError("Nap active expert indices must retain permanent base 0 and sorted unique members of the actual native level")
            observed, updated, resets = (_counter(level[name]) for name in ("observedTokens", "lastUpdateTokens", "resetCount"))
            if updated > observed: raise ValueError("Nap last-update frontier cannot exceed its actual observed-token frontier")
            temporary = level.get("temporaryExperts", [])
            if (type(temporary) is not list or any(type(index) is not int or not 1 <= index < count for index in temporary)
                    or temporary != sorted(set(temporary))):
                raise ValueError("Nap temporary ownership must name exact non-base receiving slots")
            levels.append({"activeExperts": list(active), "observedTokens": observed,
                "lastUpdateTokens": updated, "resetCount": resets,
                **({"temporaryExperts": list(temporary)} if temporary else {})})
        rows.append({"modulePath": path, "levels": levels}); previous = path
    return {"format": FORMAT, "version": VERSION, "feedForwards": rows}


def _decoder_receiving_levels(decoder):
    from torch import nn
    from .nap_memory import NapMemoryLevel
    if not isinstance(decoder, nn.Module): raise TypeError("Nap state requires the actual native decoder module tree")
    result = {}
    for relative, module in decoder.named_modules():
        levels = module._modules.get("nap_levels")
        if levels is None: continue
        path = "decoder" + ("." + relative if relative else "")
        if not _PATH.fullmatch(path) or type(levels) is not nn.ModuleList or not levels:
            raise ValueError("Nap current state found an undeclared receiving-memory attachment")
        if any(type(level) is not NapMemoryLevel for level in levels):
            raise ValueError("Nap current state cannot bind a foreign memory-level implementation")
        for level in levels:
            level._check_layout()
            if not level.experts: raise ValueError("Nap current state cannot represent unconstructed capacity")
        result[path] = tuple(levels)
    return result


def _receiving_levels(brain):
    return _decoder_receiving_levels(brain.decoder)


def ordinary_frozen_nap_modules(decoder):
    """Actual slow-memory closure for an ordinary (not explicit Nap) wave.

    The construction marker is only a lazy-dispatch optimization; when set,
    actual classes, level geometry and the native caller's owner registry are
    still verified. Never-Nap decoders do not traverse a new module closure.
    """
    if decoder is None or decoder.__dict__.get("_nap_memory_present") is not True:
        return ()
    levels = _decoder_receiving_levels(decoder)
    if not levels: raise ValueError("Nap construction marker has no actual receiving-memory contacts")
    modules = {}
    for values in levels.values():
        for level in values:
            for module in level.modules(): modules[id(module)] = module
    return tuple(modules.values())


def capture_nap_state(brain):
    """Read actual current masks/counters; no inferred learned-state mirror."""
    modules = _receiving_levels(brain)
    if not modules: return None
    rows = []
    for path, levels in sorted(modules.items()):
        values = []
        for level in levels:
            active = getattr(level, "active_experts", None)
            if active is not None and type(active) is not tuple:
                raise ValueError("Nap live active mask must be an immutable exact tuple")
            values.append({"activeExperts": list(range(len(level.experts))) if active is None else list(active),
                "observedTokens": getattr(level, "observed_tokens", 0),
                "lastUpdateTokens": getattr(level, "last_update_tokens", 0), "resetCount": getattr(level, "reset_count", 0),
                **({"temporaryExperts": list(level.temporary_indices())} if level.temporary_indices() else {})})
        rows.append({"modulePath": path, "levels": values})
    return validate_nap_state({"format": FORMAT, "version": VERSION, "feedForwards": rows},
        {path: tuple(len(level.experts) for level in levels) for path, levels in modules.items()})


def restore_nap_state(brain, value):
    """Bind validated DATA during the caller's unpublished native restore.

    The caller owns the real selected-source/constructor transaction. This
    function validates all rows BEFORE changing any metadata and does not
    grant a public mutation or bypass the enclosing native ownership guards.
    """
    modules = _receiving_levels(brain)
    state = validate_nap_state(value, {path: tuple(len(level.experts) for level in levels) for path, levels in modules.items()})
    if state is None:
        brain.decoder.__dict__.pop("_nap_memory_present", None)
        return None
    for row in state["feedForwards"]:
        for level, saved in zip(modules[row["modulePath"]], row["levels"]):
            level.active_experts = tuple(saved["activeExperts"])
            level.observed_tokens = saved["observedTokens"]
            level.last_update_tokens = saved["lastUpdateTokens"]
            level.reset_count = saved["resetCount"]
            level.temporary_experts = tuple(saved.get("temporaryExperts", ()))
        decoder_path = row["modulePath"].rsplit(".blocks.", 1)[0]
        decoder = brain.decoder if decoder_path == "decoder" else brain.decoder.get_submodule(decoder_path[len("decoder."):])
        decoder.__dict__["_nap_memory_present"] = True
    brain.decoder.__dict__["_nap_memory_present"] = True
    return state


def prefix_nap_states(states):
    rows = []
    for index, state in enumerate(states):
        if state is None: continue
        for row in state["feedForwards"]:
            rows.append({"modulePath": "decoder.regions." + str(index) + "." + row["modulePath"],
                "levels": [{**level, "activeExperts": list(level["activeExperts"]),
                    **({"temporaryExperts": list(level["temporaryExperts"])} if level.get("temporaryExperts") else {})}
                    for level in row["levels"]]})
    return None if not rows else {"format": FORMAT, "version": VERSION, "feedForwards": sorted(rows, key=lambda row: row["modulePath"])}


__all__ = ["FORMAT", "VERSION", "counts_from_layout", "validate_nap_state", "capture_nap_state",
    "restore_nap_state", "prefix_nap_states", "ordinary_frozen_nap_modules"]
