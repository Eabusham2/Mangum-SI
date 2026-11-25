"""Bounded, resumable enumeration of eligible cooperative device subsets.

This schedules calibration work, not neural work.  Single-device probes belong
to the caller; the full pool is considered early and every mixed subset is
eventually visited without constructing a power set in memory.
"""
from dataclasses import dataclass
from math import comb
from typing import Any


@dataclass(frozen=True)
class GroupBatch:
    groups: tuple[tuple[str, ...], ...]
    cursor: dict[str, Any] | None
    cursors: tuple[dict[str, Any] | None, ...]
    complete: bool
    total_groups: int
    visited_groups: int


def _combination(items: tuple[str, ...], size: int, rank: int) -> tuple[str, ...]:
    """Unrank a lexicographic combination without walking earlier entries."""
    result = []
    start = 0
    for remaining in range(size, 0, -1):
        for index in range(start, len(items) - remaining + 1):
            count = comb(len(items) - index - 1, remaining - 1)
            if rank < count:
                result.append(items[index])
                start = index + 1
                break
            rank -= count
    return tuple(result)


def _group_at(names: tuple[str, ...], size: int, position: int) -> tuple[str, ...]:
    if "cpu" not in names:
        return _combination(names, size, position)
    accelerators = tuple(name for name in names if name != "cpu")
    with_cpu = comb(len(accelerators), size - 1)
    without_cpu = comb(len(accelerators), size)
    paired = min(with_cpu, without_cpu)
    if position < 2 * paired:
        include_cpu, rank = position % 2 == 0, position // 2
    else:
        include_cpu = with_cpu > without_cpu
        rank = paired + position - 2 * paired
    chosen = set(_combination(accelerators, size - int(include_cpu), rank))
    if include_cpu:
        chosen.add("cpu")
    return tuple(name for name in names if name in chosen)


def group_batch(names, cursor=None, *, limit: int = 16, max_size=None) -> GroupBatch:
    """Return at most ``limit`` groups and a checkpoint after each group.

    A caller stopping mid-batch must save that group's checkpoint, not the end
    cursor.  Missing/stale cursors start a fresh sweep.  ``complete`` must be
    retained alongside a null cursor so a finished sweep is not restarted.
    """
    names = tuple(names)
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("cooperative device names must be unique nonempty strings")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("calibration batch size must be a positive integer")
    count = len(names)
    if max_size is not None and (type(max_size) is not int or max_size < 0):
        raise ValueError("maximum group size must be a nonnegative integer")
    maximum_size = count if max_size is None else min(count, max_size)
    total = sum(comb(count, size) for size in range(2, maximum_size + 1))
    if count < 2 or maximum_size < 2:
        return GroupBatch((), None, (), True, total, 0)
    priorities = [names] if count <= maximum_size else []
    accelerators = tuple(name for name in names if name != "cpu")
    if 2 <= len(accelerators) <= maximum_size and accelerators != names:
        priorities.append(accelerators)
    sizes = tuple(size for size in range(2, maximum_size + 1) if size != count)
    maxima = tuple(comb(count, size) for size in sizes)
    state = {"version": 1, "names": list(names), "maximum_size": maximum_size, "priority": 0,
             "positions": [0] * len(sizes), "size_index": 0, "emitted": 0}
    if isinstance(cursor, dict):
        positions = cursor.get("positions")
        integers = (cursor.get("priority"), cursor.get("size_index"), cursor.get("emitted"))
        duplicate_index = next((sizes.index(len(group)) for group in priorities if len(group) in sizes), None)
        duplicates = (int(positions[duplicate_index] >= 2) if duplicate_index is not None
                      and isinstance(positions, list) and len(positions) == len(sizes)
                      and type(positions[duplicate_index]) is int else 0)
        if (cursor.get("version") == 1 and cursor.get("names") == list(names)
                and cursor.get("maximum_size", count) == maximum_size
                and all(type(value) is int for value in integers)
                and 0 <= integers[0] <= len(priorities)
                and 0 <= integers[1] < max(1, len(sizes)) and 0 <= integers[2] <= total
                and isinstance(positions, list) and len(positions) == len(sizes)
                and all(type(value) is int and 0 <= value <= maximum
                        for value, maximum in zip(positions, maxima))
                and (integers[0] == len(priorities) or not any(positions))
                and integers[2] == integers[0] + sum(positions) - duplicates):
            state.update(priority=integers[0], size_index=integers[1], emitted=integers[2],
                         positions=list(positions))

    def checkpoint():
        if state["emitted"] == total:
            return None
        return {**state, "names": list(names), "positions": list(state["positions"])}

    groups, checkpoints = [], []
    priority_set = set(priorities)
    while len(groups) < limit and state["emitted"] < total:
        if state["priority"] < len(priorities):
            group = priorities[state["priority"]]
            state["priority"] += 1
        else:
            group = None
            for _ in sizes:
                index = state["size_index"]
                state["size_index"] = (index + 1) % len(sizes)
                position = state["positions"][index]
                if position >= maxima[index]:
                    continue
                state["positions"][index] += 1
                candidate = _group_at(names, sizes[index], position)
                if candidate not in priority_set:
                    group = candidate
                    break
            if group is None:
                if all(value == maximum for value, maximum in zip(state["positions"], maxima)):
                    break
                continue
        state["emitted"] += 1
        groups.append(group)
        checkpoints.append(checkpoint())
    complete = state["emitted"] == total
    return GroupBatch(tuple(groups), checkpoint(), tuple(checkpoints), complete, total, state["emitted"])


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
