"""Exact private Ponder activity at a completed pass boundary, not weights."""
from __future__ import annotations

import math


class NativePonderSuspended(Exception):
    def __init__(self, frontier):
        super().__init__("private Ponder reached its exact suspension frontier")
        self.frontier = frontier


class NativeActivitySuspended(Exception):
    """The activity callback retained a pending decision; speech is uncommitted."""


_FIELDS = {"format", "version", "seed", "confidence", "noise", "current", "refined", "liquidState",
    "membrane", "spikeCount", "exploration", "anchor", "passes", "routerSteps", "finalDelta",
    "schedulerYields", "elapsedSeconds"}


def validate_ponder_frontier(value, *, combined, internal, liquid, membrane, spike_count, seed, confidence, noise):
    import torch
    if (type(value) is not dict or set(value) != _FIELDS or value["format"] != "omni-private-ponder-frontier"
            or value["version"] != 1 or type(value["version"]) is not int
            or type(value["seed"]) is not int or value["seed"] != int(seed)
            or value["confidence"] != float(confidence) or value["noise"] != float(noise)):
        raise ValueError("private Ponder frontier lost its exact decision identity")
    for name in ("passes", "routerSteps", "schedulerYields"):
        if type(value[name]) is not int or value[name] < 0: raise ValueError("private Ponder frontier count is invalid")
    for name in ("finalDelta", "elapsedSeconds", "confidence", "noise"):
        if type(value[name]) not in {float, int} or not math.isfinite(value[name]) or value[name] < 0:
            raise ValueError("private Ponder frontier value is invalid")
    for name, expected in (("current", combined), ("refined", internal), ("liquidState", liquid),
            ("membrane", membrane), ("spikeCount", spike_count), ("exploration", combined), ("anchor", combined)):
        tensor = value[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != expected.shape or tensor.dtype != expected.dtype
                or tensor.device != expected.device or not bool(torch.isfinite(tensor).all())):
            raise ValueError("private Ponder activity changed its owned shape, device or values")
    return value
