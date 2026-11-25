"""Pure Ultra26 geometry/accounting over the existing native constructor map.

This does not select a model size or assert that the public Ultra tier is ready.
It provides exact encoded base projection bytes and explicit additional owner
charges so the eventual trusted preflight cannot bill Ultra as a16level model.
No neural runtime, saved brain or device measurement is imported.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .native_architecture import native_core_inventory


_MAX_SAFE_INTEGER = (1 << 53) - 1
_CHARGES = ("packedLearnedBytes", "learnedControlBytes", "activityBytes",
            "metadataReserveBytes", "scratchBytes")


def _integer(value, label):
    if type(value) is not int or not 0 <= value <= _MAX_SAFE_INTEGER:
        raise ValueError(label + " must be a nonnegative safe integer")
    return value


def ultra_projection_inventory(shape: Mapping) -> dict:
    """Exact sign2/strength5/resistance4 bytes, preserving each row's padding."""
    counts = {"logicalParameters": 0, "packedSignBytes": 0,
              "packedStrengthBytes": 0, "packedResistanceBytes": 0, "projectionOwners": 0}

    def observe(layout):
        width, rows, bias, repeat = (_integer(layout[name], name)
            for name in ("inputFeatures", "outputFeatures", "biasColumns", "repeat"))
        counts["projectionOwners"] += repeat
        counts["logicalParameters"] += repeat * (rows * width + bias)
        for key, bits in (("packedSignBytes", 2), ("packedStrengthBytes", 5), ("packedResistanceBytes", 4)):
            counts[key] += repeat * (rows * ((bits * width + 7) // 8) + (bits * bias + 7) // 8)

    baseline = native_core_inventory(shape, "block-sparse-v1", inventory_version=2,
                                     observe_projection=observe)
    if counts["logicalParameters"] != baseline["logicalParameters"] or counts["packedSignBytes"] != baseline["packedWeightBytes"]:
        raise ValueError("Ultra projection inventory lost native constructor coverage")
    counts["packedLearnedBytes"] = sum(counts[key] for key in
        ("packedSignBytes", "packedStrengthBytes", "packedResistanceBytes"))
    for name, value in counts.items():
        _integer(value, name)
    return counts


def ultra_cortical_inventory(shape: Mapping) -> dict:
    """Actual six-role projection/control geometry, without importing Torch.

    This is one explicit part of the complete tier, not a claim that baseline
    projections plus this scaffold include every new modality/action owner.
    Variable retained queues/tapes are admitted from actual activity at runtime.
    """
    from .ultra_cortex import CORTICAL_ROLES
    from .ultra_dynamics import _CONTROL_RANGES, _STATE_RANGES
    from .ultra_coordination_layout import COORDINATION_RANGES
    width = _integer(shape.get("dModel"), "cortical width")
    if width < 1:
        raise ValueError("cortical width must be positive")
    roles = len(CORTICAL_ROLES)
    controls = len(_CONTROL_RANGES) + len(COORDINATION_RANGES)
    owners = roles * roles
    counts = {"roleCount": roles, "projectionOwners": owners,
        "logicalParameters": owners * width * width,
        "packedSignBytes": owners * width * ((width * 2 + 7) // 8),
        "packedStrengthBytes": owners * width * ((width * 5 + 7) // 8),
        "packedResistanceBytes": owners * width * ((width * 4 + 7) // 8),
        "learnedCellControlCount": roles * controls * width,
        "learnedCellControlBytes": roles * controls * width,
        "creditRemainderBytes": roles * controls * width * 2,
        # Five scalar64 controls/counters and the scalar32 autograd trigger.
        "controlHeaderBytes": 5 * 8 + 4,
        "minimumFloat32CursorPayloadBytes": width * (roles * (len(_STATE_RANGES) * 4 + 16) + 4) + 8 + 4096,
        "retainedReadoutBytesPerToken": width * 4}
    counts["packedLearnedBytes"] = sum(counts[key] for key in
        ("packedSignBytes", "packedStrengthBytes", "packedResistanceBytes"))
    counts["compactControlPayloadBytes"] = sum(counts[key] for key in
        ("learnedCellControlBytes", "creditRemainderBytes", "controlHeaderBytes"))
    for key, value in counts.items():
        _integer(value, key)
    return counts


@dataclass(frozen=True)
class UltraOwnerCharge:
    owner_id: str
    packed_learned_bytes: int = 0
    learned_control_bytes: int = 0
    activity_bytes: int = 0
    metadata_reserve_bytes: int = 0
    scratch_bytes: int = 0

    def __post_init__(self):
        if not isinstance(self.owner_id, str) or not self.owner_id or len(self.owner_id) > 256 or "\0" in self.owner_id:
            raise ValueError("Ultra owner charge needs a stable nonempty identifier")
        for name in ("packed_learned_bytes", "learned_control_bytes", "activity_bytes",
                     "metadata_reserve_bytes", "scratch_bytes"):
            _integer(getattr(self, name), name)
        _integer(sum(self.values()), "complete Ultra owner charge")

    def values(self):
        return (self.packed_learned_bytes, self.learned_control_bytes, self.activity_bytes,
                self.metadata_reserve_bytes, self.scratch_bytes)


class UltraResourceInventory:
    """Stable owner identity prevents double-billing aliases or lost charges."""

    def __init__(self):
        self._owners: dict[str, UltraOwnerCharge] = {}
        self._aliases: dict[str, str] = {}

    def register(self, owner: UltraOwnerCharge) -> None:
        if not isinstance(owner, UltraOwnerCharge):
            raise TypeError("Ultra resource inventory requires an owner charge")
        if owner.owner_id in self._owners or owner.owner_id in self._aliases:
            raise ValueError("Ultra owner identity is already accounted")
        # Validate the entire new inventory before changing authoritative rows.
        _integer(sum(sum(row.values()) for row in self._owners.values()) + sum(owner.values()),
                 "complete Ultra inventory")
        self._owners[owner.owner_id] = owner

    def reference(self, alias: str, owner_id: str) -> None:
        if not isinstance(alias, str) or not alias or len(alias) > 256 or "\0" in alias:
            raise ValueError("Ultra alias needs a stable identifier")
        if alias in self._owners or alias in self._aliases or owner_id not in self._owners:
            raise ValueError("Ultra alias must name one already-accounted canonical owner")
        self._aliases[alias] = owner_id

    def totals(self, *, concurrent_scratch: bool = True) -> dict:
        if type(concurrent_scratch) is not bool:
            raise ValueError("scratch concurrency must be explicit boolean")
        columns = list(zip(*(row.values() for row in self._owners.values()))) if self._owners else [()] * 5
        result = dict(zip(_CHARGES, (sum(column) for column in columns)))
        if not concurrent_scratch:
            result["scratchBytes"] = max(columns[-1], default=0)
        result["residentPayloadAndMetadataReserveBytes"] = sum(result[key] for key in _CHARGES[:-1])
        result["admissionBytes"] = result["residentPayloadAndMetadataReserveBytes"] + result["scratchBytes"]
        result["canonicalOwnerCount"] = len(self._owners)
        result["aliasCount"] = len(self._aliases)
        return result

    def require_fits(self, available_bytes: int, *, concurrent_scratch: bool = True) -> dict:
        _integer(available_bytes, "available Ultra allocation")
        totals = self.totals(concurrent_scratch=concurrent_scratch)
        if totals["admissionBytes"] > available_bytes:
            raise MemoryError("complete Ultra allocation does not fit; no mechanism was disabled")
        return totals
