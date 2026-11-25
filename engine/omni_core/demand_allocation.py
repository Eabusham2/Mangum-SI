"""Pure opt-in RCC demand sizing, not allocation or grant authority.

The current selected ceiling is a starting point. A real operation's measured
total demand may increase that ceiling only inside both the measured safe
capacity and its supplied reviewed authorization. Stored preferences are not
mutated. Keep the integer rule aligned with main/demandAllocation.ts.
"""
from __future__ import annotations


POLICY = "rcc-demand-auto-increase-v1"
MAX_SAFE = (1 << 53) - 1


def _bytes(value, name):
    if type(value) is not int or not 0 <= value <= MAX_SAFE:
        raise ValueError(name + " must be an exact nonnegative safe byte count")
    return value


def demand_allocation_increase(*, current_ceiling_bytes, capacity_bytes,
                               authorized_maximum_bytes, required_bytes,
                               enabled, auto_increase):
    """Return DATA; every actual RAM/device/write admission still applies.

    A demand at exactly ninety percent triggers growth. Whole-percentage
    rounding avoids repeated one-byte selection updates. A remembered ceiling
    never shrinks merely because a drive becomes occupied; lower physical
    availability is enforced by the existing live admission path instead.
    """
    current = _bytes(current_ceiling_bytes, "current ceiling")
    capacity = _bytes(capacity_bytes, "safe capacity")
    authorized = _bytes(authorized_maximum_bytes, "reviewed maximum")
    required = _bytes(required_bytes, "measured demand")
    if type(enabled) is not bool or type(auto_increase) is not bool:
        raise ValueError("RCC demand switches must be explicit booleans")
    maximum = min(capacity, authorized)
    recommended = required * 10 // 9 + 1 if required else 0
    # A remembered selection is not authority after its reviewed grant is
    # lowered/revoked. Clamp operation bytes, never resize learned state.
    chosen = min(current, authorized) if enabled else 0
    if enabled and auto_increase and required and required * 10 >= current * 9:
        target = min(maximum, recommended)
        percent = min(100, (target * 100 + capacity - 1) // capacity) if capacity else 0
        chosen = max(chosen, min(maximum, capacity * percent // 100))
    effective = ((chosen * 10000 + capacity - 1) // capacity) / 100 if capacity and chosen <= capacity else None
    return {
        "policy": POLICY,
        "ceilingBytes": chosen,
        "baselineCeilingBytes": current,
        "requiredBytes": required,
        "authorizedMaximumBytes": authorized,
        "safeCapacityBytes": capacity,
        "effectivePercent": effective,
        "raised": chosen > current,
        "grantBelowRememberedSelection": enabled and authorized < current,
        "fitsSelectedMargin": enabled and (required == 0 or required * 10 < chosen * 9),
        "recommendedCeilingBytes": recommended if recommended <= MAX_SAFE else None,
        "recommendedCeilingExceedsSafeInteger": recommended > MAX_SAFE,
        "requiresReviewedGrant": enabled and auto_increase and authorized < recommended <= capacity,
        "capacityInsufficient": recommended > capacity,
        "preferencesMutated": False,
    }

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

