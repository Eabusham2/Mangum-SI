"""Pure layout for explicitly declared NEW Standard regional processing.

This adds no constructor dispatch or interpretation of old native descriptors.
The ordinary native16 sign/strength/resistance format remains unchanged.
"""
from __future__ import annotations

import math


FORMAT = "omni-standard-regional-revisiting"
VERSION = 2
_MAX = (1 << 53) - 1


def _integer(value, name, minimum=1):
    if type(value) is not int or not minimum <= value <= _MAX:
        raise ValueError("Standard regional " + name + " must be an exact bounded integer")
    return value


def standard_regional_geometry(width, regions=2, revisits=2):
    width, regions = _integer(width, "width"), _integer(regions, "region count", 2)
    revisits = _integer(revisits, "revisit rounds", 2)
    if (regions * regions + 4 * regions + 3) * width * width > _MAX:
        raise ValueError("Standard regional contact inventory exceeds exact arithmetic")
    return {"format": FORMAT, "version": VERSION, "width": width,
        "regions": regions, "revisits": revisits, "projectionScale": 1.0 / math.sqrt(width)}


def validate_standard_regional_geometry(value):
    if (type(value) is not dict or set(value) != {"format", "version", "width", "regions", "revisits", "projectionScale"}
            or type(value["format"]) is not str or type(value["version"]) is not int
            or type(value["projectionScale"]) is not float):
        raise ValueError("Standard regional geometry has another closed numeric protocol")
    expected = standard_regional_geometry(value["width"], value["regions"], value["revisits"])
    if value != expected: raise ValueError("Standard regional geometry differs from its declared native owners")
    return expected


def standard_regional_layout(width, regions=2, revisits=2):
    """Yield actual decoder.standard_regional owner paths without a giant list."""
    geometry = standard_regional_geometry(width, regions, revisits)
    def projection(name, outputs=1):
        return {"path": "decoder.standard_regional." + name, "name": name,
            "inputFeatures": width, "outputFeatures": outputs * width, "bias": False,
            "scale": geometry["projectionScale"]}
    for region in range(regions):
        yield projection("input.r%d" % region)
    for source in range(regions):
        for target in range(regions):
            if source != target:
                yield projection("bridge.r%d_to_r%d" % (source, target))
    for name in ("query", "key", "output"):
        yield projection(name)
    for region in range(regions):
        yield projection("dynamics.r%d" % region, 2)
        yield projection("branches.r%d" % region, 2)


def standard_regional_inventory(width, regions=2, revisits=2, *, batch=1,
        element_bytes=4, sequence_tokens=1, best_pick=False):
    """Exact fresh native16 payload plus separately labelled working allowances.

    Connection-state bytes combine four-bit strength and four-bit resistance.
    Row padding, scalar scale/rate, row resistance and monotonic empty parallel
    topology controls match PackedAdaptiveBitLinear. No Python-object size is
    represented as an exact tensor allocation. Future parallel contacts must
    be counted from the actual grown owner, not this fresh-layout declaration.
    """
    geometry = standard_regional_geometry(width, regions, revisits)
    batch, element_bytes = _integer(batch, "batch"), _integer(element_bytes, "element bytes")
    sequence_tokens = _integer(sequence_tokens, "sequence tokens")
    if type(best_pick) is not bool: raise ValueError("Standard Best Pick inventory needs an exact boolean scope")
    owners = regions * regions + 2 * regions + 3
    rows = (regions * regions + 4 * regions + 3) * width
    signs, connections = rows * ((width + 3) // 4), rows * width
    base = batch * regions * width * element_bytes
    branch = 2 * base if best_pick else 0
    state = 2 * base + branch
    calls = 3 * regions + 2 + revisits * (regions * regions + regions) + (4 * regions if best_pick else 0)
    factors = batch * width * (7 * regions + 4 + 2 * revisits * (regions * regions + regions) + (9 * regions if best_pick else 0))
    contribution = 2 * factors + 8 * batch * calls
    contribution_reserve = contribution + 4096 + 512 * calls
    snapshot_metadata = 65536 + sequence_tokens * 1024 + 4096 + 512 * calls
    contribution_history = contribution_reserve + snapshot_metadata
    # One live source and one independently admitted COW candidate are distinct.
    scratch = 65536 + batch * width * element_bytes * (
        12 * regions + 16 + revisits * (regions * regions + 5 * regions) + (6 * regions if best_pick else 0))
    contribution_scratch = 4096 + 128 * batch * width
    result = {"owners": owners, "logicalContacts": connections, "packedSignBytes": signs,
        "connectionStateBytes": connections, "packedLearnedStateBytes": signs + connections,
        "rowResistanceBytes": rows, "gainAndRateBytes": owners * 8,
        "parallelTopologyControlBytes": owners * 8, "autogradTriggerBytes": owners * 4,
        "metadataReserveBytes": owners * 16384,
        "sourceValidationScratchReserveBytes": 65536,
        "maximumProjectionBytes": 2 * width * ((width + 3) // 4) + 2 * width * width + 2 * width + 20,
        "maximumUpdateScratchBytes": min(64, 2 * width) * ((width + 3) // 4 * 4) * 256,
        "regionalStateBytes": state, "regionalCandidateBytes": state,
        "regionalRecentInputBytes": base, "regionalCompartmentBytes": branch,
        "regionalOrdinaryStateBytes": 2 * base, "regionalBestPickStateBytes": 4 * base,
        "retainedPredecessorBytes": state,
        "retainedReadoutBytes": batch * width * element_bytes,
        "contributionCalls": calls, "contributionFactorElements": factors,
        "contributionTensorBytes": contribution, "contributionMetadataReserveBytes": 4096 + 512 * calls,
        "contributionReserveBytes": contribution_reserve,
        "contributionHistoryReserveBytes": contribution_history,
        "contributionScratchReserveBytes": contribution_scratch,
        "contributionSnapshotMetadataReserveBytes": snapshot_metadata,
        "prefixMetadataReserveBytes": 4096 + batch * 32,
        "sourceIdentityReserveBytes": 65536 + sequence_tokens * (1024 + batch * 16) + batch * width * element_bytes * 2,
        "historyRootReserveBytes": 65536 + sequence_tokens * 1024 + batch * width * element_bytes + contribution_history,
        "historyForkReserveBytes": 2 * state + 65536 + sequence_tokens * 1024 + batch * width * element_bytes + contribution_history,
        "generationForkReserveBytes": (2 * state + 65536 + sequence_tokens * 1024 + batch * width * element_bytes
            + contribution_history + 65536 + sequence_tokens * (1024 + batch * 16) + batch * width * element_bytes * 2),
        "transitionScratchReserveBytes": scratch + contribution_scratch,
        "sequenceOutputReserveBytes": batch * sequence_tokens * width * element_bytes * 2,
        "revisitRounds": geometry["revisits"]}
    if any(value > _MAX for value in result.values()):
        raise ValueError("Standard regional byte inventory exceeds exact arithmetic")
    return result


__all__ = ["FORMAT", "VERSION", "standard_regional_geometry",
    "validate_standard_regional_geometry", "standard_regional_layout", "standard_regional_inventory"]
