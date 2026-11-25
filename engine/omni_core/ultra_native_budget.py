"""Actual Ultra hot-state partitioning without a whole-projection RAM floor.

Whole packed owners remain exact shared-page authorities. A tile residency
floor is deliberately a different quantity from their true total byte count.
The four ordinary tiers retain their existing budget function and fields.
"""
from __future__ import annotations

import math

from .native_core_paging import shared_native_residency_budget
from .offload import NeuralStateResourcePause
from .regional_execution import canonical_device


def _count(value, name):
    if type(value) is not int or not 0 <= value <= (1 << 53) - 1:
        raise ValueError("Ultra " + name + " must be an exact nonnegative safe byte count")
    return value


def ultra_native_residency_budget(brain, paging, device):
    if brain.config.hardware_tier != "ultra-workstation":
        raise ValueError("Ultra tile budgeting requires its explicit brain tier")
    readings = brain.resource_policy.status()
    heap = _count(paging.get("cpuHeapBytes", 0), "resident core bytes")
    if paging and paging.get("ultraNativePaging") is not True:
        raise ValueError("Ultra cannot interpret a legacy packed pager as a byte-owner pool")
    required = {"cpuHeapBytes", "minimumPackedTileBytes", "minimumPackedTileScratchBytes",
        "minimumRouterActivityTileBytes", "maximumPackedOwnerBytes", "corticalReadoutBytesPerToken"}
    if paging and not required.issubset(paging):
        raise ValueError("Ultra packed pool is missing authoritative tile/owner inventory")
    tile = _count(paging.get("minimumPackedTileBytes", 0), "minimum packed tile")
    scratch = _count(paging.get("minimumPackedTileScratchBytes", 0), "minimum tile scratch")
    router = _count(paging.get("minimumRouterActivityTileBytes", 0), "minimum router activity tile")
    whole = _count(paging.get("maximumPackedOwnerBytes", 0), "whole packed owner")
    readouts = _count(paging.get("corticalReadoutBytesPerToken", 0), "retained cortical readout bytes per token")
    budget = shared_native_residency_budget(readings,
        baseline_bytes=brain._native_residency_baseline_bytes, current_core_heap_bytes=heap)
    transfer = budget["trainingTransferPartitionBytes"]
    if scratch > transfer or tile + router > budget["residualEnvelopeBytes"] - transfer:
        raise NeuralStateResourcePause("Ultra exact tile/transfer minimum does not fit the selected allocation", {
            **budget, "minimumPackedTileBytes": tile, "minimumPackedTileScratchBytes": scratch,
            "minimumRouterActivityTileBytes": router, "maximumPackedOwnerBytes": whole,
            "noNeuralGeometryChanged": True, "noInputDropped": True, "paused": True})
    manual = getattr(brain.config, "working_memory_mode", "auto") == "manual"
    if manual and tile:
        widths = [int(module.n_heads * module.head_dim) for module in brain.decoder.modules()
                  if hasattr(module, "n_heads") and hasattr(module, "head_dim")]
        width, layers = max(widths or [brain.config.d_model]), len(widths) or brain.config.n_layers
        per_token = (sum(widths) * 8 if widths else width * layers * 8) + readouts
        page_tokens = max(1, min(256, transfer // max(1, 16 * width)))
        index = 96 + math.ceil(4096 * layers / page_tokens)
        workspace = 4 * max(8, brain.config.working_memory_slots // 4) * (2 * width + 1) + 12288 * layers
        requested = brain.config.max_seq_len * (per_token + index) + workspace
        room = max(0, budget["residualEnvelopeBytes"] - transfer - tile - router)
        requested = min(room, requested)
        chosen_core = max(tile + router, budget["residualEnvelopeBytes"] - transfer - requested)
        budget["manualContextRamReservationBytes"] = requested
        # Manual context uses actual admitted minima, not the automatic 55%
        # split. A single computation tile may legitimately need more than
        # that split; the remaining activity capacity then shrinks, not it.
        budget["corePartitionBytes"] = chosen_core
        budget["liveCoreHotBytes"] = min(budget["liveCoreHotBytes"], budget["corePartitionBytes"])
    if tile + router > budget["corePartitionBytes"]:
        raise NeuralStateResourcePause("Ultra exact computation tile exceeds the selected core partition", {
            **budget, "minimumPackedTileBytes": tile,
            "minimumRouterActivityTileBytes": router, "maximumPackedOwnerBytes": whole,
            "noNeuralGeometryChanged": True, "noInputDropped": True, "paused": True})
    # Recurrent packed contacts already use this same pool. Reserve only their
    # actual independent activity tile, never their full packed bytes again.
    budget["routerCoreReservationBytes"] = min(router, budget["corePartitionBytes"])
    budget["sharedCorePartitionBytes"] = budget["corePartitionBytes"]
    budget["corePartitionBytes"] -= budget["routerCoreReservationBytes"]
    budget["liveCoreHotBytes"] = min(budget["liveCoreHotBytes"], budget["corePartitionBytes"])
    by_device = paging.get("acceleratorAdmittedByDevice", {})
    admitted = _count(by_device.get(canonical_device(device), 0), "admitted device bytes") if type(by_device) is dict else 0
    hot = 0 if device.type == "cpu" else budget["corePartitionBytes"]
    free = readings.get("acceleratorFreeMemoryBytes")
    if device.type != "cpu" and type(free) is int:
        hot = min(hot, max(0, free) + admitted)
    configured = int(brain.config.training_accelerator_budget_bytes or 0)
    if device.type != "cpu" and configured: hot = min(hot, configured * 55 // 100)
    selected = brain.resource_policy.device_budget(device, readings)
    if selected is not None:
        budget["selectedDeviceBudget"] = selected
        if device.type == "cpu" and not selected["enabled"]: budget["liveCoreHotBytes"] = 0
        elif device.type != "cpu":
            hot = min(hot, max(0, int(selected["liveCeilingBytes"]) * 55 // 100),
                max(0, int(selected["remainingBytes"])) + admitted) if selected["enabled"] else 0
    budget.update(acceleratorCoreHotBytes=max(0, hot), coreResidencyUnit="ultra-packed-tile",
        minimumPackedTileBytes=tile, minimumPackedTileScratchBytes=scratch,
        maximumPackedOwnerBytes=whole, corticalReadoutBytesPerToken=readouts,
        recurrentPackedCacheShared=True, exactTileInventoryAvailable=bool(paging),
        deviceActivityAllocationVerified=False)
    return budget


__all__ = ["ultra_native_residency_budget"]
