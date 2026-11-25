"""Optional Standard I8 projection alongside the unchanged CPU-owned brain.

No allocation selection is rewritten. Only an explicitly selected graph NPU
may be used, under its current RCC shared-RAM budget and a RAM lease. Ordinary
CPU forward, all floating/gradient paths, Basic and Ultra remain untouched.
"""
from __future__ import annotations

import numpy as np

from .graph_npu import (COMPILATION_RAM_BYTES, PROJECTION_SCRATCH_BYTES, GraphNpuUnavailable,
    get_graph_npu_runtime, is_graph_npu_device, project_i8)
from .operation_auto_registry import PRIVATE_OPERATION
from .packed_native_kernel import is_original_standard_i8_operator


def _projection_cancelled(policy):
    from .working_attention_paging import _ACTIVE_CANCELLATION
    def cancelled():
        scoped = _ACTIVE_CANCELLATION.get()
        if scoped is not None and getattr(scoped[0], "resource_policy", None) is policy:
            callback = scoped[1]
        else:
            callback = getattr(policy, "_learning_cancel_check", None)
        return bool(callback()) if callable(callback) else False
    return cancelled


def maybe_graph_npu_projection(function, activity, signs, states, width, rows, owner, *, transpose=False):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled() or PRIVATE_OPERATION.get():
        return None  # Do not relabel a private CPU trial or tick world callbacks.
    from .trusted_backend_extensions import current_backend_fingerprint
    if current_backend_fingerprint() is not None:
        return None
    if (not is_original_standard_i8_operator(function) or transpose
            or owner is None or getattr(getattr(activity, "device", None), "type", None) != "cpu"):
        return None
    import torch
    if activity.dtype != torch.int8:
        return None
    pager = getattr(owner, "_native_core_pager", None)
    policy = getattr(pager, "shared_resource_policy", None)
    manager = getattr(policy, "device_resources", None)
    if manager is None:
        return None
    selected = [item["deviceId"] for item in manager.settings["allocations"]
        if item["enabled"] and is_graph_npu_device(item["deviceId"])]
    if not selected:
        return None
    observed = {item["id"]: item for item in manager.topology()["devices"]}
    candidates = [observed[identity] for identity in selected if identity in observed
        and observed[identity].get("projectionOnly") is True
        and observed[identity].get("executionDevice") == identity]
    if not candidates:
        raise GraphNpuUnavailable("the explicitly selected integrated NPU is unavailable; CPU substitution is not permitted")
    # Respect the existing explicit selection order; never replace it with a
    # guessed CPU/GPU/NPU preference or edit percentages/context allocations.
    candidate = candidates[0]
    device = candidate["executionDevice"]
    amount = PROJECTION_SCRATCH_BYTES + activity.numel() + activity.shape[0] * rows * 16
    # The graph card bounds its own retained compiled session plus the next
    # scratch tile, while both continue using the one existing RAM pool.
    # Check this before a vendor compiler can allocate its retained cache.
    from .offload import NeuralStateResourcePause
    from .device_resources import DeviceResourceAdmissionError
    try:
        budget = manager.device_budget(device, policy.status(fresh_memory_sample=True), fresh=False)
    except DeviceResourceAdmissionError as error:
        raise NeuralStateResourcePause(str(error), error.status) from error
    ceiling, remaining = budget.get("ceilingBytes"), budget.get("remainingBytes")
    if (budget.get("enabled") is not True or budget.get("capacityMeasured") is not True
            or type(ceiling) is not int or ceiling < COMPILATION_RAM_BYTES + amount
            or type(remaining) is not int or remaining < amount):
        raise NeuralStateResourcePause("Integrated NPU cache and projection await the selected shared-RAM budget", budget)
    cancelled = _projection_cancelled(policy)
    runtime = get_graph_npu_runtime(device, policy=policy, qualify=True, cancelled=cancelled)
    # A catalog probe belongs to another process. Qualify this worker's real
    # session before the fresh device admission checks its local receipt.
    policy.require_device(device, amount, "integrated NPU Standard projection")
    with policy.reserve_ram(amount, "integrated NPU Standard projection buffers"):
        if signs.dtype != torch.uint8 or signs.device.type != "cpu" or signs.shape != (rows, (width * 2 + 7) // 8):
            raise ValueError("integrated NPU projection requires the original CPU packed signs")
        if states is not None and (states.dtype != torch.uint8 or states.device.type != "cpu" or states.shape != (rows, width)):
            raise ValueError("integrated NPU projection requires the original connection state bytes")
        def coefficients(row, count, column, columns):
            result = np.empty((count, columns), dtype=np.int8)
            for local in range(columns):
                index = column + local
                codes = ((signs[row:row + count, index // 4].to(torch.int16) >> ((index % 4) * 2)) & 3).numpy()
                if np.any(codes == 3):
                    raise ValueError("reserved packed sign code")
                gain = 1 if states is None else ((states[row:row + count, index].to(torch.int16).numpy() & 15) + 1)
                result[:, local] = (codes - 1) * gain
            return result
        result = project_i8(runtime, activity.detach().contiguous().numpy(), coefficients,
            width=width, rows=rows, cancelled=cancelled)
        # The actual existing CPU I64 result format is retained; no proxy
        # tensor lies about being an allocated Torch NPU tensor.
        return torch.from_numpy(result)
