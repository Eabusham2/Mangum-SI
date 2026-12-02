"""Qualified CPU fan-out within the same overlapping residual expert graph.

No top-k isolation, second model, weight copy, training parallelism or CUDA/MPS
speed claim. The unchanged graph-order sum is used in both paths. An actual
same-input, unchanged-owner comparison precedes selecting the parallel path;
process-local evidence is invalidated by shape/budget/learned-state changes.
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager, nullcontext

import torch

from .acceleration import acceleration_enabled
from .native_core_paging import suppress_native_activity_observation
from .offload import NeuralStateResourcePause
from .operation_auto_registry import PRIVATE_OPERATION
from .parallel_regions import admitted_region_width, independent_region_wave
from .parameter_diagnostics import native_parameter_read_only
from .reply_execution_planner import inference_thread_stopped


@contextmanager
def _read_only_worker():
    # Torch's gradient mode is thread-local, unlike Python ContextVars.
    with torch.no_grad(), native_parameter_read_only():
        yield


def _combine_ordered_pair(mixed, values, routing, indices):
    """Consume two completed expert outputs without a pack or new lease."""
    tensor = getattr(torch, "Tensor", None)
    if type(mixed) is not tensor or len(indices) != 2 or mixed.numel() < 16384:
        return False
    if sys.platform != "darwin" or sys.gettrace() is not None or sys.getprofile() is not None:
        return False
    from .exact_prefix_reuse import _autocast_active, _modes_clear
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    if (not ordinary_native_observers_qualified() or not _modes_clear() or _autocast_active()
            or torch.autograd.forward_ad._current_level >= 0):
        return False
    batch = mixed.shape[0]
    operands = (mixed, *values, routing)
    if (any(type(value) is not tensor or value.device.type != "cpu" or value.dtype != torch.float32
            or value.requires_grad or value.is_conj() or value.is_neg() or not value.is_contiguous()
            for value in operands)
            or any(value.shape != mixed.shape for value in values)
            or routing.ndim != 2 or routing.shape[0] != batch):
        return False
    from .packed_native_kernel import _library
    combine = getattr(_library(), "omni_ordered_expert_pair_f32", None)
    if combine is None:
        return False
    addresses = tuple(value.data_ptr() for value in operands)
    return not any(address % 4 for address in addresses) and combine(*addresses,
        batch, mixed.numel() // batch, routing.shape[1], *indices) == 0


def expert_residual(owner, hidden, routing, expert_type, *, active_indices, activation_mask):
    """Qualify only the current ordered active set, or use its serial path."""
    active_indices = tuple(active_indices)
    if (any(type(index) is not int or not 0 <= index < len(owner.experts) for index in active_indices)
            or active_indices != tuple(sorted(set(active_indices)))):
        raise ValueError("active expert indices must be ordered, unique and owned")
    if not acceleration_enabled() or PRIVATE_OPERATION.get(): return None
    pager = owner._working_pager()
    policy = getattr(pager, "resource_policy", None)
    from .basic_generation import basic_generation_domain
    basic = basic_generation_domain(owner)
    if basic is not None and basic._learning_step is not None:
        # A no-grad operational cue still borrows that SAME real host Step;
        # copied worker ContextVars cannot turn workers into Step issuers.
        return None
    if (owner.training or torch.is_grad_enabled() or hidden.device.type != "cpu" or pager is None
            or not callable(getattr(policy, "reserve_ram", None)) or len(active_indices) < 2
            or any(type(owner.experts[index]) is not expert_type or owner.experts[index].training for index in active_indices)):
        return None
    samples = hidden.numel() // hidden.shape[-1]
    width = int(hidden.shape[-1])
    # Bounds live normalization, quantization, SwiGLU, integer output blocks,
    # concatenation/reduction, retained residual and worker-control scratch.
    inner = max(int(owner.experts[index].network.down.in_features) for index in active_indices)
    scratch = samples * 64 * (width + inner) + 128 * max(width, inner) + 2 * 1024 * 1024
    try:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    except OSError:
        owner.last_expert_execution = {"mode": "serial", "reason": "cpu-affinity-unavailable"}
        return None
    intraop_threads = torch.get_num_threads()
    workers = admitted_region_width(len(active_indices), cpu_count=cpus, intraop_threads=intraop_threads,
        scratch_bytes=scratch, compute_budget=int(pager.device_tile_budget_bytes))
    if workers < 2:
        return None
    status = policy.status() if callable(getattr(policy, "status", None)) else None
    if not isinstance(status, dict) or status.get("ramAdmissionVerified") is not True:
        return None
    own_budget, global_budget = status.get("systemRamBudgetBytes"), status.get("globalRamCeilingBytes")
    if type(own_budget) is not int or own_budget < 0 or type(global_budget) is not int or global_budget < 0:
        return None
    # Selected grants belong in qualification identity; sampled RSS and live
    # headroom deliberately do not. Every actual wave reserves them afresh.
    quota = status.get("sharedQuota") or {}
    budget_identity = (id(policy), own_budget, global_budget,
        quota.get("ownerRamCeilingBytes"), status.get("managedMemoryScope"),
        status.get("managedMemoryRootPid"), status.get("globalManagedMemoryRootPid"))
    native_pager = getattr(owner, "native_core_pager", None)
    def learned_identity():
        return ((id(native_pager), native_pager.learning_revision) if native_pager is not None
            else owner._generation_signature(None))
    signature = (learned_identity(), tuple(hidden.shape), str(hidden.dtype), workers, intraop_threads, budget_identity,
        int(pager.device_tile_budget_bytes), tuple(id(expert) for expert in owner.experts), active_indices, activation_mask)
    if signature[0] is None: return None
    prior = getattr(owner, "_qualified_expert_parallel", None)

    def serial():
        mixed = torch.zeros_like(hidden)
        for index in active_indices:
            if inference_thread_stopped(): raise InterruptedError("native expert owner was stopped")
            mixed = mixed + owner.experts[index](hidden) * routing[:, index, None, None]
        return mixed

    def parallel(*, preadmitted=False):
        mixed = torch.zeros_like(hidden)
        for start in range(0, len(active_indices), workers):
            indices = active_indices[start:start + workers]
            count = len(indices)
            if count == 1:
                if inference_thread_stopped(): raise InterruptedError("native expert owner was stopped")
                index = indices[0]
                mixed = mixed + owner.experts[index](hidden) * routing[:, index, None, None]
                continue
            # Admission happens before dispatch; it remains held while the
            # parent consumes this wave, not just during a preflight check.
            tasks = [lambda expert=owner.experts[index]: expert(hidden) for index in indices]
            with independent_region_wave(tasks,
                    reserve=(nullcontext if preadmitted else lambda: policy.reserve_ram(scratch * count, "concurrent same-brain CPU expert wave")),
                    worker_scope=_read_only_worker, cancelled=inference_thread_stopped) as values:
                if not _combine_ordered_pair(mixed, values, routing, indices):
                    for index, value in zip(indices, values):
                        mixed = mixed + value * routing[:, index, None, None]
        return mixed

    if prior is not None and prior["signature"] == signature:
        owner.last_expert_execution = {**prior["evidence"], "reusedOwnerQualification": True}
        return parallel() if prior["parallel"] else None

    # Do not switch a default based on a guessed speed or unordered sum. Both
    # candidates are pure inference over the same actual packed owners/data.
    # The outer lease includes the baseline held during the second candidate.
    try:
        held = policy.reserve_ram(scratch * (workers + 1), "paired CPU expert output qualification")
    except NeuralStateResourcePause:
        owner.last_expert_execution = {"mode": "serial", "reason": "parallel-qualification-headroom-unavailable"}
        return None
    with held, _read_only_worker(), suppress_native_activity_observation():
        started = time.perf_counter_ns(); baseline = serial(); serial_ns = time.perf_counter_ns() - started
        started = time.perf_counter_ns(); candidate = parallel(preadmitted=True); parallel_ns = time.perf_counter_ns() - started
        unchanged = learned_identity() == signature[0]
        if not unchanged:
            owner._qualified_expert_parallel = None
            owner.last_expert_execution = {"mode": "aborted", "reason": "expert-owner-changed-during-qualification"}
            raise RuntimeError("native expert owner changed during paired qualification; no result was selected")
        equal = bool(torch.equal(baseline, candidate))
        chosen = equal and unchanged and parallel_ns < serial_ns
        evidence = {"mode": "parallel-cpu-threads" if chosen else "serial",
            "activeExperts": len(active_indices), "totalExperts": len(owner.experts), "activationMask": activation_mask,
            "workers": workers if chosen else 1, "pairedSamples": 1, "exactOutputEqual": equal,
            "ownerUnchanged": unchanged, "serialNanoseconds": serial_ns, "parallelNanoseconds": parallel_ns,
            "sameBrain": True, "sameInput": True, "orderedReduction": True,
            "speedEvidence": "one-actual-owner-input-pair-not-general-speed-guarantee"}
        owner._qualified_expert_parallel = {"signature": signature, "parallel": chosen, "evidence": evidence}
        owner.last_expert_execution = evidence
    # An active map request needs a real selected pass, not one of the private
    # qualification trials. Otherwise return the already computed selection.
    if getattr(getattr(owner, "native_core_pager", None), "_observation_requests", None):
        return parallel() if chosen else serial()
    return candidate if chosen else baseline
