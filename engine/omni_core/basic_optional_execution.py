"""One Basic canonical read, genuinely projected on a qualified coprocessor.

Only encoded bytes, shared group scales and activity cross the device link.
The actual Basic owner/learning domain remains CPU-owned. This is not a
whole-brain device migration and never substitutes another learned model.
"""
from __future__ import annotations

import torch

from .accelerator_storage import optional_storage_execution, optional_allocator_limit, synchronize_optional_device


_CONTROL_BYTES = 128 * 1024
_KERNEL_SCRATCH_BYTES = 1024 * 1024
_MIN_ALLOCATOR_GROWTH_BYTES = 4 * 1024 * 1024


def basic_projection_device(policy):
    target = policy.__dict__.get("_basic_projection_device", "cpu")
    if target != "cpu" and not optional_storage_execution(target):
        raise RuntimeError("Basic packed projection lost its exact optional target")
    return target


def require_basic_native_target(policy, device, *, cancelled=None):
    target = str(device).lower()
    if not optional_storage_execution(target):
        raise ValueError("Basic projection requires its exact registered optional device")
    from .optional_packed_kernels import qualify_native_packed_backend, native_packed_capability
    qualify_native_packed_backend(policy, target, cancelled=cancelled, architecture="basic3")
    observed = policy.device_resources.topology(fresh=True)
    row = next((item for item in observed["devices"] if item.get("executionDevice") == target), None)
    capability = None if row is None else native_packed_capability(target, architecture="basic3", device_snapshot=row)
    if (capability is None or capability.cpu_fallback_disabled is not True
            or not {"basic_f32", "basic_input_gradient_f32"}.issubset(capability.operations)):
        raise NotImplementedError("The selected device has no qualified Basic radix3/g128 projection and adjoint; CPU substitution is not permitted")
    if row.get("unifiedMemory") is not False or row.get("memoryGroupId") == "ram:system":
        raise NotImplementedError("Basic projection staging needs a verified dedicated accelerator memory pool")
    return capability


def basic_projection_control_bytes(policy):
    return _CONTROL_BYTES if basic_projection_device(policy) != "cpu" else 0


def projection_working_set(layout, batch, operation):
    if type(batch) is not int or batch < 0 or operation not in ("forward", "input-adjoint"):
        raise ValueError("Basic projection scratch needs exact activity geometry")
    incoming = layout.columns if operation == "forward" else layout.rows
    outgoing = layout.rows if operation == "forward" else layout.columns
    # CPU output custody is separate. This is the simultaneous device peak,
    # including bounded rank limbs, finite checks and arithmetic temporaries.
    amount = layout.weights.payload_bytes + 4 * batch * (incoming + outgoing) + _KERNEL_SCRATCH_BYTES
    if operation == "forward" and layout.bias:
        amount += layout.bias_stream.payload_bytes + 4 * batch * (layout.rows + 1)
    if not 0 <= amount <= (1 << 53) - 1:
        raise ValueError("Basic projection working set exceeds exact safe byte arithmetic")
    return amount


def select_basic_projection_placement(config, policy, *, current_device="cpu", torch_module=None, cancelled=None):
    """Measured Basic coprocessor choice, never whole-domain placement."""
    from .native_auto_placement import (choose_measured_native_placement, _admitted,
        measure_selected_memory_tiers, NativeAutoProbeCleanupPending, PROBE_RAM_BYTES)
    result = choose_measured_native_placement(None, (), current_device=current_device, basic=True)
    if getattr(policy, "_cooperative_basic_projection_auto", False) is True:
        # Whole-domain placement remains CPU. The actual operator adapter
        # measures CPU/all eligible devices/mixes with transfers and its
        # original F64 law, not a memory-copy proxy or FP32 substitution.
        return {**result, "targetDevice": "cpu", "reason": "basic-per-operation-measured-routing",
            "projectionSelection": "original-law-measured-device-partitions"}
    descriptor = getattr(config, "native_architecture", None)
    plan = descriptor.get("constructorPlan") if isinstance(descriptor, dict) else None
    counts = plan.get("counts") if isinstance(plan, dict) else None
    maximum = counts.get("maximumOwnerPayloadBytes") if isinstance(counts, dict) else None
    if maximum is None and isinstance(descriptor, dict) and descriptor.get("formatVersion") == 7:
        from .basic_ternary_layout import BasicOwnerLayout
        owners = descriptor.get("owners")
        if isinstance(owners, list) and owners:
            maximum = max(BasicOwnerLayout(item["rows"], item["columns"], item["bias"]).payload_bytes
                for item in owners)
    if type(maximum) is not int or maximum < 0:
        return {**result, "reason": "basic-projection-working-set-unknown"}
    minimum = maximum + _KERNEL_SCRATCH_BYTES + PROBE_RAM_BYTES
    manager = policy.device_resources
    try:
        topology = manager.topology()
        candidates, _status = _admitted(policy, topology, minimum)
        identities = []
        for target in candidates:
            if not optional_storage_execution(target):
                continue
            row = next(item for item in topology["devices"] if item.get("executionDevice") == target)
            grant = policy.shared_ledger.device_grant(policy.shared_resource_owner_id, target)
            identity = (id(manager), tuple(str(row.get(key)) for key in
                ("id", "kind", "backend", "executionDevice", "memoryGroupId", "unifiedMemory", "totalBytes")),
                tuple(sorted(grant.items())))
            identities.append((target, identity))
        attempted = policy.__dict__.setdefault("_optional_basic3_native_qualification_identities", set())
        # Bound history to currently admitted interfaces/grants, rather than
        # accumulating every old grant or retrying free-memory revisions.
        attempted.intersection_update(identity for _target, identity in identities)
        for target, identity in identities:
            if identity in attempted:
                continue
            try:
                require_basic_native_target(policy, target, cancelled=cancelled)
            except InterruptedError:
                raise
            except (RuntimeError, ValueError, OSError, TypeError) as error:
                if getattr(error, "retirement_owner", None) is not None:
                    raise
            attempted.add(identity)
        measured = measure_selected_memory_tiers(policy, minimum=minimum,
            torch_module=torch_module, cancelled=cancelled)
        admitted, _status = _admitted(policy, measured, minimum, native_minimum=True)
        return choose_measured_native_placement(measured, admitted, current_device=current_device,
            basic=True, architecture="basic3")
    except InterruptedError:
        raise
    except (RuntimeError, ValueError, OSError, AttributeError, TypeError, MemoryError) as error:
        if isinstance(error, NativeAutoProbeCleanupPending) or getattr(error, "retirement_owner", None) is not None:
            raise
        return {**result, "reason": "measurement-or-admission-unavailable", "detail": type(error).__name__}


def _finite(value):
    flat = value.reshape(-1)
    for start in range(0, flat.numel(), 65536):
        if not bool(torch.isfinite(flat[start:start + 65536]).all().item()):
            raise ValueError("Basic optional projection refuses nonfinite activity/output")


class BasicProjectionWorkspace:
    """Retained by its original BasicReadSource through every cleanup ACK."""
    def __init__(self, source):
        from .basic_packed_owner import BasicReadSource
        if type(source) is not BasicReadSource or source._optional_projection is not None:
            raise TypeError("Basic device workspace requires its original idle read source")
        self.source, self.policy = source, source._identity()._policy
        self.target = basic_projection_device(self.policy)
        self.capability, self.lease = None, None
        self.values, self.closed, self.closing = [], False, False
        self.admission_unknown = False
        source._optional_projection = self

    def require(self):
        self.source.require()
        if (self.closed or self.source._optional_projection is not self
                or basic_projection_device(self.policy) != self.target):
            raise RuntimeError("Basic optional source/target changed during its original read")
        if self.capability is not None:
            from .optional_packed_kernels import native_packed_capability
            if native_packed_capability(self.target, architecture="basic3") is not self.capability:
                raise RuntimeError("Basic optional packed capability expired during its original read")

    def _admit(self, amount):
        manager, ledger = self.policy.device_resources, self.policy.shared_ledger
        status = self.policy.require_device(self.target, amount, "Basic packed projection coprocessor")
        if status is None:
            raise RuntimeError("Basic optional projection has no Main-issued device allocation")
        self.require()
        def observe(_grant):
            return self.policy.device_budget(self.target, fresh=True)
        def apply_limit(grant, maximum):
            capacity = status.get("capacityBytes")
            if (type(capacity) is not int or capacity < 1 or maximum <= 0
                    or maximum > min(grant.get("process_allocator_ceiling", grant["ceiling"]), capacity)):
                raise RuntimeError("Basic optional allocator lost its exact Main envelope")
            return optional_allocator_limit(torch, self.target, maximum / capacity)
        self.admission_unknown = True
        try:
            self.lease = ledger.reserve_device_allocation(self.policy.shared_resource_owner_id, self.target, amount,
                observe=observe, apply_limit=apply_limit,
                maximum_growth_bytes=max(_MIN_ALLOCATOR_GROWTH_BYTES, amount))
            self.admission_unknown = False
        except BaseException as error:
            # Recover only an exact original ledger frame/row after a lost
            # return ACK. Never guess that an admission callback did nothing.
            from .shared_resource_ledger import SharedResourceLedger, SharedDeviceAllocationLease
            trace = error.__traceback__
            while trace is not None:
                frame = trace.tb_frame
                if (frame.f_code is SharedResourceLedger.reserve_device_allocation.__code__
                        and frame.f_locals.get("self") is ledger
                        and frame.f_locals.get("owner") == self.policy.shared_resource_owner_id
                        and frame.f_locals.get("execution_device") == self.target
                        and frame.f_locals.get("byte_count") == amount):
                    token = frame.f_locals.get("token")
                    with ledger._transaction() as db:
                        row = db.execute("SELECT owner,execution_device FROM ultra_device_leases WHERE token=?", (token,)).fetchone()
                    if row is not None:
                        grant = frame.f_locals.get("grant")
                        self.lease = SharedDeviceAllocationLease(ledger, token, grant)
                        self.lease.observer = lambda: observe(grant)
                    self.admission_unknown = False
                    break
                trace = trace.tb_next
            from .shared_resource_ledger import SharedQuotaPause
            if isinstance(error, SharedQuotaPause):
                from .offload import NeuralStateResourcePause
                raise NeuralStateResourcePause("Basic packed projection awaits its selected accelerator allocation",
                    {**error.status, "paused": True, "recoverable": True}) from error
            raise
        self.require()

    def _stage(self, value):
        self.require()
        result = value.to(device=self.target, copy=True)
        self.values.append(result)
        self.require()
        if str(result.device) != self.target:
            raise RuntimeError("Basic optional transfer silently changed the execution device")
        return result

    def execute(self, activity, output):
        self.require()
        self.capability = require_basic_native_target(self.policy, self.target)
        self.require()
        owner, operation = self.source._owner, self.source._operation
        layout, batch = owner.layout, self.source._geometry[1]
        self._admit(projection_working_set(layout, batch, operation))
        buffers = dict(owner._canonical())
        codes, scales = self._stage(buffers["_basic_codes"]), self._stage(buffers["_basic_scales_le"])
        incoming = layout.columns if operation == "forward" else layout.rows
        native_activity = self._stage(activity.reshape(batch, incoming))
        _finite(native_activity)
        from .optional_packed_kernels import packed_float_forward, packed_float_input_gradient
        kernel = packed_float_forward if operation == "forward" else packed_float_input_gradient
        result = kernel(native_activity, codes, scales, codec="basic3", width=layout.columns, rows=layout.rows)
        self.values.append(result)
        self.require()
        if str(result.device) != self.target or result.dtype != torch.float32:
            raise RuntimeError("Basic packed primitive returned another device/precision")
        if operation == "forward" and layout.bias:
            bias_codes = self._stage(buffers["_basic_bias_codes"])
            bias_scales = self._stage(buffers["_basic_bias_scales_le"])
            ones = self._stage(self.source._ones)
            bias = packed_float_forward(ones, bias_codes, bias_scales, codec="basic3", width=1, rows=layout.rows)
            self.values.append(bias)
            self.require()
            result.add_(bias)
        _finite(result)
        self.require()
        output.copy_(result.reshape(output.shape))
        synchronize_optional_device(torch, self.target)
        self.require()

    def close(self):
        if self.closed:
            return
        if self.closing:
            raise RuntimeError("Basic optional workspace cleanup cannot reenter")
        self.closing = True
        try:
            if self.admission_unknown:
                raise RuntimeError("Basic optional admission return fate remains unknown")
            if self.values:
                synchronize_optional_device(torch, self.target)
                self.values.clear()
                synchronize_optional_device(torch, self.target)
            if self.lease is not None:
                self.lease.release()
                self.lease = None
            self.source._optional_projection, self.closed = None, True
        finally:
            self.closing = False


__all__ = ["BasicProjectionWorkspace", "basic_projection_device", "basic_projection_control_bytes",
    "require_basic_native_target", "projection_working_set", "select_basic_projection_placement"]
