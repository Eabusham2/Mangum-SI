"""Typed, private fixed-buffer placement inside ONE existing Ultra domain.

Packed weights/controls stay canonical packed CPU/disk authority. This moves
only the native forest's declared Tensor activity/fixed buffers, preserving
physical aliases, under its same main-granted allocator. No Module.to(),
legacy parameter reconstruction or alternate brain is involved. Complete host
qualification remains separate: this adapter does not remove the CPU guard.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import hashlib
import threading

import torch

from .ultra_device_activity import UltraDeviceActivity, current_device_activity
from .ultra_temporal import UltraTemporalPause


class UltraNativeDevicePreparationError(RuntimeError):
    def __init__(self, owner, *, committed, operation_error):
        self.retirement_owner, self.committed, self.operation_error = owner, committed, operation_error
        super().__init__("Ultra native device placement retains explicit cleanup ownership")


def _buffers(root):
    return tuple((module, name, value) for module in root.modules() for name, value in module._buffers.items()
        if isinstance(value, torch.Tensor))


def _signature(root):
    """Bounded CPU byte reads; no resource callback after the final check."""
    result, seen = [], {}
    for module, name, value in _buffers(root):
        if type(value) is not torch.Tensor or value.device.type != "cpu" or value.layout != torch.strided:
            raise UltraTemporalPause("fresh Ultra device placement requires exact CPU fixed/activity buffers")
        storage = value.untyped_storage()
        key = storage._cdata
        if key not in seen:
            extent = storage.nbytes() // value.element_size()
            raw = value.detach().as_strided((extent,), (1,), 0).view(torch.uint8)
            digest = hashlib.sha256()
            for start in range(0, raw.numel(), 65536):
                digest.update(raw[start:start + 65536].numpy().tobytes())
            seen[key] = digest.digest()
        result.append((id(module), name, id(value), key, storage.nbytes(), value._version, tuple(value.shape),
            tuple(value.stride()), value.storage_offset(), str(value.dtype), value.requires_grad, seen[key]))
    return tuple(result)


def _clear_closed_buffers(root, allocator):
    records = _buffers(root)
    for _module, _name, value in records:
        if value.device.type != "cpu" and not allocator.owns_storage(value):
            raise RuntimeError("closed Ultra forest contains an unowned device buffer")
    for module, name, value in records:
        if value.device.type != "cpu": module._buffers[name] = None


def _clear_closed_generation_activity(root):
    from .generation_invocation import GenerationMetadataOwner, GENERATION_FIELDS
    for module in root.modules():
        if isinstance(module, GenerationMetadataOwner):
            # These exact temporary fields are not learned weights or user
            # output ownership. A neural-state Tensor can retain its selected
            # trial, and hence the input window, even after its region closes.
            # Independent views/consumer refs retain their native leases.
            for name in GENERATION_FIELDS: module.__dict__.pop(name, None)


class UltraNativeDeviceAdapter:
    def __init__(self, host):
        from .ultra_native_brain_host import UltraNativeBrainHost
        if type(host) is not UltraNativeBrainHost or host.result is None or host._closed or host._phase is not None:
            raise ValueError("Ultra device placement requires its exact published idle native host")
        if getattr(host, "_device_adapter", None) is not None:
            raise ValueError("Ultra host already owns a device placement lifetime")
        self.host, self.result = host, host.result
        self.allocator = host.resources.device_allocator()
        self.target = self.allocator.native_target()
        self._lock, self._phase, self._closed = threading.RLock(), None, False
        self._retired, self._staging, self.prepared = [], [], False
        self._prepared_registry_revision = None
        host._device_adapter = self

    def _check(self):
        if self._closed or self._phase is not None or self.host.result is not self.result or self.result._closed:
            raise RuntimeError("Ultra device adapter is closed, busy or has a foreign native root")
        if self.allocator.native_target() != self.target:
            raise UltraTemporalPause("Ultra device adapter lost its original qualified device target")

    def activity(self):
        self._check()
        if not self.prepared: raise UltraTemporalPause("Ultra native device buffers have not been admitted/published")
        return UltraDeviceActivity(self.allocator, purpose="Ultra same-domain native activity")

    def domain_activity(self):
        self._check()
        if self._prepared_registry_revision != self.result.registry_domain.mutation_revision:
            raise UltraTemporalPause("native growth awaits explicit device placement for its newly admitted buffers")
        current = current_device_activity()
        if current is not None:
            if current.allocator is not self.allocator:
                raise UltraTemporalPause("connected device execution requires its actual per-domain allocation coordinator")
            return nullcontext(current)
        return self.activity()

    def retry_cleanup(self):
        with self._lock:
            if self._phase is not None: raise RuntimeError("cannot reenter Ultra native device cleanup")
            current = current_device_activity()
            if current is not None and current.allocator is not self.allocator:
                raise RuntimeError("native device cleanup has a foreign activity scope")
            with (nullcontext(current) if current is not None else UltraDeviceActivity(self.allocator)) as activity:
                with activity._operation("native-device-retirement"), activity._reactivate():
                    self._staging.clear()
                    while self._retired:
                        self._retired[0].release(); self._retired.pop(0)
                    self.allocator.retry_cleanup()

    def prepare(self, *, cancelled=None):
        with self._lock, self.host._lock:
            self._check()
            if self.prepared: return self
            if self.host._phase is not None: raise RuntimeError("native host is already in an exclusive operation")
            self._phase = "prepare"
            self.host._phase = "device-placement"
            lease, committed = None, False
            try:
                with self.result.registry_domain._execution_gate.exclusive("snapshot"), ExitStack() as fences:
                    for owner in sorted(self.result.owners, key=lambda item: (item.owner_id, id(item))):
                        fences.enter_context(owner._mutation("fixed-device-buffer-placement"))
                    for owner in sorted(self.result.recurrence_owners, key=lambda item: (item.owner_id, id(item))):
                        fences.enter_context(owner._operation())
                    for owner in sorted(self.result.cortical_owners, key=lambda item: (item.owner_id, id(item))):
                        fences.enter_context(owner._phase("fixed-device-buffer-placement"))
                    for module in self.result.module.modules():
                        lock = module.__dict__.get("_ultra_native_activity_lock")
                        if lock is not None:
                            fences.enter_context(lock)
                            key = "_ultra_native_neural_state_fence"
                            if key in module.__dict__: raise RuntimeError("native activity already has a checkpoint/placement fence")
                            module.__dict__[key] = self
                            fences.callback(lambda node=module, field=key: node.__dict__.pop(field, None))
                    with UltraDeviceActivity(self.allocator, purpose="Ultra fixed/activity buffer upload") as activity:
                        count = sum(len(module._buffers) for module in self.result.module.modules())
                        with activity._operation("native-device-source-admission"), activity._reactivate():
                            lease = self.host.resources.reserve_ram(262144 + count * 4096, "Ultra same-domain buffer placement metadata/read window")
                        before = _signature(self.result.module)
                        records, bases, prepared = _buffers(self.result.module), {}, []
                        for module, name, value in records:
                            if cancelled is not None and cancelled(): raise UltraTemporalPause("Ultra fixed device placement was cancelled before publication")
                            key = value.untyped_storage()._cdata
                            if key not in bases:
                                extent = value.untyped_storage().nbytes() // value.element_size()
                                source = value.detach().as_strided((extent,), (1,), 0).view(torch.uint8)
                                bases[key] = self.allocator.from_cpu(source, device=self.target, purpose="Ultra declared native fixed/activity storage")
                                self._staging.append(bases[key])
                            target = bases[key].view(value.dtype).as_strided(tuple(value.shape), tuple(value.stride()), value.storage_offset())
                            target = target.detach().requires_grad_(value.requires_grad)
                            prepared.append((module, name, target))
                        if before != _signature(self.result.module):
                            raise RuntimeError("native fixed/activity source changed before device publication")
                        if cancelled is not None and cancelled(): raise UltraTemporalPause("Ultra fixed device placement was cancelled before publication")
                        # The last callback is above. Validate once more, then
                        # publish only existing dictionary entries, no I/O or
                        # quota callback between individual assignments.
                        if before != _signature(self.result.module):
                            raise RuntimeError("native fixed/activity source changed at the publication boundary")
                        for module, name, target in prepared: module._buffers[name] = target
                        self.prepared, committed = True, True
                        self._prepared_registry_revision = self.result.registry_domain.mutation_revision
                        self.result.registry_domain.install_device_adapter(self)
                    self._staging.clear()
                return self
            except BaseException as error:
                raise UltraNativeDevicePreparationError(self, committed=committed, operation_error=error) from error
            finally:
                self._phase = None
                try:
                    if lease is not None:
                        self._retired.append(lease)
                        try: self.retry_cleanup()
                        except BaseException as error:
                            raise UltraNativeDevicePreparationError(self, committed=committed, operation_error=error) from error
                finally: self.host._phase = None

    def close(self):
        with self._lock:
            if self._closed: return
            if self._phase is not None: raise RuntimeError("cannot close Ultra device adapter during placement")
            if not self.result._closed:
                raise RuntimeError("native device buffers retire only after their exact forest closes")
            # A closed native tree is no longer executable. Drop its public
            # device-buffer references; independent outputs/autograd/views keep
            # their real storage leases and can still make close retryable.
            _clear_closed_generation_activity(self.result.module)
            _clear_closed_buffers(self.result.module, self.allocator)
            self.retry_cleanup()
            with UltraDeviceActivity(self.allocator) as activity:
                with activity._operation("native-device-final-close"), activity._reactivate():
                    self.host.resources.close()
            self._closed = True


__all__ = ["UltraNativeDeviceAdapter", "UltraNativeDevicePreparationError"]
