"""Optional, already-registered Torch byte-storage interfaces.

No SDK imports, compiler downloads, model conversion or kernel substitution.
Registration belongs to the selected worker runtime: PrivateUse1 backends
cannot safely be auto-imported together. A storage interface is never a claim
that Omni's packed learned arithmetic is implemented on that accelerator.
"""
from __future__ import annotations

import hashlib
import math
import re
import sys


OPTIONAL_STORAGE_BACKENDS = frozenset({"xpu", "npu", "tpu", "lpu"})
_EXECUTION = re.compile(r"(xpu|npu|tpu|lpu):([0-9]+)\Z")
_MAX = (1 << 53) - 1


def optional_storage_execution(value):
    return isinstance(value, str) and _EXECUTION.fullmatch(value) is not None


def _call(function, *arguments):
    if not callable(function):
        return None
    try:
        return function(*arguments)
    except (AttributeError, RuntimeError, ValueError, TypeError, OSError, ImportError, NotImplementedError):
        return None


def _count(value):
    if isinstance(value, bool):
        return None
    try:
        result = int(value)
        return result if result == value and 0 <= result <= _MAX else None
    except (TypeError, ValueError, OverflowError):
        return None


def _public_accelerator(torch_module, backend):
    accelerator = getattr(torch_module, "accelerator", None)
    current = _call(getattr(accelerator, "current_accelerator", None))
    return accelerator if getattr(current, "type", None) == backend else None


def _interface(torch_module, backend):
    # getattr never imports an optional SDK or claims that an
    # unrelated current accelerator can provide this backend's measurements.
    module = getattr(torch_module, backend, None)
    public = _public_accelerator(torch_module, backend)
    available = _call(getattr(module, "is_available", None))
    if available is None and public is not None:
        available = _call(getattr(public, "is_available", None))
    return (module, public) if available is True else (None, None)


def _method(module, public, *names):
    for source in (module, public):
        for name in names:
            function = getattr(source, name, None)
            if callable(function):
                return function
    return None


def _properties(module, index):
    return _call(getattr(module, "get_device_properties", None), index)


def _identity(backend, index, properties):
    for field in ("uuid", "pci_bus_id", "serial_number"):
        value = getattr(properties, field, None)
        if value is None or not str(value):
            continue
        value = str(value)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,220}", value):
            value = hashlib.sha256(value.encode()).hexdigest()
        identifier = backend + ":" + value
        return identifier, identifier
    # An ordinal/assigned TPU is not proof of a second physical HBM pool.
    # Conservative grouping prevents per-process views multiplying capacity.
    return "%s:current-%d" % (backend, index), backend + ":physical-unverified"


def optional_device_snapshot(torch_module, execution_device):
    match = _EXECUTION.fullmatch(str(execution_device))
    if match is None:
        raise ValueError("optional tensor storage needs its exact registered device")
    backend, index = match[1], int(match[2])
    module, public = _interface(torch_module, backend)
    if module is None and public is None:
        raise RuntimeError("the selected optional Torch accelerator is not registered/available")
    # TPU's public indexed APIs refer to the one assigned device. Never
    # enumerate global chip count as independent local process allocations.
    if backend in {"tpu", "lpu"} and public is not None:
        current = _count(_call(getattr(public, "current_device_index", None)))
        if current is None or current != index:
            raise RuntimeError("the optional accelerator is not assigned to this process")
    parsed = _call(getattr(torch_module, "device", None), execution_device)
    tensor_device = getattr(parsed, "type", None) == backend
    info = _call(_method(module, public, "mem_get_info", "get_memory_info"), index)
    free = total = None
    if isinstance(info, (tuple, list)) and len(info) == 2:
        free, total = _count(info[0]), _count(info[1])
    allocated = _count(_call(_method(module, public, "memory_allocated"), index))
    reserved = _count(_call(_method(module, public, "memory_reserved"), index))
    properties = _properties(module, index)
    identifier, group = _identity(backend, index, properties)
    unified = next((getattr(properties, field) for field in ("unified_memory", "is_integrated")
                    if type(getattr(properties, field, None)) is bool), None)
    module_name = getattr(module, "__name__", "")
    known_hbm = (backend == "npu" and (module_name.startswith("torch_npu.") or "torch_npu" in sys.modules)
                 or backend == "tpu" and (module_name.startswith("torch_tpu.") or "torch_tpu" in sys.modules))
    if unified is None and known_hbm:
        # Registered Ascend Torch NPU and Google Torch TPU expose device HBM,
        # unlike graph-only client NPU runtimes which do not qualify here.
        unified = False
    if unified is True:
        group = "ram:system"
    synchronize = _method(module, public, "synchronize")
    counters = (free, total, allocated, reserved)
    ready = tensor_device and all(value is not None for value in counters) and total > 0 and free <= total and callable(synchronize)
    reason = ("registered byte storage does not report whether memory is physically shared" if ready and unified is None else
              None if ready else "registered Torch byte storage awaits verified capacity, allocator counters and synchronization")
    label = _call(getattr(module, "get_device_name", None), index)
    label = str(label or getattr(properties, "name", None) or "Torch %s (assigned device %d)" % (backend.upper(), index))
    return {"id": identifier, "label": label, "kind": "gpu" if backend == "xpu" else backend,
        "backend": backend, "executionDevice": execution_device, "memoryGroupId": group,
        "totalBytes": total, "availableBytes": free, "allocatedBytes": allocated, "reservedBytes": reserved,
        "unifiedMemory": unified, "nativeComputeSupported": False,
        "unavailableReason": ("native-packed-compute-kernel-unavailable" if ready else
            "native-packed-backend-and-memory-capacity-unverified"),
        "tensorStorageSupported": bool(ready),
        "allocatorLimitSupported": callable(getattr(module, "set_per_process_memory_fraction", None)),
        **({"storageUnavailableReason": reason} if reason is not None else {})}


def registered_accelerator_devices(torch_module, *, cancelled=lambda: False):
    result = []
    for backend in sorted(OPTIONAL_STORAGE_BACKENDS):
        module, public = _interface(torch_module, backend)
        if module is None and public is None:
            continue
        if backend in {"tpu", "lpu"} and public is not None:
            current = _count(_call(getattr(public, "current_device_index", None)))
            indices = [] if current is None else [current]
        else:
            count = _count(_call(getattr(module, "device_count", None)))
            indices = range(count or 0)
        for index in indices:
            if cancelled():
                raise InterruptedError("optional device enumeration cancelled")
            try:
                result.append(optional_device_snapshot(torch_module, "%s:%d" % (backend, index)))
            except (RuntimeError, ValueError, TypeError, OSError):
                # An installed graph/compiler package is not an enumerable
                # Torch byte allocator. Do not invent a usable device for it.
                continue
    return result


def synchronize_optional_device(torch_module, execution_device):
    match = _EXECUTION.fullmatch(str(execution_device))
    if match is None:
        raise ValueError("optional synchronization needs its exact device")
    module, public = _interface(torch_module, match[1])
    function = _method(module, public, "synchronize")
    if function is None:
        raise RuntimeError("optional tensor storage synchronization is unavailable")
    function(int(match[2]))


def optional_allocator_limit(torch_module, execution_device, fraction):
    match = _EXECUTION.fullmatch(str(execution_device))
    if match is None or not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("invalid optional allocator limit")
    module, _public = _interface(torch_module, match[1])
    setter = getattr(module, "set_per_process_memory_fraction", None)
    if not callable(setter):
        return False  # Cooperative measured admission remains in force.
    setter(fraction, int(match[2]))
    return True

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

