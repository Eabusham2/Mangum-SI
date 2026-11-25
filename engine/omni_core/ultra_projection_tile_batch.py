"""Bounded shared admission for an Ultra B1 Metal result and its geometry."""
from functools import lru_cache
import gc
import platform
import sys
import threading

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from . import jsonl_span_runtime as _observer, ultra_device_activity as _activity
from .device_resources import DeviceResourceManager
from .offload import NeuralStateResourcePause, ResourcePolicy
from .trusted_backend_extensions import ordinary_native_observers_qualified
from .ultra_device_resources import UltraDeviceCustodyError, UltraDeviceResources, _RefusedDeviceOutputs


_METHODS = ((UltraDeviceResources, ("_allocate_outputs", "_reserve", "_reserve_once", "_begin", "in_owned_factory", "empty", "from_cpu")),
    (ResourcePolicy, ("status", "reserve_ram", "_project_device_ram_demand")),
    (_activity.UltraDeviceActivity, ("__torch_dispatch__",)), (_activity._Factories, ("__torch_function__",)))
_WITNESSES = tuple((cls, name, fn, code, id(code)) for cls, names in _METHODS for name in names
    for fn in (getattr(cls, name),) for code in (fn.__code__,))
_TORCH = (torch.Tensor, torch.empty, torch.tensor, torch.Tensor.to)
_DUMP = getattr(torch._C, "_dispatch_dump_table", None)
_KEYS = ("CPU:", "MPS:", "BackendSelect:", "ADInplaceOrView:", "AutogradCPU:", "AutogradMPS:")
_ROWS = (
    ("aten::empty.memory_format", "RegisterCPU_1.cpp:2515 [kernel]", "RegisterMPS_0.cpp:7544 [kernel]",
        "RegisterBackendSelect.cpp:792 [kernel]", "VariableFallbackKernel.cpp:103 [backend fallback]", "VariableType_2.cpp:20339 [autograd kernel]"),
    ("aten::_to_copy", "RegisterCompositeExplicitAutograd_0.cpp:14346 [default backend kernel]",
        "RegisterCompositeExplicitAutograd_0.cpp:14346 [default backend kernel]", "RegisterBackendSelect.cpp:792 [kernel]",
        "VariableFallbackKernel.cpp:103 [backend fallback]", "VariableType_0.cpp:18396 [autograd kernel]"),
    ("aten::copy_", "RegisterCompositeExplicitAutograd_0.cpp:3332 [default backend kernel]",
        "RegisterCompositeExplicitAutograd_0.cpp:3332 [default backend kernel]", "BackendSelectFallbackKernel.cpp:3 [backend fallback]",
        "VariableTypeManual.cpp:535 [kernel]", "VariableTypeManual.cpp:350 [autograd kernel]"),
    ("aten::lift_fresh", "RegisterCompositeExplicitAutograd_0.cpp:14773 [default backend kernel]",
        "RegisterCompositeExplicitAutograd_0.cpp:14773 [default backend kernel]", "BackendSelectFallbackKernel.cpp:3 [backend fallback]",
        "VariableFallbackKernel.cpp:103 [backend fallback]", "VariableType_0.cpp:18396 [autograd kernel]"),
)


@lru_cache(maxsize=1)
def _runtime():
    if (sys.platform != "darwin" or sys.implementation.name != "cpython" or platform.machine() != "arm64"
            or sys.version_info[:3] != (3, 11, 9) or platform.mac_ver()[0] != "26.3" or torch.__version__ != "2.10.0"
            or torch.version.git_version != "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"):
        return False
    from .execution_compatibility import _darwin_hardware_value
    return _darwin_hardware_value("machdep.cpu.brand_string") == "Apple M1"


def _quiet(allocator, *, inside):
    if (not _observer.configured() or sys.getprofile is not _observer.PROFILE or sys.gettrace is not _observer.TRACE
            or _observer.profile() is not None or _observer.trace() is not None or gc.callbacks
            or not ordinary_native_observers_qualified() or not _runtime() or torch.autograd._profiler_enabled()
            or gc.isenabled() and gc.get_count()[0] + 96 >= gc.get_threshold()[0]
            or torch._C._are_functorch_transforms_active() or torch.is_grad_enabled()
            or torch.jit.is_tracing() or torch.jit.is_scripting() or torch.compiler.is_compiling()
            or type(allocator) is not UltraDeviceResources or allocator._busy is not inside or allocator._closed
            or (inside and not allocator.in_owned_factory())
            or (torch.Tensor, torch.empty, torch.tensor, torch.Tensor.to) != _TORCH
            or _DUMP is None or torch._C._dispatch_dump_table is not _DUMP):
        return False
    active = _activity.current_device_activity()
    modes, factories = _get_current_dispatch_mode_stack(), torch.overrides._get_current_function_mode_stack()
    if active is None:
        if modes or factories:
            return False
    elif (type(active) is not _activity.UltraDeviceActivity or active.allocator is not allocator
            or active.thread != threading.get_ident() or active._phase is not None or modes != [active]
            or type(active._factories) is not _activity._Factories or factories != [active._factories]
            or active._factories.activity is not active):
        return False
    policy = allocator.policy
    if type(policy) is not ResourcePolicy or policy.reading_provider is not None:
        return False
    manager = policy.device_resources
    if (type(manager) is not DeviceResourceManager or manager.topology_provider is not None
            or any(entry.get("autoIncrease") and entry.get("deviceId") in {"ram:system", "mps:0"}
                for entry in manager.settings["allocations"])):
        return False  # No allocation growth request merely for batching.
    instances = {UltraDeviceResources: allocator, ResourcePolicy: policy,
        _activity.UltraDeviceActivity: active, _activity._Factories: None if active is None else active._factories}
    if not all((instances[cls] is None or name not in vars(instances[cls]))
            and getattr(cls, name) is fn and _observer.matches(fn, address)
            for cls, name, fn, _code, address in _WITNESSES):
        return False
    for operator, cpu, mps, backend, view, grad in _ROWS:
        rows = tuple(line.rsplit("/", 1)[-1] for line in _DUMP(operator).splitlines() if line.startswith(_KEYS))
        if rows != (cpu, mps, backend, view, grad, grad):
            return False
    return _observer.profile() is None and _observer.trace() is None and not gc.callbacks


class _PrefactoryRefusal(Exception):
    pass


def maybe_tile_outputs(allocator, count, width, geometry, device, *, cpu_geometry, original):
    """Pay once, while allocating the same result before the same shape upload."""
    if (type(count) is not int or count != 1 or type(width) is not int or not 1 <= width <= 256
            or type(geometry) is not tuple or len(geometry) not in (3, 6)
            or any(type(value) is not int or not 0 <= value <= 0xffffffff for value in geometry)
            or device.type != "mps" or cpu_geometry is not original[0] or not _quiet(allocator, inside=False)
            or not _observer.matches(cpu_geometry, id(original[1]))):
        return None
    failure = None
    started = False

    def produce(target):
        nonlocal started, failure
        if not _quiet(allocator, inside=True) or not _observer.matches(cpu_geometry, id(original[1])):
            raise _PrefactoryRefusal()
        started = True
        result = None
        try:
            result = torch.empty((count, width), dtype=torch.float32, device=target)
            shape = cpu_geometry(geometry).to(device=target, copy=True)
            return (result, shape)
        except BaseException as error:
            failure = error
            return _RefusedDeviceOutputs(() if result is None else (result,), error)

    try:
        return allocator._allocate_outputs((count * width * 4, len(geometry) * 4), device,
            "Ultra B1 packed projection result and geometry", produce)
    except _PrefactoryRefusal:
        return None
    except UltraDeviceCustodyError as cleanup:
        from .working_attention_paging import WorkingAttentionCancelled
        if isinstance(failure, (InterruptedError, KeyboardInterrupt, WorkingAttentionCancelled)):
            if getattr(failure, "device_reservation_retirement_owner", None) is None:
                failure.device_reservation_retirement_owner = allocator
            if getattr(failure, "cleanup_error", None) is None:
                failure.cleanup_error = cleanup
            raise failure from None
        raise
    except (NeuralStateResourcePause, MemoryError) as error:
        if not started and getattr(error, "device_reservation_retirement_owner", None) is None:
            from .measured_cooperative_search import candidate_capacity_denied
            if candidate_capacity_denied(error):
                return None
        raise


from .exact_prefix_reuse import register_native_pure_helpers as _register_helpers
_register_helpers(globals())
