"""Consumer joins for genuinely qualified optional packed execution.

Discovery reads sealed kernel receipts only. Qualification belongs to an
explicit constructor or reviewed quiescent operation under the actual Main
grant, never to a backend name, model pack or CPU fallback.
"""
from __future__ import annotations

from .accelerator_storage import optional_storage_execution


IMPLEMENTED_NATIVE_CONSUMERS = frozenset({"basic3", "standard16", "ultra26"})


def ultra_native_target(policy, device, *, qualify=False, cancelled=None):
    """Exact existing MPS target or a sealed, actually probed Ultra26 SDK.

    This does not qualify a backend by its name, nor grant new memory. The
    constructor may request qualification under its existing Main byte grant;
    subsequent activity only checks the resulting process-local receipt.
    """
    import torch
    target = torch.device(device)
    if target.type == "mps" and target.index in (None, 0):
        return torch.device("mps")
    name = str(target)
    if not optional_storage_execution(name):
        raise ValueError("Ultra native placement requires MPS or an exact qualified registered accelerator")
    from .optional_packed_kernels import qualify_native_packed_backend, native_packed_capability
    if qualify:
        qualify_native_packed_backend(policy, name, cancelled=cancelled, architecture="ultra26")
    if native_packed_capability(name, architecture="ultra26") is None:
        raise NotImplementedError("The selected device has no qualified Ultra packed forward/input-gradient contract; CPU substitution is not permitted")
    return target


def require_ultra_native_target(policy, device, *, cancelled=None):
    target = ultra_native_target(policy, device, qualify=True, cancelled=cancelled)
    if target.type == "mps":
        return target
    from .optional_packed_kernels import native_packed_capability
    row = next((item for item in policy.device_resources.topology(fresh=True)["devices"]
        if item.get("executionDevice") == str(target)), None)
    if row is None or native_packed_capability(str(target), architecture="ultra26", device_snapshot=row) is None:
        raise RuntimeError("Ultra native device identity changed after kernel qualification")
    return target


def native_compute_architectures(device, *, device_snapshot=None, torch_module=None):
    if not optional_storage_execution(str(device)):
        return ()
    try:
        from .optional_packed_kernels import native_packed_capability
    except ImportError:
        return ()
    if torch_module is None:
        import torch as torch_module
    from .training_randomness import standard_rng_protocol_available
    return tuple(architecture for architecture in ("basic3", "standard16", "ultra26") if architecture in IMPLEMENTED_NATIVE_CONSUMERS
        and (architecture != "standard16" or standard_rng_protocol_available(torch_module, device))
        if native_packed_capability(str(device), architecture=architecture, device_snapshot=device_snapshot) is not None)


def attach_native_compute_capability(snapshot, *, torch_module=None):
    result = dict(snapshot)
    architectures = native_compute_architectures(result.get("executionDevice"), device_snapshot=result, torch_module=torch_module)
    result["nativeComputeArchitectures"] = list(architectures)
    result["nativeComputeSupported"] = bool(architectures)
    if architectures:
        result.pop("unavailableReason", None)
    return result


def require_standard_native_target(policy, device, *, cancelled=None):
    name = str(device).lower()
    if not optional_storage_execution(name):
        raise ValueError("Standard optional native placement needs its exact registered device")
    from .optional_packed_kernels import qualify_native_packed_backend, native_packed_capability
    qualify_native_packed_backend(policy, name, cancelled=cancelled, architecture="standard16")
    capability = native_packed_capability(name, architecture="standard16")
    if capability is None:
        raise NotImplementedError("The selected device has no qualified Standard packed forward/input-gradient contract; CPU substitution is not permitted")
    manager = policy.device_resources
    from .training_randomness import standard_rng_protocol_available
    if not standard_rng_protocol_available(manager.torch, name):
        raise NotImplementedError("The selected Standard native backend has no qualified learner RNG state protocol; CPU substitution is not permitted")
    observed = manager.topology(fresh=True)
    row = next((item for item in observed["devices"] if item.get("executionDevice") == name), None)
    if row is None or native_packed_capability(name, architecture="standard16", device_snapshot=row) is None:
        raise RuntimeError("Standard native device identity changed after kernel qualification")
    return capability


def is_discrete_optional_device(policy, device):
    """Stable physical-pool fact; never count an unknown interface as VRAM."""
    if not optional_storage_execution(str(device)):
        return False
    manager = getattr(policy, "device_resources", None)
    if manager is None:
        return False
    row = next((item for item in manager.topology()["devices"] if item.get("executionDevice") == str(device)), None)
    return bool(row and row.get("unifiedMemory") is False and row.get("memoryGroupId") != "ram:system")

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

