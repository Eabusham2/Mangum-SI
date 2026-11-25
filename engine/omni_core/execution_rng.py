"""Exact supported process RNG frontier, separate from the private sampler."""
import torch


def _optional_rng(device):
    from .accelerator_storage import optional_storage_execution, _interface, _method
    if not optional_storage_execution(str(device)): return None
    from .optional_packed_kernels import native_packed_capability
    if not any(native_packed_capability(str(device), architecture=architecture) is not None
            for architecture in ("basic3", "standard16", "ultra26")):
        raise ValueError("exact optional RNG requires its actually qualified native backend")
    module, public = _interface(torch, device.type)
    read, write = _method(module, public, "get_rng_state"), _method(module, public, "set_rng_state")
    if read is None or write is None:
        raise ValueError("the native SDK does not expose exact device RNG capture/restore")
    return read, write


def _optional_rng_state(device, access):
    value = access[0](device.index)
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != torch.uint8
            or value.ndim != 1 or not value.is_contiguous()):
        raise ValueError("native SDK RNG must expose its exact canonical CPU byte state")
    return value


def capture_execution_rng(device):
    device = torch.device(device)
    value = {"cpu": torch.get_rng_state().clone(), "device": str(device), "accelerator": None}
    if device.type == "cuda":
        value["accelerator"] = torch.cuda.get_rng_state(device).clone()
    elif device.type == "mps" and callable(getattr(torch.mps, "get_rng_state", None)):
        value["accelerator"] = torch.mps.get_rng_state().clone()
    else:
        access = _optional_rng(device)
        if access is not None: value["accelerator"] = _optional_rng_state(device, access).clone()
    return value


def restore_execution_rng(value, device):
    device = torch.device(device)
    if not isinstance(value, dict) or set(value) != {"cpu", "device", "accelerator"} or value["device"] != str(device):
        raise ValueError("execution RNG has a different supported backend")
    cpu, accelerator = value["cpu"], value["accelerator"]
    if (not isinstance(cpu, torch.Tensor) or cpu.dtype != torch.uint8 or cpu.device.type != "cpu"
            or cpu.ndim != 1 or cpu.shape != torch.get_rng_state().shape):
        raise ValueError("execution CPU RNG frontier is invalid")
    if device.type in {"cuda", "mps"}:
        if not isinstance(accelerator, torch.Tensor) or accelerator.dtype != torch.uint8 or accelerator.device.type != "cpu" or accelerator.ndim != 1:
            raise ValueError("execution accelerator RNG frontier is invalid")
        expected = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.mps.get_rng_state()
        if accelerator.shape != expected.shape:
            raise ValueError("execution accelerator RNG geometry is invalid")
    else:
        access = _optional_rng(device)
        if access is not None:
            expected = _optional_rng_state(device, access)
            if (type(accelerator) is not torch.Tensor or accelerator.device.type != "cpu"
                    or accelerator.dtype != torch.uint8 or accelerator.ndim != 1
                    or accelerator.shape != expected.shape):
                raise ValueError("execution native accelerator RNG frontier is invalid")
        elif accelerator is not None:
            raise ValueError("CPU execution contains an unrelated accelerator RNG")
    torch.set_rng_state(cpu)
    if device.type == "cuda":
        torch.cuda.set_rng_state(accelerator, device)
    elif device.type == "mps":
        torch.mps.set_rng_state(accelerator)
    elif (access := _optional_rng(device)) is not None:
        access[1](accelerator, device.index)
