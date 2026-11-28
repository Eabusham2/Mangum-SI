"""Mini's Main-only projection preference is not native placement authority."""
from collections.abc import Mapping
import re


_PHYSICAL_CUDA = re.compile(r"cuda:GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_OPTIONAL_PROJECTION = re.compile(r"(npu|tpu|lpu|xpu):[A-Za-z0-9][A-Za-z0-9:._-]{0,220}")
_ROCM_PROJECTION = re.compile(r"cuda:(?:GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]|[a-f0-9]{16}|[a-f0-9]{32})", re.IGNORECASE)
_GRAPH_PROJECTION = re.compile(r"graphnpu:(intel|amd|qualcomm):(?:0|[1-9][0-9]*)")
_VULKAN_PROJECTION = re.compile(r"vulkan:(?!0{32}$)([a-f0-9]{32})")


def is_mini_projection_device_id(value):
    return type(value) is str and (value == "mps:0" or _PHYSICAL_CUDA.fullmatch(value) is not None or _ROCM_PROJECTION.fullmatch(value) is not None
        or _OPTIONAL_PROJECTION.fullmatch(value) is not None or _GRAPH_PROJECTION.fullmatch(value) is not None
        or _VULKAN_PROJECTION.fullmatch(value) is not None)


def mini_cpu_resource_settings(value):
    """Validate the original choice and return only its native CPU settings."""
    if value is None:
        return None
    from .device_resources import validate_device_resource_settings

    settings = validate_device_resource_settings(value)
    selected = [row for row in settings["allocations"] if row["enabled"] and row["deviceId"] != "ram:system"]
    if (len(selected) > 1 or any(row["autoIncrease"] or not is_mini_projection_device_id(row["deviceId"]) for row in selected)
            or (settings.get("regionalExecution") or {}).get("enabled")):
        raise ValueError("Mini uses CPU placement and can select one compatible transient accelerator preference without auto-increase")
    settings["allocations"] = [row for row in settings["allocations"] if not is_mini_projection_device_id(row["deviceId"])]
    return settings


def mini_cpu_runtime_config(raw, *, keep_default_cpu=False):
    if not isinstance(raw, Mapping) or "deviceResources" not in raw or raw["deviceResources"] is None:
        return raw
    original = raw["deviceResources"]
    cpu = mini_cpu_resource_settings(original)
    if (keep_default_cpu and cpu != original and not cpu["allocations"] and not cpu["storageDirectories"]
            and not cpu["allowStorageSpill"] and not cpu["autoIncreaseStorage"] and "regionalExecution" not in cpu):
        # A preference-only edit must not invent a native settings object
        # on a warm owner that has always used its existing default CPU plan.
        return {key: value for key, value in raw.items() if key != "deviceResources"}
    return {**raw, "deviceResources": cpu}


def mini_cpu_policy_can_borrow_projection(payer):
    """Not a grant: a CPU-only manager may still meter the original RAM payer."""
    from .device_resources import DeviceResourceManager

    manager = payer.device_resources
    if manager is None:
        return True
    if type(manager) is not DeviceResourceManager or manager.policy is not payer:
        return False
    settings = manager.settings
    regional = settings.get("regionalExecution") or {}
    return (not settings["allowStorageSpill"] and not settings["autoIncreaseStorage"] and not settings["storageDirectories"]
        and not regional.get("enabled") and not regional.get("routes")
        and all(row["enabled"] and not row["autoIncrease"] if row["deviceId"] == "ram:system" else not row["enabled"]
                for row in settings["allocations"]))
