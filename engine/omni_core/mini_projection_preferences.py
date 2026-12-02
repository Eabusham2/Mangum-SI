"""Mini's Main-only projection preference is not native placement authority."""
from collections.abc import Mapping
import hashlib
import json
import re
from types import MappingProxyType


_PHYSICAL_CUDA = re.compile(r"cuda:GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_OPTIONAL_PROJECTION = re.compile(r"(npu|tpu|lpu|xpu):[A-Za-z0-9][A-Za-z0-9:._-]{0,220}")
_ROCM_PROJECTION = re.compile(r"cuda:(?:GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]|[a-f0-9]{16}|[a-f0-9]{32})", re.IGNORECASE)
_GRAPH_PROJECTION = re.compile(r"graphnpu:(intel|amd|qualcomm):(?:0|[1-9][0-9]*)")
_VULKAN_PROJECTION = re.compile(r"vulkan:(?!0{32}$)([a-f0-9]{32})")
_REGION = re.compile(r"mini-region-([0-7])")
_INTEL_METAL = re.compile(r"mps:mini-(?!0{16}$)[0-9a-f]{16}")
_CUDA_ORDINAL = re.compile(r"cuda:(?:0|[1-9][0-9]*)")
_COHORT_TABLE = "mini_regional_cuda_projection_cohorts"


def is_mini_projection_device_id(value):
    return type(value) is str and (value == "mps:0" or _PHYSICAL_CUDA.fullmatch(value) is not None or _ROCM_PROJECTION.fullmatch(value) is not None
        or _OPTIONAL_PROJECTION.fullmatch(value) is not None or _GRAPH_PROJECTION.fullmatch(value) is not None
        or _VULKAN_PROJECTION.fullmatch(value) is not None)


def checked_mini_regional_projection(value, region_count=8):
    if (type(value) is not dict or set(value) != {"deviceId", "regionIds"}
            or not is_mini_projection_device_id(value["deviceId"]) or type(value["regionIds"]) is not list
            or type(region_count) is not int or not 2 <= region_count <= 8 or len(value["regionIds"]) > region_count):
        raise ValueError("Connected Mini regional projection needs one stable physical accelerator and its bounded regions")
    ids = tuple(value["regionIds"])
    matches = tuple(_REGION.fullmatch(item) if type(item) is str else None for item in ids)
    if any(match is None for match in matches):
        raise ValueError("Connected Mini regional projection needs exact original regions")
    indexes = tuple(int(match[1]) for match in matches)
    if any(index >= region_count for index in indexes) or any(before >= after for before, after in zip(indexes, indexes[1:])):
        raise ValueError("Connected Mini regional projection needs distinct original regions in saved order")
    return value["deviceId"], ids


def mini_regional_projection_grant_matches(payer, db, grant):
    """Require both the original native Load scope and this exact Main grant."""
    # A missing device or scope in a multi-grant turn must never degrade to
    # the older single-device selector, even if only one live row remains.
    if (getattr(payer, "_mini_regional_cuda_projection_cohort", None) is not None
            or (db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (_COHORT_TABLE,)).fetchone()
                and db.execute(f"SELECT 1 FROM {_COHORT_TABLE} WHERE owner=? LIMIT 1", (grant["owner"],)).fetchone())):
        return False
    scope = getattr(payer, "_mini_regional_projection", None)
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='mini_regional_projection_grants'").fetchone():
        return scope is None
    rows = db.execute("SELECT scope_sha256 FROM mini_regional_projection_grants WHERE owner=? AND selection_sha256=? LIMIT 2",
                      (grant["owner"], grant["selection_sha256"])).fetchall()
    if scope is None:
        return not rows
    device, ids = scope
    if len(rows) != 1 or not ids or (grant["device_id"] != device and not (
            device == "mps:0" and grant["execution_device"] == "mps" and _INTEL_METAL.fullmatch(grant["device_id"]))):
        return False
    digest = hashlib.sha256(json.dumps({"deviceId": device, "regionIds": ids}, separators=(",", ":")).encode()).hexdigest()
    return rows[0][0] == digest


def checked_mini_regional_cuda_projection_cohort(value, region_count=8):
    """Canonical, disjoint CPU-region intent for the same backend family."""
    if type(value) is not list or not 2 <= len(value) <= 8:
        raise ValueError("Connected Mini regional CUDA needs a bounded complete projection cohort")
    choices = tuple(checked_mini_regional_projection(item, region_count) for item in value)
    seen_regions, seen_devices = set(), set()
    for device, ids in choices:
        if not _PHYSICAL_CUDA.fullmatch(device) or device.lower() in seen_devices or not ids:
            raise ValueError("Connected Mini regional CUDA needs distinct physical devices with original regions")
        if seen_regions.intersection(ids):
            raise ValueError("Connected Mini regional CUDA needs disjoint original regions")
        seen_devices.add(device.lower())
        seen_regions.update(ids)
    return tuple(sorted(choices))


def match_mini_regional_cuda_projection_cohort(payer, db):
    """Match the complete active subset of the saved cohort in one SQLite read.

    The caller remains responsible for managed Worker/RAM/artifact checks.
    This matches identity only and never allocates, submits or chooses a GPU.
    """
    from .shared_resource_ledger import SharedResourceLedger

    native = getattr(payer, "_mini_regional_cuda_projection_cohort", None)
    owner = getattr(payer, "shared_resource_owner_id", None)
    if (type(native) is not tuple or not 2 <= len(native) <= 8 or type(owner) is not str or not db.in_transaction
            or not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (_COHORT_TABLE,)).fetchone()):
        return None
    try:
        saved = [{"deviceId": device, "regionIds": list(ids)} for device, ids in native]
        if checked_mini_regional_cuda_projection_cohort(saved) != native:
            return None
    except (TypeError, ValueError):
        return None
    grants = SharedResourceLedger._device_grants(db, owner=owner)
    by_device = {scope["deviceId"]: scope for scope in saved}
    if (not 1 <= len(grants) <= len(saved)
            or any(not SharedResourceLedger._valid_device_grant(row) or row["owner"] != owner
                or row["device_id"] not in by_device or row["memory_group_id"] != row["device_id"]
                or _CUDA_ORDINAL.fullmatch(row["execution_device"]) is None or row["shared_with_ram"] != 0 or row["ceiling"] <= 0
                for row in grants)):
        return None
    ordered = tuple(sorted(grants, key=lambda row: row["device_id"]))
    ram = {(row["epoch"], row["pid"], row["session"]) for row in ordered}
    if (len(ram) != 1 or any(len({row[key] for row in ordered}) != len(ordered)
            for key in ("device_id", "execution_device", "selection_sha256"))):
        return None
    scopes = [by_device[row["device_id"]] for row in ordered]
    rows = db.execute(f"SELECT selection_sha256,cohort_sha256,scope_sha256 FROM {_COHORT_TABLE} WHERE owner=? LIMIT 9", (owner,)).fetchall()
    matched = {signature: (cohort, scope) for signature, cohort, scope in rows}
    digest = lambda value: hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()
    # A surviving row from a formerly larger cohort cannot authorize a
    # smaller set: every row must seal this exact ordered active subset.
    whole = digest(scopes)
    if (len(rows) != len(ordered) or len(matched) != len(ordered)
            or any(matched.get(row["selection_sha256"]) != (whole, digest(scope))
                for row, scope in zip(ordered, scopes, strict=True))):
        return None
    return tuple(MappingProxyType(dict(row)) for row in ordered)


def mini_cpu_resource_settings(value):
    """Validate the original choice and return only its native CPU settings."""
    if value is None:
        return None
    from .device_resources import validate_device_resource_settings

    settings = validate_device_resource_settings(value)
    selected = [row for row in settings["allocations"] if row["enabled"] and row["deviceId"] != "ram:system"
                and not row["deviceId"].startswith("storage:")]
    if (len(selected) > 1 or any(row["autoIncrease"] or not is_mini_projection_device_id(row["deviceId"]) for row in selected)
            or (settings.get("regionalExecution") or {}).get("enabled")):
        raise ValueError("Mini uses CPU placement and can select one compatible transient accelerator preference without auto-increase")
    settings["allocations"] = [row for row in settings["allocations"] if not is_mini_projection_device_id(row["deviceId"])]
    return settings


def selected_mini_storage_policy_sha256(settings):
    """Match the Main-issued selected-drive policy, not a path's authority."""
    if settings is None or not settings["storageDirectories"]:
        return None
    from .drive_pool import selection_signature

    data = {"allocations": [{"signature": selection_signature(row), "autoIncrease": row["autoIncrease"]}
                            for row in settings["allocations"] if row["deviceId"].startswith("storage:")],
        "allowStorageSpill": settings["allowStorageSpill"], "autoIncreaseStorage": settings["autoIncreaseStorage"],
        "storageDirectories": settings["storageDirectories"]}
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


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
    reviewed_ram = getattr(payer, "_mini_projection_reviewed_ram", None)
    reviewed_drives = getattr(payer, "_mini_projection_reviewed_kv_drives", None)
    selected_drives = (getattr(payer, "_retained_kv_drive_placement", False) is True and reviewed_drives is not None
        and settings["allowStorageSpill"] and reviewed_drives == selected_mini_storage_policy_sha256(settings))
    return ((selected_drives or not settings["allowStorageSpill"] and not settings["autoIncreaseStorage"]
                                 and not settings["storageDirectories"])
        and not regional.get("enabled") and not regional.get("routes")
        and all(row["enabled"] and (not row["autoIncrease"] or reviewed_ram == (row["mode"], row["percent"]))
                if row["deviceId"] == "ram:system" else not row["enabled"] or selected_drives and row["deviceId"].startswith("storage:")
                for row in settings["allocations"]))
