from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace

import pytest


def test_mini_preferences_do_not_change_native_primary_policy_or_grant_unsupported_devices():
    assert find_spec("omni_core.mini_projection_preferences") is not None, "Mini has no CPU-only preference boundary"
    from omni_core.device_resources import DeviceResourceManager
    from omni_core.mini_projection_preferences import (mini_cpu_policy_can_borrow_projection,
        mini_cpu_resource_settings, mini_cpu_runtime_config)

    def row(name, *, enabled=True, auto=False):
        return {"deviceId": name, "enabled": enabled, "mode": "manual", "percent": 70, "autoIncrease": auto}

    ram = row("ram:system")
    cuda = row("cuda:GPU-01234567-89ab-CDEF-0123-456789abcdef")
    raw = {"version": 1, "allocations": [ram, cuda, row("mps:0", enabled=False)],
        "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}
    original = deepcopy(raw)
    assert mini_cpu_resource_settings(raw) == {**raw, "allocations": [ram]}
    assert raw == original
    optional_only = {**raw, "allocations": [cuda], "allowStorageSpill": False}
    request = {"deviceResources": optional_only, "contextWindowTokens": 512}
    assert mini_cpu_runtime_config(request, keep_default_cpu=True) == {"contextWindowTokens": 512}
    assert mini_cpu_runtime_config({"deviceResources": raw}, keep_default_cpu=True)["deviceResources"]["allocations"] == [ram]
    for bad in ([row("cuda:0")], [row("mps:0", auto=True)], [cuda, row("mps:0")]):
        with pytest.raises(ValueError, match="transient"):
            mini_cpu_resource_settings({**raw, "allocations": [ram, *bad]})

    payer = SimpleNamespace()
    manager = object.__new__(DeviceResourceManager)
    payer.device_resources, manager.policy = manager, payer
    manager.settings = mini_cpu_resource_settings({**raw, "allowStorageSpill": False})
    assert mini_cpu_policy_can_borrow_projection(payer)
    manager.settings = mini_cpu_resource_settings(raw)
    assert not mini_cpu_policy_can_borrow_projection(payer)
    manager.settings = {**raw, "allowStorageSpill": False}
    assert not mini_cpu_policy_can_borrow_projection(payer)


def test_mini_extended_worker_preserves_the_opted_in_cpu_ram_preference():
    from omni_core.mini_native_architecture import require_mini_working_memory_selection
    from omni_core.mini_projection_preferences import mini_cpu_resource_settings

    raw = {"version": 1, "allocations": [{"deviceId": "ram:system", "enabled": True,
        "mode": "manual", "percent": 30, "autoIncrease": True}],
        "allowStorageSpill": False, "autoIncreaseStorage": False, "storageDirectories": []}
    selected = mini_cpu_resource_settings(raw)
    require_mini_working_memory_selection("extended", True, memory_offload_bytes=0,
        context_offload_bytes=0, device_resources=selected)
    assert selected["allocations"][0]["autoIncrease"] is True


def test_connected_projection_uses_only_the_load_reviewed_ram_growth_preference(tmp_path):
    from omni_core.mini_connected_load_authority import _load_resource_policy
    from omni_core.mini_projection_preferences import mini_cpu_policy_can_borrow_projection
    from omni_core.offload import ResourcePolicy

    handoff = {"hardwareTier": "micro", "storagePoolBytes": 32 * 1024 ** 2,
               "ramPreference": {"mode": "manual", "startPercent": 45, "automaticIncrease": True}}
    reviewed = _load_resource_policy(tmp_path / "reviewed", "fixture-owner", handoff)
    settings = deepcopy(reviewed.device_resources.settings)
    assert settings["allocations"][0]["autoIncrease"] is True
    unreviewed = ResourcePolicy(tmp_path / "unreviewed", execution_device="cpu", device_resource_settings=settings)
    assert not mini_cpu_policy_can_borrow_projection(unreviewed)
    assert mini_cpu_policy_can_borrow_projection(reviewed)
    reviewed.device_resources.settings["allocations"][0]["percent"] += 1
    assert not mini_cpu_policy_can_borrow_projection(reviewed)
