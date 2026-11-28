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
