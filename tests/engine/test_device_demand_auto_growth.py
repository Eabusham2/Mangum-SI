"""Extracted allocation/status DATA checks; no Torch import or neural owner."""
import ast
import copy
from collections import deque
from dataclasses import dataclass
import importlib.util
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "engine" / "omni_core"
spec = importlib.util.spec_from_file_location("omni_demand_growth_data", SOURCE / "demand_allocation.py")
DATA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DATA)


def extracted_manager():
    tree = ast.parse((SOURCE / "device_resources.py").read_text())
    names = {"validate_device_resource_settings", "device_resource_budgets", "DeviceResourceManager", "DeviceResourceAdmissionError"}
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    module = ModuleType("omni_demand_manager_fixture")
    module.__dict__.update(copy=copy, math=math, threading=threading, time=time,
        DEVICE_ID=re.compile(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,255}\Z"),
        MAX_SAFE=DATA.MAX_SAFE, demand_allocation_increase=DATA.demand_allocation_increase,
        canonical_device=lambda value: str(value))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE / "device_resources.py"), "exec"), module.__dict__)
    return module.DeviceResourceManager, module.DeviceResourceAdmissionError


def extracted_policy():
    tree = ast.parse((SOURCE / "offload.py").read_text())
    reading = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ResourceReading")
    policy = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ResourcePolicy")
    methods = {"_adaptive_ram_reserve", "_adaptive_disk_reserve", "_adaptive_system_ram_share",
        "_system_ram_envelope", "_admission_resident_memory", "_global_admission_resident_memory", "status",
        "_project_device_ram_demand", "require_device"}
    policy.body = [node for node in policy.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    module = ModuleType("omni_demand_policy_fixture")
    sys.modules[module.__name__] = module
    module.__path__ = []
    module.__dict__.update(dataclass=dataclass, math=math, os=os, sys=sys, GIB=1024**3, MIB=1024**2,
        __package__=module.__name__)
    pause = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NeuralStateResourcePause")
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), pause, reading, policy]
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(SOURCE / "offload.py"), "exec"), module.__dict__)
    device_module = ModuleType(module.__name__ + ".device_resources")
    device_module.DeviceResourceAdmissionError = DeviceError
    sys.modules[device_module.__name__] = device_module
    return module.ResourcePolicy, module.ResourceReading, module.NeuralStateResourcePause


Manager, DeviceError = extracted_manager()
Policy, Reading, ResourcePause = extracted_policy()


def settings(*choices, spill=True, storage_auto=False):
    return {"version": 1, "allocations": list(choices), "allowStorageSpill": spill,
        "autoIncreaseStorage": storage_auto, "storageDirectories": []}


def choice(identifier, *, enabled=True, auto=True, percent=50):
    return {"deviceId": identifier, "enabled": enabled, "mode": "manual", "percent": percent, "autoIncrease": auto}


def topology():
    common = {"totalBytes": 1000, "availableBytes": 900, "nativeComputeSupported": True,
        "allocatedBytes": 0, "reservedBytes": 0, "unifiedMemory": False}
    return {"measuredAt": "fixture", "devices": [
        {**common, "id": "ram:system", "kind": "ram", "backend": "cpu", "memoryGroupId": "ram:system", "executionDevice": "cpu"},
        {**common, "id": "cuda:fixture", "kind": "gpu", "backend": "cuda", "memoryGroupId": "vram:fixture", "executionDevice": "cuda:0"},
        {**common, "id": "storage:fixture", "kind": "storage", "backend": "filesystem", "memoryGroupId": "drive:fixture", "readOnly": False},
        {**common, "id": "mps:0", "kind": "gpu", "backend": "mps", "memoryGroupId": "ram:system", "executionDevice": "mps",
            "unifiedMemory": True, "recommendedLimitBytes": 900},
    ]}


def manager(selected):
    fake = SimpleNamespace(
        mps=SimpleNamespace(recommended_max_memory=lambda: 900, driver_allocated_memory=lambda: 100,
            current_allocated_memory=lambda: 100, set_per_process_memory_fraction=lambda *_: None),
        cuda=SimpleNamespace(mem_get_info=lambda *_: (900, 1000), memory_allocated=lambda *_: 100,
            memory_reserved=lambda *_: 100, set_per_process_memory_fraction=lambda *_: None))
    return Manager(selected, policy=None, torch_module=fake, topology_provider=topology)


def host(**changes):
    return {"systemRamBudgetBytes": 450, "safeRamPoolBytes": 900, "diskReserveBytes": 0,
        "ramAdmissionVerified": True, **changes}


class DeviceDemandGrowthTests(unittest.TestCase):
    def test_device_growth_consumes_real_maximum_and_does_not_change_saved_preferences(self):
        selected = settings(choice("cuda:fixture"))
        current = manager(selected)
        before = copy.deepcopy(current.settings)
        self.assertTrue(current.record_demand("cuda:fixture", 405, authorized_maximum_bytes=900))
        budget = current.budgets(host())[1]
        self.assertEqual(budget["baselineCeilingBytes"], 450)
        self.assertEqual(budget["ceilingBytes"], 459)
        self.assertEqual(budget["effectivePercent"], 51)
        self.assertTrue(budget["demandAutoIncrease"]["fitsSelectedMargin"])
        self.assertEqual(current.settings, before)
        self.assertEqual(selected, before)

    def test_missing_opt_in_disabled_or_unselected_device_never_grows(self):
        for allocation in (choice("cuda:fixture", auto=False), choice("cuda:fixture", enabled=False)):
            with self.subTest(allocation=allocation):
                current = manager(settings(allocation))
                self.assertFalse(current.record_demand("cuda:fixture", 800, authorized_maximum_bytes=900))
                self.assertNotIn("demandAutoIncrease", current.budgets(host())[1])
        self.assertFalse(manager(settings()).record_demand("cuda:fixture", 800, authorized_maximum_bytes=900))

    def test_actual_grant_shortfall_is_not_hidden_or_retained_as_a_larger_cap(self):
        current = manager(settings(choice("cuda:fixture")))
        current.budgets(host())
        current.record_demand("cuda:fixture", 405, authorized_maximum_bytes=450)
        blocked = current.budgets(host())[1]
        self.assertEqual(blocked["ceilingBytes"], 450)
        self.assertTrue(blocked["demandAutoIncrease"]["requiresReviewedGrant"])
        current.record_demand("cuda:fixture", 405, authorized_maximum_bytes=400)
        lowered = current.budgets(host())[1]
        self.assertEqual(lowered["ceilingBytes"], 400)
        self.assertTrue(lowered["demandAutoIncrease"]["grantBelowRememberedSelection"])

    def test_storage_growth_needs_both_storage_switches_and_device_opt_in(self):
        for spill, global_auto, enabled, automatic in ((False, True, True, True), (True, False, True, True),
                (True, True, False, True), (True, True, True, False), (True, True, True, True)):
            with self.subTest(switches=(spill, global_auto, enabled, automatic)):
                current = manager(settings(choice("storage:fixture", enabled=enabled, auto=automatic),
                    spill=spill, storage_auto=global_auto))
                allowed = spill and global_auto and enabled and automatic
                self.assertEqual(current.record_demand("storage:fixture", 405, authorized_maximum_bytes=900), allowed)
                result = current.budgets(host())[2]
                self.assertEqual(result.get("effectivePercent"), 51 if allowed else None)

    def test_ram_demand_is_verified_and_bounded_by_the_actual_owner_grant(self):
        current = manager(settings(choice("ram:system")))
        observed = host(projectedProcessMemoryBytes=405)
        result = current.host_ram_demand(observed, authorized_maximum_bytes=800)
        self.assertEqual(result["ceilingBytes"], 459)
        self.assertTrue(result["fitsSelectedMargin"])
        self.assertEqual(current.settings["allocations"][0]["percent"], 50)
        self.assertIsNone(current.host_ram_demand({**observed, "ramAdmissionVerified": False}, authorized_maximum_bytes=800))
        self.assertIsNone(current.host_ram_demand({**observed, "projectedProcessMemoryBytes": None}, authorized_maximum_bytes=800))
        self.assertEqual(current.host_ram_demand(observed, authorized_maximum_bytes=400)["ceilingBytes"], 400)

    def test_demand_api_rejects_unsafe_bytes_and_imprecise_shapes(self):
        current = manager(settings(choice("cuda:fixture")))
        for invalid in (True, -1, 1.5, DATA.MAX_SAFE + 1):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                current.record_demand("cuda:fixture", invalid, authorized_maximum_bytes=900)
        with self.assertRaises(ValueError):
            current.budgets(host(), demand_by_device={"cuda:fixture": {"requiredBytes": 1}})


class PolicyDemandJoinTests(unittest.TestCase):
    def policy(self, *, automatic=True, grant=900, global_grant=900, verified=True, escrow=0):
        reading = Reading(total_memory_bytes=1000, available_memory_bytes=900, process_memory_bytes=400,
            disk_total_bytes=100000, disk_free_bytes=90000, managed_process_memory_bytes=400,
            managed_worker_rss_bytes=400, managed_memory_verified=True,
            managed_memory_scope="managed-brain-worker-process-family", managed_memory_root_pid=11,
            managed_memory_sample_started_ns=1, global_managed_memory_sample_started_ns=1,
            global_managed_process_memory_bytes=400, global_managed_memory_verified=verified)
        ledger = SimpleNamespace(status=lambda **kwargs: {"ownerRamCeilingBytes": grant, "ownerRamEscrowBytes": escrow,
            "globalRamCeilingBytes": global_grant, "ramEscrowBytes": escrow})
        current = Policy.__new__(Policy)
        current.readings = lambda **kwargs: reading
        current.configured_ram_reserve = 100
        current.configured_disk_reserve = 0
        current.configured_system_ram_share_percent = 50
        current.storage_bytes_per_second = 0
        current.hardware_tier = "personal"
        current.reading_provider = lambda: reading
        current._shared_ledger_instance = ledger
        current.shared_ledger = ledger
        current.shared_resource_owner_id = "data-fixture"
        current.device_resources = manager(settings(choice("ram:system", auto=automatic)))
        return current

    def test_status_actually_raises_effective_ram_budget_for_next_workload(self):
        current = self.policy()
        result = current.status(estimated_ram_bytes=100)
        self.assertEqual(result["projectedProcessMemoryBytes"], 500)
        self.assertEqual(result["systemRamBudgetBytes"], 558)
        self.assertEqual(result["systemRamSharePercent"], 62)
        self.assertTrue(result["ramDemandAutoIncrease"]["fitsSelectedMargin"])
        self.assertFalse(result["memoryPressure"])
        self.assertEqual(current.configured_system_ram_share_percent, 50)

    def test_status_does_not_invent_missing_or_insufficient_grants_or_opt_in(self):
        for changes in ({"automatic": False}, {"grant": 450}, {"grant": None}, {"verified": False}):
            with self.subTest(changes=changes):
                current = self.policy(**changes)
                result = current.status(estimated_ram_bytes=100)
                self.assertLessEqual(result["systemRamBudgetBytes"], 450)
                self.assertTrue(result["memoryPressure"])
        blocked = self.policy(global_grant=450).status(estimated_ram_bytes=100)
        self.assertTrue(blocked["memoryPressure"])
        self.assertGreater(blocked["projectedGlobalMemoryBytes"], blocked["globalRamCeilingBytes"])


class UnifiedNextAllocationTests(unittest.TestCase):
    policy = PolicyDemandJoinTests.policy

    def test_standard_projects_next_shared_gpu_allocation_then_uses_unprojected_headroom(self):
        current = self.policy(escrow=20)
        selected = current.device_resources
        selected.settings["allocations"].append(choice("mps:0"))
        observed = []
        original = selected.require_device
        def require(device, size, operation, host_status):
            observed.append(host_status)
            return original(device, size, operation, host_status)
        selected.require_device = require
        result = current.require_device("mps", 100, "shared next bytes")
        self.assertGreater(result["remainingBytes"], 100)
        self.assertEqual(observed[0]["systemRamBudgetBytes"], 585)
        self.assertEqual(observed[0]["estimatedRamBytes"], 0)
        self.assertEqual(observed[0]["projectedProcessMemoryBytes"], 420)
        self.assertEqual(observed[0]["ownerRamHeadroomBytes"], 165)

    def test_dedicated_gpu_is_not_counted_as_next_ram_demand(self):
        current = self.policy()
        current.device_resources.settings["allocations"].append(choice("cuda:fixture"))
        observed = []
        original = current.status
        def status(**options):
            observed.append(options)
            return original(**options)
        current.status = status
        current.require_device("cuda:0", 100, "dedicated next bytes")
        self.assertFalse(any(options.get("estimated_ram_bytes") for options in observed))
        self.assertEqual(current.status()["systemRamBudgetBytes"], 450)

    def test_locked_ram_selection_stays_locked_for_shared_gpu(self):
        current = self.policy(automatic=False)
        current.device_resources.settings["allocations"].append(choice("mps:0"))
        with self.assertRaises(ResourcePause):
            current.require_device("mps", 100, "locked shared bytes")
        self.assertEqual(current.status()["systemRamBudgetBytes"], 450)


def extracted_ultra_reserve():
    tree = ast.parse((SOURCE / "ultra_device_resources.py").read_text())
    controller = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "UltraDeviceResources")
    controller.body = [node for node in controller.body if isinstance(node, ast.FunctionDef)
        and node.name in {"_reserve", "_observation", "_apply_limit"}]
    module = ModuleType("omni_demand_ultra_reserve_fixture")
    module.__dict__.update(_MAX=DATA.MAX_SAFE, _RUNTIME_LOCK=threading.RLock(), _RUNTIME_CUSTODY={},
        __package__="omni_demand_policy_fixture", DeviceResourceAdmissionError=DeviceError,
        NeuralStateResourcePause=ResourcePause, SharedQuotaPause=type("DataQuotaPause", (RuntimeError,), {}),
        UltraDeviceCustodyError=RuntimeError,
        _DeviceLease=lambda *values: SimpleNamespace(values=values),
        _DeviceBatchLease=lambda *values: SimpleNamespace(values=values))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[controller], type_ignores=[])),
        str(SOURCE / "ultra_device_resources.py"), "exec"), module.__dict__)
    return module.UltraDeviceResources


UltraReserve = extracted_ultra_reserve()


class UltraUnifiedNextAllocationTests(unittest.TestCase):
    policy = PolicyDemandJoinTests.policy

    def reserve(self, device):
        current = self.policy(escrow=20)
        identifier = "mps:0" if device == "mps" else "cuda:fixture"
        current.device_resources.settings["allocations"].append(choice(identifier))
        shared = device == "mps"
        grant = {"ceiling": 900, "shared_with_ram": shared}
        ledger = current.shared_ledger
        ledger.path, ledger.pid, ledger.session = "/data-only/no-ledger-opened", 1, "data-only"
        ledger.device_grant = lambda *_: grant
        controller = UltraReserve.__new__(UltraReserve)
        controller.policy, controller.manager = current, current.device_resources
        controller._cache_ram, controller._known_grants, controller._host_status = [], {}, {}
        controller._observations, controller._leases, controller._queue = {}, {}, deque()
        controller._reap = lambda *_: None
        controller._refresh_cache = lambda *_: None
        trace = {"ram": [], "guardHosts": [], "native": [], "fractions": []}
        current.reserve_ram = lambda count, _purpose: (trace["ram"].append(count) or SimpleNamespace(release=lambda: None))
        current.device_resources.torch.mps.set_per_process_memory_fraction = trace["fractions"].append
        current.device_resources.torch.cuda.set_per_process_memory_fraction = lambda fraction, _device: trace["fractions"].append(fraction)
        def native(_owner, actual_device, size, *, observe, apply_limit, maximum_growth_bytes):
            trace["native"].append((actual_device, size, maximum_growth_bytes))
            observe(grant)
            apply_limit(grant, grant["ceiling"])
            return SimpleNamespace(token="data-only-lease")
        ledger.reserve_device_allocation = native
        guard = ModuleType("omni_demand_policy_fixture.developmental_growth_allocation")
        def require(_policy, observation, _size, _purpose, host_status, **_options):
            trace["guardHosts"].append(host_status)
            return observation
        guard.require_developmental_device_allocation = require
        sys.modules[guard.__name__] = guard
        controller._reserve(100, device, "control-flow DATA fixture")
        return current, controller, trace

    def test_ultra_projects_unified_next_bytes_before_guard_and_atomic_callbacks(self):
        current, controller, trace = self.reserve("mps")
        host_status = trace["guardHosts"][0]
        self.assertEqual(host_status["systemRamBudgetBytes"], 585)
        self.assertEqual(host_status["estimatedRamBytes"], 0)
        self.assertEqual(host_status["projectedProcessMemoryBytes"], 420)
        self.assertEqual(trace["ram"], [165])
        self.assertEqual(trace["native"], [("mps", 100, 165)])
        self.assertEqual(len(trace["fractions"]), 1)
        self.assertIs(controller._host_status["mps"], host_status)
        self.assertEqual(current.configured_system_ram_share_percent, 50)

    def test_ultra_dedicated_device_skips_the_ram_projection_and_escrow(self):
        _current, _controller, trace = self.reserve("cuda:0")
        # Existing escrow is enough to trigger a small baseline increase by
        # itself; the dedicated request must not cause an additional increase.
        host_status = trace["guardHosts"][0]
        self.assertEqual(host_status["systemRamBudgetBytes"], 468)
        self.assertEqual(host_status["projectedProcessMemoryBytes"], 420)
        self.assertEqual(host_status["estimatedRamBytes"], 0)
        self.assertEqual(trace["ram"], [])
        self.assertEqual(len(trace["fractions"]), 1)


if __name__ == "__main__":
    unittest.main()
