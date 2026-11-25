"""Real SQLite/CPU StorageImpl lifetime through a numeric SDK fixture.

The optional device is deliberately simulated; every actual tensor is tiny
CPU DATA. No accelerator, neural module, brain, SDK or model is constructed.
"""
import gc
import importlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import torch as CPU


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "optional_storage_ownership_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
D = importlib.import_module(PACKAGE + ".ultra_device_resources")
O = importlib.import_module(PACKAGE + ".offload")
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")
M = importlib.import_module(PACKAGE + ".device_resources")
A = importlib.import_module(PACKAGE + ".accelerator_storage")
N = importlib.import_module(PACKAGE + ".native_auto_placement")
T = importlib.import_module(PACKAGE + ".device_topology")
P = importlib.import_module(PACKAGE + ".working_attention_paging")
R = importlib.import_module("worker_device_reporting")


class Device:
    def __init__(self, value):
        value = str(value)
        name, _, index = value.partition(":")
        self.type, self.index = name, int(index) if index else None
    def __str__(self):
        return self.type if self.index is None else "%s:%d" % (self.type, self.index)
    def __eq__(self, other): return str(self) == str(other)


class ByteTensor:
    tracker = None
    def __init__(self, value, device="cpu"):
        self.value, self.device = value, Device(device)
        self.requires_grad, self.dtype = False, value.dtype
        self.shape = tuple(value.shape)
    def is_contiguous(self): return self.value.is_contiguous()
    def detach(self): return self
    def contiguous(self): return self
    def numel(self): return self.value.numel()
    def element_size(self): return self.value.element_size()
    def untyped_storage(self): return self.value.untyped_storage()
    def to(self, *, device, copy=False):
        result = ByteTensor(self.value.clone() if copy else self.value, str(device))
        if result.device.type != "cpu":
            self.tracker.append((result.untyped_storage()._weak_ref(), result.untyped_storage().nbytes()))
        return result


class OptionalOwnershipCases(unittest.TestCase):
    def fixture(self, backend, tier="personal"):
        temporary = tempfile.TemporaryDirectory(prefix="omni-optional-owned-")
        root, tracked = Path(temporary.name), []
        ByteTensor.tracker = tracked
        def allocated(_index=0):
            for weak, _size in tuple(tracked):
                if CPU.UntypedStorage._expired(weak):
                    CPU.UntypedStorage._free_weak_ref(weak)
                    tracked.remove((weak, _size))
            return sum(size for _weak, size in tracked)
        sdk = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
            get_device_properties=lambda _index: types.SimpleNamespace(uuid="owned-physical", is_integrated=False),
            mem_get_info=lambda _index: (16384 - allocated(), 16384),
            memory_allocated=allocated, memory_reserved=allocated, synchronize=lambda _index: None)
        fake = types.SimpleNamespace(device=Device, Tensor=ByteTensor, UntypedStorage=CPU.UntypedStorage,
            OutOfMemoryError=CPU.OutOfMemoryError,
            **{backend: sdk}, **{name: getattr(CPU, name) for name in
                ("float16", "bfloat16", "float32", "float64", "int8", "uint8", "int32", "int64", "bool")})
        observed = A.optional_device_snapshot(fake, backend + ":0")
        settings = {"version": 1, "allocations": [{"deviceId": observed["id"], "enabled": True,
            "mode": "manual", "percent": 100, "autoIncrease": False}], "allowStorageSpill": False,
            "autoIncreaseStorage": False, "storageDirectories": []}
        ledger = L.SharedResourceLedger(root / "quota.sqlite3")
        policy = O.ResourcePolicy(root, hardware_tier=tier, shared_ledger=ledger,
            shared_resource_owner_id="optional-owner", device_resource_settings=settings)
        host = {"systemRamBudgetBytes": 1024 * 1024, "safeRamPoolBytes": 1024 * 1024,
            "diskReserveBytes": 0, "ramAdmissionVerified": True, "memoryPressure": False,
            "memoryAccountingVerified": True, "managedMemoryScope": "managed-brain-worker-process-family",
            "managedMemoryRootPid": os.getpid(), "managedMemoryProcessCount": 2,
            "managedMemoryProcessPids": [os.getpid(), os.getpid() + 10000], "managedOwnerInventorySequence": 1}
        policy.status = lambda **_options: dict(host)
        policy._trusted_memory_actor = "optional-owner"
        policy._developmental_allocation_enabled = True
        manager = M.DeviceResourceManager(settings, policy=policy, torch_module=fake,
            topology_provider=lambda: {"devices": [A.optional_device_snapshot(fake, backend + ":0")], "links": []})
        policy.device_resources = manager
        policy.shared_ledger.register_owner("optional-owner", 0, 1024 * 1024)
        with ledger._transaction() as db:
            db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
            db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", ("optional-owner", 1048576, 1048576, 0, 1, "manual", 1, os.getpid(), "main-fixture"))
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", ("optional-owner", observed["id"],
                observed["executionDevice"], observed["memoryGroupId"], 1024, 0, 1, os.getpid(), "main-fixture", "a" * 64))
        return temporary, manager, policy, ledger, fake, observed, allocated

    def test_actual_typed_byte_owner_preserves_storage_views_through_policy_retirement_and_90_percent_admission(self):
        for backend, tier in (("npu", "personal"), ("tpu", "ultra-workstation"), ("lpu", "ultra-workstation"), ("xpu", "personal")):
            with self.subTest(backend=backend):
                temporary, manager, policy, ledger, fake, observed, allocated = self.fixture(backend, tier)
                with patch.object(D, "torch", fake), patch.object(P, "torch", fake):
                    owner = manager.optional_storage_owner()
                    self.assertIs(manager._optional_storage_owner, owner)
                    source = ByteTensor(CPU.tensor([4, 9, 16, 25], dtype=CPU.uint8))
                    pager = P.WorkingAttentionPager(Path(temporary.name) / "activity", resident_budget_bytes=0,
                        scratch_budget_bytes=0, device_tile_budget_bytes=4096, resource_policy=policy)
                    target = pager._copy(source, Device(backend + ":0"), copy=True)
                    self.assertTrue(CPU.equal(target.value, source.value))
                    self.assertTrue(owner.owns_storage(target))
                    self.assertFalse(observed["nativeComputeSupported"])
                    self.assertFalse(manager.device_budget(backend + ":0", policy.status(), fresh=True)["allocatorLimitSupported"])
                    view = ByteTensor(target.value.view(2, 2), backend + ":0")
                    del target
                    gc.collect()
                    pager.close()
                    self.assertIsNone(manager._optional_storage_owner)
                    self.assertFalse(owner._closed)
                    self.assertEqual(ledger.device_status("optional-owner", observed["memoryGroupId"])["ownerDeviceBytes"], 4)
                    self.assertTrue(CPU.equal(view.value.reshape(-1), source.value))
                    del view, source
                    gc.collect()
                    idle_ledger = types.SimpleNamespace(process_device_grants=lambda _owner: [])
                    idle = R.WorkerDeviceReporter("optional-owner", ledger_provider=lambda: idle_ledger,
                        torch_module=fake, sample_provider=lambda *_args, **_kwargs: self.fail("idle cleanup must not create a device probe"))
                    with patch.dict(sys.modules, {"omni_core.ultra_device_resources": D}):
                        self.assertEqual(idle.sample_once(), 0)
                    self.assertTrue(owner._closed)
                    self.assertEqual(allocated(), 0)
                    self.assertEqual(ledger.device_status("optional-owner", observed["memoryGroupId"])["groupDeviceBytes"], 0)
                temporary.cleanup()

    def test_restricted_owner_cannot_enable_native_math_or_allocate_without_main_grant(self):
        temporary, manager, _policy, ledger, fake, _observed, _allocated = self.fixture("npu")
        with patch.object(D, "torch", fake):
            owner = manager.optional_storage_owner()
            source = ByteTensor(CPU.tensor([1, 2], dtype=CPU.uint8))
            with self.assertRaisesRegex(ValueError, "native neural allocations"):
                owner.from_cpu(source, device="npu:0", purpose="must not enable neural route")
            with ledger._transaction() as db: db.execute("DELETE FROM active_runtime_devices")
            with self.assertRaises(O.NeuralStateResourcePause):
                owner.from_cpu_storage(source, device="npu:0", purpose="missing real grant")
            self.assertEqual(owner.status()["retainedStorageLifetimes"], 0)
            manager.retire_optional_storage()
            self.assertTrue(owner._closed)
        temporary.cleanup()

    def test_optional_calibration_cap_uses_real_main_envelope_not_larger_saved_percentage(self):
        temporary, manager, policy, ledger, fake, _observed, _allocated = self.fixture("npu")
        fake.npu.mem_get_info = lambda _index: (1024 * 1024, 1024 * 1024)
        fake.npu.set_per_process_memory_fraction = Mock()
        with ledger._transaction() as db:
            db.execute("UPDATE active_runtime_devices SET ceiling=?", (256 * 1024,))
        topology = manager.topology(fresh=True)
        # Only the existing measurement body is inert: real grant, envelope,
        # cap calculation and lease cleanup run; no device tensor is created.
        with patch.object(T, "_measure") as measure:
            N._probe(policy, topology, ["npu:0"], policy.status(), fake, lambda: False)
        measure.assert_called_once()
        self.assertEqual(fake.npu.set_per_process_memory_fraction.call_args_list[0].args, (.25, 0))
        self.assertEqual(ledger.device_status("optional-owner", topology["devices"][0]["memoryGroupId"])["groupPendingDeviceBytes"], 0)
        temporary.cleanup()


if __name__ == "__main__": unittest.main()
