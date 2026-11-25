"""Pure family measurement/real admission-body DATA checks; no GPU or brain."""
import copy
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
PACKAGE = "omni_device_family_data_checks"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "engine" / "omni_core")]
sys.modules[PACKAGE] = package


def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + "." + name, ROOT / "engine" / "omni_core" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


FAMILY = load("device_family_accounting")
ADMISSION = load("developmental_growth_allocation")


class DataAdmissionPause(RuntimeError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


errors = types.ModuleType(PACKAGE + ".device_resources")
errors.DeviceResourceAdmissionError = DataAdmissionPause
sys.modules[errors.__name__] = errors


class DeviceFamilyAccountingTests(unittest.TestCase):
    def data(self):
        current, other = os.getpid(), os.getpid() + 10000
        frame = {"mainSession": "39c089e7-265c-4d5c-a7dd-05585e8ef764", "mainPid": 42, "actor": "actor",
            "inventorySequence": 8, "inventorySha256": "1" * 64,
            "members": [{"pid": current, "birthToken": "darwin:100:0"}, {"pid": other, "birthToken": "darwin:200:0"}]}
        frame["membershipSha256"] = FAMILY.membership_sha256(frame["members"])
        grant = {"owner": "actor", "pid": 42, "session": frame["mainSession"], "epoch": 3,
            "selection_sha256": "2" * 64, "device_id": "gpu0", "execution_device": "cuda:0",
            "memory_group_id": "gpu0-vram", "shared_with_ram": 0, "ceiling": 1000}
        now = 1_000_000_000_000
        reports = [{"mainSession": frame["mainSession"], "actor": "actor", "pid": row["pid"], "birthToken": row["birthToken"],
            "deviceId": "gpu0", "executionDevice": "cuda:0", "memoryGroupId": "gpu0-vram", "allocatedBytes": amount,
            "observedNs": now - 100_000_000, "inventorySequence": 8, "inventorySha256": frame["inventorySha256"],
            "membershipSha256": frame["membershipSha256"], "grantEpoch": 3, "selectionSha256": "2" * 64,
            "sourceKind": "process-driver"} for row, amount in zip(frame["members"], (100, 200))]
        return frame, grant, reports, now

    def measure(self, data, **options):
        frame, grant, reports, now = data
        return FAMILY.measure_family_device_usage(frame, grant, reports, (), owner="actor",
            expected_inventory_sequence=frame["inventorySequence"], now_ns=now, **options)

    def require(self, receipt, data, **options):
        frame, grant, _reports, now = data
        return FAMILY.require_family_device_usage(receipt, grant, owner="actor",
            expected_inventory_sequence=frame["inventorySequence"],
            expected_owned_pids=options.pop("pids", [row["pid"] for row in frame["members"]]), now_ns=now, **options)

    def test_complete_live_family_sums_actual_driver_reports_and_binds_each_process(self):
        data = self.data()
        receipt = self.measure(data)
        self.assertEqual(self.require(receipt, data), 300)
        self.assertEqual(receipt.process_allocations, ((os.getpid(), 100), (os.getpid() + 10000, 200)))
        self.assertEqual(receipt.source_kind, "process-driver")

    def optional_data(self, backend):
        frame, grant, reports, now = self.data()
        grant.update(device_id=backend + ":fixture", execution_device=backend + ":0", memory_group_id=backend + ":physical")
        for report in reports:
            report.update(deviceId=grant["device_id"], executionDevice=grant["execution_device"],
                memoryGroupId=grant["memory_group_id"], sourceKind="process-allocator")
        return frame, grant, reports, now

    def test_optional_complete_family_receipts_keep_allocator_scope_and_all_processes(self):
        for backend in ("npu", "tpu", "lpu", "xpu"):
            data = self.optional_data(backend)
            receipt = self.measure(data)
            self.assertEqual(self.require(receipt, data), 300)
            self.assertEqual(receipt.source_kind, "process-allocator")
            self.assertEqual(FAMILY.family_usage_with_current_process(receipt,
                current_pid=os.getpid(), current_allocated_bytes=250), 450)
            data[2][0]["sourceKind"] = "process-driver"
            with self.assertRaises(FAMILY.DeviceFamilyAccountingError): self.measure(data)
            data[2].pop()
            with self.assertRaises(FAMILY.DeviceFamilyAccountingError): self.measure(data)

    def test_fresh_current_process_does_not_drop_sibling_usage(self):
        receipt = self.measure(self.data())
        self.assertEqual(FAMILY.family_usage_with_current_process(receipt, current_pid=os.getpid(), current_allocated_bytes=250), 450)
        self.assertEqual(FAMILY.family_usage_with_current_process(receipt, current_pid=os.getpid(), current_allocated_bytes=10), 300)

    def test_missing_process_is_unknown_not_zero_and_explicit_driver_zero_is_valid(self):
        data = self.data()
        data[2].pop()
        with self.assertRaisesRegex(FAMILY.DeviceFamilyAccountingError, "every live owned"):
            self.measure(data)
        data = self.data()
        for report in data[2]: report["allocatedBytes"] = 0
        self.assertEqual(self.measure(data).allocated_bytes, 0)

    def test_duplicate_foreign_and_reused_process_reports_are_rejected(self):
        for mutation in ("duplicate", "foreign", "reused"):
            data = self.data()
            if mutation == "duplicate": data[2].append(copy.deepcopy(data[2][0]))
            elif mutation == "foreign": data[2][0]["pid"] += 7
            else: data[2][0]["birthToken"] = "darwin:999:0"
            with self.subTest(mutation=mutation), self.assertRaises(FAMILY.DeviceFamilyAccountingError):
                self.measure(data)

    def test_stale_future_wrong_grant_device_and_partial_allocator_samples_are_rejected(self):
        changes = ({"observedNs": 1_000_000_000_000 - 1_000_000_001}, {"observedNs": 1_000_000_000_001},
            {"grantEpoch": 4}, {"selectionSha256": "3" * 64}, {"memoryGroupId": "foreign-vram"},
            {"sourceKind": "pytorch-current-process-allocator"})
        for change in changes:
            data = self.data()
            data[2][0].update(change)
            with self.subTest(change=change), self.assertRaises(FAMILY.DeviceFamilyAccountingError):
                self.measure(data)

    def test_old_report_publication_is_accepted_only_with_same_membership_and_current_grant(self):
        data = self.data()
        data[0].update(inventorySequence=9, inventorySha256="9" * 64)
        self.assertEqual(self.measure(data).inventory_sequence, 9)
        data[0]["members"][1]["birthToken"] = "darwin:201:0"
        data[0]["membershipSha256"] = FAMILY.membership_sha256(data[0]["members"])
        with self.assertRaises(FAMILY.DeviceFamilyAccountingError):
            self.measure(data)

    def test_host_frame_and_owned_process_set_must_match_exactly(self):
        data = self.data()
        receipt = self.measure(data)
        with self.assertRaisesRegex(FAMILY.DeviceFamilyAccountingError, "helper is missing"):
            self.require(receipt, data, pids=[os.getpid()])
        data[0]["inventorySequence"] += 1
        with self.assertRaises(FAMILY.DeviceFamilyAccountingError): self.require(receipt, data)
        with self.assertRaises(FAMILY.DeviceFamilyAccountingError):
            FAMILY.measure_family_device_usage(*data[:3], (), owner="actor", expected_inventory_sequence=8, now_ns=data[3])

    def test_no_cpu_exclusions_raw_verified_flags_or_inexact_bytes(self):
        data = self.data()
        with self.assertRaisesRegex(FAMILY.DeviceFamilyAccountingError, "exclusions"):
            FAMILY.measure_family_device_usage(*data[:3], [{"pid": os.getpid() + 10000, "cpuOnly": True}],
                owner="actor", expected_inventory_sequence=8, now_ns=data[3])
        with self.assertRaisesRegex(FAMILY.DeviceFamilyAccountingError, "caller-authored"):
            self.require({"verified": True, "allocated_bytes": 0}, self.data())
        for invalid in (True, -1, 1.5, 1 << 53):
            data = self.data()
            data[2][0]["allocatedBytes"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(FAMILY.DeviceFamilyAccountingError): self.measure(data)

    def admission_data(self, data):
        frame, grant, reports, now = data
        class Ledger:
            def now_ns(self): return now
            def device_grant(self, *_): return dict(grant)
            def device_family_usage(inner, owner, device, **options):
                self.assertEqual(options["expected_grant"], grant)
                self.assertEqual(tuple(options["expected_owned_pids"]), tuple(row["pid"] for row in frame["members"]))
                return FAMILY.measure_family_device_usage(frame, grant, reports, (), owner=owner,
                    expected_inventory_sequence=options["expected_inventory_sequence"], now_ns=now)
        manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": grant["device_id"], "enabled": True, "autoIncrease": False}]})
        policy = types.SimpleNamespace(_trusted_memory_actor="actor", shared_resource_owner_id="actor",
            shared_ledger=Ledger(), device_resources=manager, _developmental_allocation_enabled=True)
        observation = {"deviceId": grant["device_id"], "executionDevice": grant["execution_device"], "memoryGroupId": grant["memory_group_id"], "sharedWithRam": False,
            "backend": grant["execution_device"].split(":")[0], "enabled": True, "nativeComputeSupported": True, "capacityMeasured": True,
            "allocatorMeasurementVerified": True, "allocatorSampleAgeSeconds": 0., "allocatorAllocatedBytes": 250, "ceilingBytes": 1000}
        host = {"managedMemoryScope": "managed-brain-worker-process-family", "memoryAccountingVerified": True,
            "ramAdmissionVerified": True, "managedMemoryRootPid": os.getpid(), "managedMemoryProcessCount": 2,
            "managedMemoryProcessPids": tuple(row["pid"] for row in frame["members"]), "managedOwnerInventorySequence": 8}
        return policy, observation, host

    def test_actual_standard_admission_consumes_complete_family_receipt_normally_enabled(self):
        data = self.data()
        policy, observation, host = self.admission_data(data)
        _observation, reading = ADMISSION._developmental_device_reading(policy, observation, 100, host)
        self.assertEqual(reading["ownerAllocatedBytes"], 450)
        self.assertEqual(reading["projectedUsageBytes"], 550)
        self.assertEqual(reading["usageBasis"], "main-owned-process-family-driver-reports")
        self.assertIs(ADMISSION.require_developmental_device_allocation(policy, observation, 100, "native allocation", host), observation)

    def test_sibling_usage_crossing_ninety_pauses_but_missing_report_is_measurement_pause(self):
        data = self.data()
        data[2][0]["allocatedBytes"], data[2][1]["allocatedBytes"] = 600, 100
        policy, observation, host = self.admission_data(data)
        observation["allocatorAllocatedBytes"] = 800
        with self.assertRaises(DataAdmissionPause) as stopped:
            ADMISSION.require_developmental_device_allocation(policy, observation, 25, "native allocation", host)
        self.assertTrue(stopped.exception.status["rccAllocationLocked"])
        self.assertEqual(stopped.exception.status["deviceAllocationReadings"][0]["projectedUsageBytes"], 925)
        data[2].pop()
        with self.assertRaises(DataAdmissionPause) as missing:
            ADMISSION.require_developmental_device_allocation(policy, observation, 25, "native allocation", host)
        self.assertTrue(missing.exception.status["deviceOwnershipMeasurementRequired"])
        self.assertFalse(missing.exception.status["ownerUsageVerified"])

    def test_optional_allocator_families_use_the_existing_ninety_percent_admission(self):
        for backend in ("npu", "tpu", "lpu", "xpu"):
            data = self.optional_data(backend)
            policy, observation, host = self.admission_data(data)
            observation["nativeComputeSupported"] = False
            unchanged, reading = ADMISSION._developmental_device_reading(policy, observation, 100, host)
            self.assertIs(unchanged, observation)
            self.assertEqual(reading["usageBasis"], "main-owned-process-family-allocator-reports")
            self.assertEqual(reading["projectedUsageBytes"], 550)
            self.assertIs(ADMISSION.require_developmental_device_allocation(policy, observation, 100, "byte copy", host), observation)
            with self.assertRaises(DataAdmissionPause) as stopped:
                ADMISSION.require_developmental_device_allocation(policy, observation, 450, "byte copy", host)
            self.assertTrue(stopped.exception.status["rccAllocationLocked"])
            self.assertFalse(observation["nativeComputeSupported"])


if __name__ == "__main__":
    unittest.main()
