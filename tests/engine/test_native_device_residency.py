"""Real SQLite/Main-custody logic with inert vendor readings; no GPU/brain.

PID/birth inventory rows and driver byte readings are explicit synthetic DATA.
This proves ownership/control/lifetime handling, not actual vendor telemetry
or CUDA/HIP module compilation/residency on this Mac.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

import test_process_device_sample_ledger as Base


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
PACKAGE = "_native_module_process_custody"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
sys.modules[PACKAGE + ".shared_resource_ledger"] = Base.L
R = importlib.import_module(PACKAGE + ".native_device_residency")
C = importlib.import_module(PACKAGE + ".cooperative_projection")
D = importlib.import_module(PACKAGE + ".process_device_usage")
H = importlib.import_module(PACKAGE + ".hip_process_usage")
K = importlib.import_module(PACKAGE + ".cuda_packed_integer")
M = importlib.import_module(PACKAGE + ".mini_cuda_packed_runtime")
MB = 1024 * 1024
GPU = "cuda:GPU-12345678-1234-1234-1234-123456789abc"


class NativeModuleCustodyCases(unittest.TestCase):
    setUpBase = Base.ProcessDeviceLedgerDataTests.setUp

    def setUp(self):
        self.setUpBase()
        self.ledger.register_owner(self.actor, 1024 * MB, 1024 * MB)
        with self.ledger._transaction() as db:
            db.execute("UPDATE active_runtime_devices SET device_id=?,execution_device='cuda:0',memory_group_id=?,ceiling=?,shared_with_ram=0",
                (GPU, GPU, 256 * MB))
        self.amounts = {"active": MB, "allocator": 2 * MB, "driver": 3 * MB, "counter": 100 * MB}
        self.row = {"id": GPU, "executionDevice": "cuda:0", "memoryGroupId": GPU,
            "unifiedMemory": False, "totalBytes": 1024 * MB, "backend": "cuda", "kind": "gpu"}
        def entry(*_args, **_options):
            return ({**self.row, "allocatedBytes": self.amounts["active"], "reservedBytes": self.amounts["allocator"],
                "availableBytes": 512 * MB}, self.budget())
        runtime = types.SimpleNamespace(version=types.SimpleNamespace(cuda="fixture", hip=None), cuda=types.SimpleNamespace(
            is_initialized=lambda: True, memory=types.SimpleNamespace(get_allocator_backend=lambda: "native"),
            memory_stats=lambda _device: {"reserved_bytes.all.allocated": self.amounts["counter"]}))
        manager = types.SimpleNamespace(torch=runtime,
            _entry=entry, device_budget=lambda *_args, **_options: self.budget(), apply_allocator_limit=Mock())
        self.host_status = {"ramAdmissionVerified": True, "ownerRamHeadroomBytes": 512 * MB,
            "availableSafeRamBytes": 512 * MB}
        def ram(amount, _purpose):
            return self.ledger.reserve(self.actor, "ram", amount, observed_ram_bytes=0,
                ram_budget_bytes=1024 * MB, verified=True)
        self.policy = types.SimpleNamespace(shared_ledger=self.ledger, shared_resource_owner_id=self.actor,
            device_resources=manager, status=lambda **_: self.host_status, require_device=lambda *_: self.budget(), reserve_ram=ram)
        self.runner = C._GpuRunner(self.policy, self.row)
        R._MODULES.clear()
        self.addCleanup(R._MODULES.clear)
        def empty_cache():
            self.amounts.update(allocator=self.amounts["active"], driver=4 * MB)
            self.now += 1; self.publish()
        for target, name, replacement in ((R.time, "time_ns", lambda: self.now),
                (D, "sample_current_process_device", Mock(side_effect=AssertionError("projection caller must not query a vendor driver"))),
                (C, "_sync", lambda _: None),
                (C.torch.cuda, "set_per_process_memory_fraction", Mock()),
                (C.torch.cuda, "empty_cache", empty_cache)):
            current = patch.object(target, name, replacement)
            current.start(); self.addCleanup(current.stop)
        self.publish()

    def budget(self):
        return {"deviceId": GPU, "executionDevice": "cuda:0", "memoryGroupId": GPU, "backend": "cuda",
            "enabled": True, "sharedWithRam": False, "capacityMeasured": True, "tensorStorageSupported": True,
            "retainedStorageSupported": True, "nativeComputeSupported": False,
            "ceilingBytes": 256 * MB, "liveCeilingBytes": 256 * MB,
            "remainingBytes": 256 * MB - self.amounts["allocator"], "allocatedBytes": self.amounts["allocator"]}

    def vendor_reading(self, grant, **_options):
        return {"deviceId": grant["device_id"], "executionDevice": grant["execution_device"],
            "memoryGroupId": grant["memory_group_id"], "allocatedBytes": self.amounts["driver"],
            "measuredAtNs": self.now, "usageScope": "process-driver", "verified": True}

    def publish(self):
        grant = self.ledger.process_device_grants(self.actor)[0]
        self.ledger.record_process_device_sample(self.actor, {"deviceId": GPU, "executionDevice": "cuda:0",
            "memoryGroupId": GPU, "allocatedBytes": self.amounts["driver"], "observedNs": self.now,
            "usageScope": "process-driver", "measurementVerified": True}, expected_grant=grant,
            native_reservation_counter=self.amounts["counter"])

    def observer(self):
        self.runner.native_module_observer = R.NativeModuleResidency(self.runner)
        return self.runner.native_module_observer

    def test_mini_cuda_qualification_checks_the_real_pending_device_row_and_its_charged_bytes(self):
        observer = self.observer()
        amount = 3 * MB
        window = self.runner._window(amount)
        window.touched = self.runner.touched = True
        scope = observer.scope(window)
        try:
            with self.assertRaisesRegex(R.NativeModuleResidencyUnavailable, "measured qualification"):
                M._require_current_window(scope, amount)
            self.runner._native_qualifying = True
            self.assertEqual(M._require_current_window(scope, amount), "cuda:0")
            with self.assertRaisesRegex(R.NativeModuleResidencyUnavailable, "not covered"):
                M._require_current_window(scope, amount + 1)
            # A Python scope may still exist after the original pending row
            # has transitioned; it cannot launch another Mini qualification.
            with self.ledger._transaction() as db:
                db.execute("UPDATE ultra_device_leases SET state='bound' WHERE token=?", (scope.lease.token,))
            with self.assertRaisesRegex(R.NativeModuleResidencyUnavailable, "not covered"):
                M._require_current_window(scope, amount)
            with self.ledger._transaction() as db:
                db.execute("UPDATE ultra_device_leases SET state='pending' WHERE token=?", (scope.lease.token,))
        finally:
            self.runner._retire()
        with self.assertRaises(R.NativeModuleResidencyUnavailable):
            M._require_current_window(scope, amount)

    def test_mini_cuda_qualification_runs_and_retires_one_real_ledger_window(self):
        from _native_module_process_custody.acceleration import acceleration_scope
        from _native_module_process_custody.mini_littlebit import MiniLayout, MiniPath, pack_payload

        layout = MiniLayout(3, 7, (1,))
        path = MiniPath((1.,) * 3, (1.,) * 7, (1.,), (1,) * 3, (1,) * 7)
        source = M.PackedMiniProjection(layout, pack_payload(layout, (path,)))
        x = C.torch.ones((2, 7), dtype=C.torch.float64)
        calls = []

        def opaque_device_math(_source, _activity, *, module_owner, cancelled):
            # The real SQLite grant, admission, flags and teardown are under
            # test. No fabricated CUDA result or driver timing is asserted.
            request = M.mini_cuda_allocation(source, 2)
            self.assertIs(module_owner, R.require_native_module_scope(module_owner))
            self.assertEqual(M._require_current_window(module_owner, request.device_window_bytes), "cuda:0")
            self.assertIsNotNone(module_owner.window.module_ram)
            self.assertTrue(module_owner.window.native_module_initialization)
            self.assertEqual(self.runner._execution_mode, "torch")
            calls.append(module_owner)
            return "opaque-device-fixture"

        with patch.object(M, "mini_cuda_artifact_present", return_value=True, create=True), \
                patch.object(M, "_cuda_backend_available", return_value=True, create=True), \
                patch.object(M, "qualify_mini_cuda_window", side_effect=opaque_device_math):
            with acceleration_scope(False):
                self.assertIsNone(M.qualify_mini_cuda_projection(self.runner, source, x))
            with acceleration_scope(True):
                self.assertEqual(M.qualify_mini_cuda_projection(self.runner, source, x), "opaque-device-fixture")
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].window.closed)
        self.assertTrue(calls[0].lease.released)
        self.assertFalse(self.runner.pending)
        self.assertFalse(self.runner._native_qualifying)
        self.assertFalse(self.runner._native_module_initialization)
        self.assertFalse(self.runner._native_kernel_qualified)

    def test_mini_cuda_missing_artifact_does_not_borrow_the_standard_candidate(self):
        from _native_module_process_custody.acceleration import acceleration_scope
        with acceleration_scope(True), patch.object(M, "mini_cuda_artifact_present", return_value=False), \
                patch.object(M, "_cuda_backend_available", return_value=True), \
                patch.object(K, "artifact_present", side_effect=AssertionError("foreign operator")):
            self.assertIsNone(M.qualify_mini_cuda_projection(self.runner, None, None))
        self.assertFalse(self.runner.pending)
        self.assertIsNone(self.runner.native_module_observer)

    def test_only_real_current_main_custody_can_create_a_native_module_observer(self):
        observer = self.observer()
        self.assertEqual(observer.bytes(), 3 * MB)
        with self.ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT bytes FROM process_device_samples").fetchone()[0], 3 * MB)
            db.execute("DELETE FROM managed_process_owners")
        with self.assertRaises(ValueError): R.NativeModuleResidency(self.runner)

    def test_module_code_stays_charged_after_window_runner_and_brain_end_until_process_death(self):
        observer = self.observer()
        window = self.runner._window(2 * MB + R.MODULE_INITIALIZATION_BYTES)
        window.touched = self.runner.touched = True
        scope = observer.scope(window)
        kernel = object()  # Metadata lifetime marker, not a device library.
        scope.loaded(kernel); scope.launched_on_current_stream()
        self.amounts["driver"] = 5 * MB
        self.now += 1; self.publish()
        self.runner._retire()
        self.assertTrue(window.closed)
        self.assertTrue(R.module_warm(GPU))
        self.assertIs(R._MODULES[(os.getpid(), GPU)].kernel, kernel)
        self.assertEqual(self.ledger.device_status(self.actor, GPU)["groupAllocatorAccountedBytes"], 5 * MB)
        self.runner.close()  # Empty allocator cache, NOT persistent module code.
        self.ledger.remove_owner(self.actor)
        self.assertEqual(self.ledger.device_status(self.actor, GPU)["groupAllocatorAccountedBytes"], 4 * MB)
        self.ledger.process_alive = lambda _pid: False  # Explicit death DATA, never a kill.
        self.assertEqual(self.ledger.device_status(self.actor, GPU)["groupAllocatorAccountedBytes"], 0)

    def test_driver_module_residency_is_not_reusable_allocator_cache(self):
        observer = self.observer()
        grant = self.ledger.device_grant(self.actor, "cuda:0")
        self.amounts["driver"] = 10 * MB
        self.now += 1; self.publish()
        value = self.runner._observation(grant, grant, {})
        self.assertEqual(value["allocatedBytes"], 10 * MB)
        self.assertEqual(value["reusableAllocatorBytes"], MB)  #2MiB reserved -1MiB tensors.
        self.assertEqual(observer.bytes(), 10 * MB)

    def test_replacement_module_cannot_inherit_or_be_overwritten_by_old_warm_proof(self):
        observer = self.observer()
        window = self.runner._window(2 * MB + R.MODULE_INITIALIZATION_BYTES)
        first = observer.scope(window)
        first.loaded(object()); first.launched_on_current_stream()
        first.measured_retirement()
        self.assertTrue(R.module_warm(GPU, kernel=first.kernel))

        replacement = observer.scope(window)
        replacement.loaded(object())
        self.assertFalse(R.module_warm(GPU))
        first.post_operation_ns = self.now + 1
        first.measured_retirement()
        current = R._MODULES[observer.key]
        self.assertIs(current.kernel, replacement.kernel)
        self.assertEqual(current.after_ns, first.post_operation_ns)
        self.assertFalse(current.warm)

        replacement.launched_on_current_stream()
        replacement.measured_retirement()
        self.assertTrue(R.module_warm(GPU, kernel=replacement.kernel))
        self.assertFalse(R.module_warm(GPU, kernel=first.kernel))
        self.now += 2; self.publish()
        self.runner._retire()

    def test_optional_metal_session_retires_only_on_thermal_pressure(self):
        session = types.SimpleNamespace(close=Mock())
        runner = types.SimpleNamespace(_vulkan_session=session)
        with patch.object(R, "_metal_thermal_pressure", return_value=False):
            self.assertTrue(R.retain_optional_metal_session(runner, eligible=True))
        session.close.assert_not_called()
        self.assertIs(runner._vulkan_session, session)
        with patch.object(R, "_metal_thermal_pressure", return_value=True):
            failure = RuntimeError("original session fence is not settled")
            session.close.side_effect = failure
            with self.assertRaises(RuntimeError) as caught:
                R.retain_optional_metal_session(runner, eligible=True)
            self.assertIs(caught.exception, failure)
            self.assertIs(runner._vulkan_session, session)
            session.close.side_effect = None
            self.assertFalse(R.retain_optional_metal_session(runner, eligible=True))
        self.assertIsNone(runner._vulkan_session)

    @unittest.skipUnless(sys.platform == "darwin", "macOS thermal property unavailable")
    def test_actual_macos_thermal_query_is_read_only_and_returns_a_known_state(self):
        binding = R._darwin_thermal_reader()
        self.assertIsNotNone(binding)
        _foundation, _objc, read, process, selector = binding
        self.assertIn(read(process, selector), (0, 1, 2, 3))

    def test_fake_released_or_rebound_native_scopes_cannot_load_a_kernel(self):
        observer = self.observer()
        with self.assertRaises(R.NativeModuleResidencyUnavailable): R.require_native_module_scope(object())
        with self.assertRaises(R.NativeModuleResidencyUnavailable):
            observer.scope(types.SimpleNamespace(owner=self.runner, native=object()))
        window = self.runner._window(2 * MB)
        scope = observer.scope(window)
        self.runner._retire()
        with self.assertRaises(R.NativeModuleResidencyUnavailable): scope.require()

    def test_missing_telemetry_or_insufficient_room_keeps_original_gpu_path_without_loading(self):
        with patch.object(K, "artifact_present", return_value=True), patch.object(self.ledger, "process_device_reservation_sample",
                side_effect=ValueError("unknown daemon report")):
            self.assertEqual(R.prepare_native_module(self.runner, 2 * MB), (False, 0))
        self.assertIsNone(self.runner.native_module_observer)
        with patch.object(K, "artifact_present", return_value=True):
            self.assertEqual(R.prepare_native_module(self.runner, 250 * MB), (False, 0))
            self.assertEqual(R.prepare_native_module(self.runner, 2 * MB), (True, R.MODULE_INITIALIZATION_BYTES))
        self.assertEqual(self.policy.device_resources.apply_allocator_limit.call_count, 0)

    def test_known_module_cannot_become_zero_when_telemetry_disappears(self):
        R._MODULES[(os.getpid(), GPU)] = R._ResidentModule(object(), True)
        with patch.object(self.ledger, "process_device_reservation_sample", side_effect=ValueError("lost")):
            with self.assertRaises(R.NativeModuleResidencyUnavailable): R.prepare_native_module(self.runner, 2 * MB)
        self.assertTrue(R.module_resident(GPU))

    def test_physical_reservation_counter_delta_covers_growth_and_rejects_counter_reset(self):
        observer = self.observer()
        self.amounts["counter"] += 4 * MB
        self.assertEqual(observer.bytes(), 7 * MB)
        self.amounts["counter"] = 99 * MB
        with self.assertRaises(R.NativeModuleResidencyUnavailable): observer.bytes()

    def test_cold_module_wait_is_bounded_and_keeps_original_promise_until_daemon_report(self):
        observer = self.observer()
        window = self.runner._window(2 * MB + R.MODULE_INITIALIZATION_BYTES)
        window.touched = self.runner.touched = True
        scope = observer.scope(window)
        scope.loaded(object()); scope.launched_on_current_stream()
        self.now += 1
        with patch.object(R.time, "monotonic", side_effect=(0, 1)):
            with self.assertRaises(C.ProjectionRetirementPending): self.runner._retire()
        self.assertFalse(window.closed)
        self.assertIsNotNone(window.native)
        self.assertFalse(window.native.released)
        self.amounts["driver"] = 5 * MB
        self.publish()
        self.runner._retire()
        self.assertTrue(window.closed)

    def test_readonly_receipt_does_not_wait_for_its_callers_write_transaction(self):
        with self.ledger._transaction() as db:
            db.execute("UPDATE process_device_reservation_counters SET reservation_counter=reservation_counter+1")
            receipt = self.ledger.process_device_reservation_sample(self.actor, "cuda:0")
            self.assertEqual(receipt["nativeReservationCounter"], 100 * MB)  # Last committed data, not this uncommitted write.

    def test_distinct_daemon_and_policy_ledgers_share_only_the_actual_process_birth(self):
        import managed_memory_inventory
        key = self.pid, self.ledger.session
        previous = Base.L._DEVICE_PROCESS_BIRTH.pop(key, None)
        def restore():
            Base.L._DEVICE_PROCESS_BIRTH.pop(key, None)
            if previous is not None: Base.L._DEVICE_PROCESS_BIRTH[key] = previous
        self.addCleanup(restore)
        del self.ledger._device_process_birth_cache
        # Explicit OS-probe DATA; never presented as a real PID observation.
        observed = types.SimpleNamespace(rows={self.pid: types.SimpleNamespace(birth_token="win32:111")})
        with patch.object(managed_memory_inventory, "observe_managed_memory", return_value=observed) as probe:
            self.publish()
        probe.assert_called_once()
        consumer = Base.L.SharedResourceLedger(self.ledger.path, now_ns=lambda: self.now)
        self.assertFalse(hasattr(consumer, "_device_process_birth_cache"))
        with patch.object(managed_memory_inventory, "observe_managed_memory", side_effect=AssertionError("projection reader cannot probe process state")):
            receipt = consumer.process_device_reservation_sample(self.actor, "cuda:0")
        self.assertEqual(receipt["allocatedBytes"], 3 * MB)

    def test_reader_rejects_stale_future_and_wrong_device_scope_receipts(self):
        for column, value in (("observed_ns", self.now - 1_000_000_001), ("observed_ns", self.now + 1),
                ("source_kind", "process-allocator"), ("execution_device", "cuda:1"), ("memory_group_id", "foreign")):
            self.publish()
            with self.ledger._transaction() as db:
                db.execute("UPDATE process_device_samples SET " + column + "=?", (value,))
                if column == "observed_ns": db.execute("UPDATE process_device_reservation_counters SET observed_ns=?", (value,))
            with self.assertRaises(ValueError): self.ledger.process_device_reservation_sample(self.actor, "cuda:0")
            if column == "observed_ns":
                with self.ledger._transaction() as db:
                    db.execute("UPDATE process_device_samples SET observed_ns=?", (self.now,))
                    db.execute("UPDATE process_device_reservation_counters SET observed_ns=?", (self.now,))

    def test_loader_needs_the_extra_live_envelope_and_numeric_qualification_phase(self):
        observer = self.observer()
        self.runner._native_module_initialization = True
        window = self.runner._window(2 * MB + R.MODULE_INITIALIZATION_BYTES)
        window.touched = self.runner.touched = True
        window.native_module_initialization = True
        scope = observer.scope(window)
        with self.assertRaises(R.NativeModuleInitializationRequired): scope.library_loading()
        self.runner._native_qualifying = True
        scope.library_loading()
        with self.ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM native_device_module_tracking").fetchone()[0], 1)
        self.runner._retire()

    def test_daemon_reconciles_module_residency_after_cache_release_without_runner_calls(self):
        observer = self.observer()
        self.runner._native_qualifying = True
        self.runner._native_module_initialization = True
        window = self.runner._window(2 * MB + R.MODULE_INITIALIZATION_BYTES)
        window.native_module_initialization = True
        window.touched = self.runner.touched = True
        scope = observer.scope(window)
        scope.library_loading(); scope.loaded(object()); scope.launched_on_current_stream()
        self.amounts["driver"] = 5 * MB
        self.now += 1; self.publish()
        self.runner._retire()
        self.assertEqual(self.ledger.device_status(self.actor, GPU)["groupAllocatorAccountedBytes"], 5 * MB)
        self.amounts.update(driver=4 * MB, allocator=MB)
        self.now += 1; self.publish()
        self.assertEqual(self.ledger.device_status(self.actor, GPU)["groupAllocatorAccountedBytes"], 4 * MB)

    def test_daemon_does_not_change_the_legacy_allocator_only_path(self):
        self.ledger.record_device_sample(GPU, observe=lambda: {"allocatedBytes": 2 * MB, "capacityMeasured": True, "memoryGroupId": GPU})
        self.amounts["driver"] = 10 * MB
        self.now += 1; self.publish()
        self.assertEqual(self.ledger.device_status(self.actor, GPU)["groupAllocatorAccountedBytes"], 2 * MB)

    def test_worker_daemon_carries_counter_into_the_real_ledger_atomically(self):
        from worker_device_reporting import WorkerDeviceReporter
        def sample(grants, **_options):
            return [{"deviceId": grant["deviceId"], "executionDevice": grant["executionDevice"],
                "memoryGroupId": grant["memoryGroupId"], "allocatedBytes": 7 * MB, "measuredAtNs": self.now,
                "usageScope": "process-driver", "verified": True, "nativeReservationCounter": 101 * MB} for grant in grants]
        reporter = WorkerDeviceReporter(self.actor, ledger_provider=lambda: self.ledger,
            torch_module=object(), sample_provider=sample)
        self.assertEqual(reporter.sample_once(), 1)
        receipt = self.ledger.process_device_reservation_sample(self.actor, "cuda:0")
        self.assertEqual(receipt["allocatedBytes"], 7 * MB)
        self.assertEqual(receipt["nativeReservationCounter"], 101 * MB)

    def test_ordinary_execution_never_promotes_an_unqualified_native_binary(self):
        import torch
        a, signs = torch.ones((2, 9), dtype=torch.int8), torch.full((3, 3), 0x55, dtype=torch.uint8)
        self.runner.run_owned = Mock(return_value="ordinary")
        with patch.object(R, "prepare_native_module", return_value=(False, 0)) as prepare:
            self.assertEqual(self.runner.execute(None, a, signs, None, 9, 3, lambda: False), "ordinary")
            self.assertFalse(prepare.call_args.kwargs["eligible"])
        self.runner._native_kernel_qualified = True
        self.runner._execution_mode = "native-packed"
        with patch.object(R, "prepare_native_module", return_value=(False, 0)) as prepare:
            self.runner.execute(None, a, signs, None, 9, 3, lambda: False)
            self.assertTrue(prepare.call_args.kwargs["eligible"])

    def test_late_native_availability_requires_its_own_exact_numeric_qualification(self):
        import torch
        identity = ("existing",)
        self.runner.receipt = C._GpuReceipt(identity)
        def reference(activity, _signs, _states, _width, rows, **_options):
            return torch.zeros((activity.shape[0], rows), dtype=torch.int64)
        def execute(_function, activity, _signs, _states, _width, rows, _cancelled):
            self.assertTrue(self.runner._native_qualifying)
            self.runner._last_native_executed = True
            return reference(activity, None, None, None, rows)
        self.runner.execute = execute
        with patch.object(K, "artifact_present", return_value=True):
            self.runner.qualify(reference, identity, lambda: False)
        self.assertTrue(self.runner._native_kernel_qualified)

    def test_wrong_native_numeric_result_falls_back_to_existing_gpu_arithmetic(self):
        import torch
        calls = []
        def reference(activity, _signs, _states, _width, rows, **_options):
            return torch.zeros((activity.shape[0], rows), dtype=torch.int64)
        def execute(_function, activity, _signs, _states, _width, rows, _cancelled):
            native = not self.runner._native_kernel_rejected
            calls.append(native)
            self.runner._last_native_executed = native
            return reference(activity, None, None, None, rows) + int(native)
        self.runner.execute = execute
        self.runner.qualify(reference, ("new",), lambda: False)
        self.assertEqual(calls, [True, False])
        self.assertTrue(self.runner._native_kernel_rejected)
        self.assertFalse(self.runner._native_kernel_qualified)

    def test_code_mapping_ram_is_transient_and_absorbed_only_by_a_newer_verified_sample(self):
        observer = self.observer()
        self.runner._native_qualifying = self.runner._native_module_initialization = True
        window = self.runner._window(2 * MB + R.MODULE_INITIALIZATION_BYTES)
        window.touched = self.runner.touched = True
        scope = observer.scope(window)
        scope.library_loading(); scope.loaded(object()); scope.launched_on_current_stream()
        self.now += 1; self.publish()
        self.runner._retire()
        self.assertEqual(self.ledger.status(owner=self.actor)["ownerRamEscrowBytes"], R.MODULE_HOST_INITIALIZATION_BYTES)
        # An older status read cannot claim to have observed mapping/JIT RAM.
        self.assertEqual(self.ledger.status(observed_ns=self.now - 1, verified=True, owner=self.actor,
            observed_pids=(self.pid,))["ownerRamEscrowBytes"], R.MODULE_HOST_INITIALIZATION_BYTES)
        self.assertEqual(self.ledger.status(observed_ns=self.now + 1, verified=True, owner=self.actor,
            observed_pids=(self.pid,))["ownerRamEscrowBytes"], 0)

    def test_insufficient_host_mapping_room_does_not_tighten_old_gpu_execution(self):
        self.host_status["ownerRamHeadroomBytes"] = R.MODULE_HOST_INITIALIZATION_BYTES - 1
        with patch.object(K, "artifact_present", return_value=True):
            self.assertEqual(R.prepare_native_module(self.runner, 2 * MB), (False, 0))
        self.assertIsNone(self.runner.native_module_observer)
        self.assertEqual(self.ledger.status(owner=self.actor)["ownerRamEscrowBytes"], 0)

    def test_fresh_settings_epoch_rebinds_measurement_without_losing_old_allocation_custody(self):
        observer = self.observer()
        window = self.runner._window(2 * MB)
        window.touched = self.runner.touched = True
        with self.ledger._transaction() as db:
            db.execute("UPDATE active_runtime_ram SET epoch=2")
            db.execute("UPDATE active_runtime_devices SET epoch=2,selection_sha256=?", ("c" * 64,))
        self.now += 1; self.publish()
        self.assertEqual(observer.bytes(), 3 * MB)  # Read-only reconciliation, NOT a new old-epoch grant.
        self.runner._retire()
        self.assertTrue(window.closed)
        with patch.object(K, "artifact_present", return_value=True):
            self.assertEqual(R.prepare_native_module(self.runner, 2 * MB), (True, R.MODULE_INITIALIZATION_BYTES))
        self.assertEqual(self.runner.native_module_observer.grant["epoch"], 2)

    def test_stop_before_a_warm_kernel_launch_does_not_forget_existing_module_warmth(self):
        kernel = object()
        R._MODULES[(os.getpid(), GPU)] = R._ResidentModule(kernel, True, self.now)
        observer = self.observer()
        window = self.runner._window(2 * MB)
        window.touched = self.runner.touched = True
        scope = observer.scope(window)
        scope.loaded(kernel)  # Stop happens before launch; no new library/JIT.
        self.runner._retire()
        self.assertTrue(R.module_warm(GPU))


class AmdSmiProcessDataCases(unittest.TestCase):
    def provider(self, processes, *, uuid="GPU-amd-exact"):
        module = types.SimpleNamespace(amdsmi_init=lambda: None, amdsmi_get_processor_handles=lambda: [object()],
            amdsmi_get_gpu_enumeration_info=lambda _handle: {"hip_uuid": uuid},
            amdsmi_get_gpu_process_list=lambda _handle: processes)
        return H._AmdSmiProvider(module)

    def test_exact_hip_uuid_and_pid_select_vram_bytes_not_host_or_other_process_memory(self):
        provider = self.provider([{"pid": 11, "memory_usage": {"vram_mem": 999}},
            {"pid": 12, "memory_usage": {"vram_mem": 123, "cpu_mem": 456, "gtt_mem": 789}}])
        self.assertEqual(provider.sample(["cuda:GPU-amd-exact"], 12), {"cuda:GPU-amd-exact": 123})
        self.assertEqual(provider.sample(["cuda:GPU-amd-exact"], 13), {"cuda:GPU-amd-exact": 0})
        with self.assertRaises(D.DeviceDriverUsageUnavailable): provider.sample(["cuda:other"], 12)

    def test_unknown_negative_boolean_and_ambiguous_vram_reports_stay_unavailable(self):
        for used in (None, -1, True, 1.5, (1 << 64) - 1):
            with self.assertRaises(D.DeviceDriverUsageUnavailable):
                self.provider([{"pid": 12, "memory_usage": {"vram_mem": used}}]).sample(["cuda:GPU-amd-exact"], 12)
        row = {"pid": 12, "memory_usage": {"vram_mem": 123}}
        with self.assertRaises(D.DeviceDriverUsageUnavailable):
            self.provider([row, row]).sample(["cuda:GPU-amd-exact"], 12)

    def test_real_process_reporter_branch_uses_amd_provider_for_hip_not_nvidia_xml(self):
        grant = {"device_id": "cuda:GPU-amd-exact", "execution_device": "cuda:0", "memory_group_id": "vram:amd"}
        with patch.object(D, "_driver_pid", return_value=12), patch.object(H, "query_amdsmi_process_usage",
                return_value={grant["device_id"]: 123}) as provider:
            result = D.sample_current_process_device(grant,
                torch_module=types.SimpleNamespace(version=types.SimpleNamespace(hip="vendor-fixture")), now_ns=456)
        self.assertEqual(result["allocatedBytes"], 123)
        self.assertEqual(result["usageScope"], "process-driver")
        provider.assert_called_once_with([grant["device_id"]], pid=12)

    def test_native_reservation_counter_is_captured_before_vendor_query(self):
        events = []
        runtime = types.SimpleNamespace(version=types.SimpleNamespace(hip="fixture"), cuda=types.SimpleNamespace(
            is_initialized=lambda: True, memory=types.SimpleNamespace(get_allocator_backend=lambda: "native"),
            memory_stats=lambda _device: events.append("counter") or {"reserved_bytes.all.allocated": 123}))
        selected = {"device_id": "cuda:GPU-amd-exact", "execution_device": "cuda:0", "memory_group_id": "vram:amd"}
        with patch.object(D, "_driver_pid", return_value=12), patch.object(H, "query_amdsmi_process_usage",
                side_effect=lambda *_args, **_options: events.append("driver") or {selected["device_id"]: 7}):
            result = D.sample_current_process_device(selected, torch_module=runtime, now_ns=456)
        self.assertEqual(events, ["counter", "driver"])
        self.assertEqual(result["nativeReservationCounter"], 123)

    def test_unsupported_allocator_counter_is_unavailable_not_a_fake_zero(self):
        stats = Mock(side_effect=AssertionError("unsupported allocator stats must not be sampled"))
        runtime = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: True,
            memory=types.SimpleNamespace(get_allocator_backend=lambda: "cudaMallocAsync"), memory_stats=stats))
        self.assertIsNone(D.native_reservation_counter(runtime, "cuda:0"))
        stats.assert_not_called()
        runtime.cuda.memory.get_allocator_backend = lambda: "native"
        with patch.dict(os.environ, {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}):
            self.assertIsNone(D.native_reservation_counter(runtime, "cuda:0"))
        stats.assert_not_called()


class ImplementationSelectionDataCases(unittest.TestCase):
    """Synthetic clocks/CPU outputs only, never a GPU performance claim."""
    def test_fastest_exact_gpu_implementation_is_measured_and_restored_per_geometry(self):
        import torch
        for native_ns in (1000, 5000):
            clock = [0]
            class Lease:
                def release(self): pass
                def __enter__(self): return self
                def __exit__(self, *_): pass
            row = {"id": GPU, "executionDevice": "cuda:0", "memoryGroupId": GPU, "backend": "cuda",
                "kind": "gpu", "unifiedMemory": False, "totalBytes": 1024 * MB}
            manager = types.SimpleNamespace(settings={"allocations": [{"deviceId": GPU, "enabled": True}]},
                topology=lambda: {"devices": [row]})
            policy = types.SimpleNamespace(device_resources=manager, _cooperative_projection_auto=True,
                shared_ledger=types.SimpleNamespace(device_grant=lambda *_: {"device_id": GPU, "memory_group_id": GPU, "ceiling": 1024 * MB}),
                shared_resource_owner_id="data", reserve_ram=lambda *_: Lease())
            class Owner: pass
            owner = Owner()
            owner._native_core_pager = types.SimpleNamespace(shared_resource_policy=policy, mutation_revision=0)
            class Runner:
                def __init__(self, _policy, entry):
                    self.row, self._execution_mode = dict(entry), "torch"
                    self._native_kernel_qualified, self._native_kernel_rejected = True, False
                def qualify(self, *_): pass
                def execute(self, function, activity, signs, states, width, rows, cancelled):
                    C._check(cancelled)
                    return function(activity, signs, states, width, rows, validate_reserved=False)
                def close(self): pass
            def reference(activity, _signs, _states, _width, rows, **_options):
                return torch.zeros((activity.shape[0], rows), dtype=torch.int64)
            controller = C._Controller(policy)
            original = controller._run
            def timed(plan, axis, *args):
                result = original(plan, axis, *args)
                if len(plan) > 1: cost = 100000
                elif plan[0][0] == "cpu": cost = 3000
                else: cost = native_ns if controller.runners["cuda:0"]._execution_mode == "native-packed" else 2000
                clock[0] += cost
                return result
            a, signs = torch.ones((2, 9), dtype=torch.int8), torch.full((3, 3), 0x55, dtype=torch.uint8)
            try:
                with patch.object(C, "_GpuRunner", Runner), patch.object(C.time, "perf_counter_ns", side_effect=lambda: clock[0]), \
                        patch.object(controller, "_run", side_effect=timed):
                    actual = controller.execute(reference, a, signs, None, 9, 3, owner, manager, lambda: False)
                    expected_mode = "native-packed" if native_ns < 2000 else "torch"
                    self.assertEqual(controller.last["selectedDeviceImplementations"], {"cuda:0": expected_mode})
                    measured = {entry.get("implementation") for entry in controller.last["candidates"]
                        if entry["devices"] == ["cuda:0"] and "elapsedNs" in entry}
                    self.assertTrue({"torch", "native-packed"}.issubset(measured))
                    self.assertTrue(torch.equal(actual, reference(a, signs, None, 9, 3)))
                    controller.runners["cuda:0"]._execution_mode = "torch" if expected_mode == "native-packed" else "native-packed"
                    controller.execute(reference, a, signs, None, 9, 3, owner, manager, lambda: False)
                    self.assertEqual(controller.runners["cuda:0"]._execution_mode, expected_mode)
            finally:
                controller.close()


if __name__ == "__main__": unittest.main()
