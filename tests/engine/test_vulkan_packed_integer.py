"""Tiny exact Vulkan primitive checks, never a brain/model/training fixture.

Real hardware tests require an explicitly provided normal-builder bundle via
OMNI_TEST_VULKAN_DIRECTORY. Missing hardware is a skip, not a fake Vulkan device.
"""
from __future__ import annotations

import ctypes
import importlib
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
CANCEL = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


def paired_add(low, high, value):
    result = (low + (value & 0xffffffff)) & 0xffffffff
    return result, (high + (0xffffffff if value < 0 else 0) + int(result < low)) & 0xffffffff


class PairedIntegerContracts(unittest.TestCase):
    def test_signed32_tile_addition_is_exact_across_low_and_high_word_carries(self):
        rng = random.Random(61921)
        for total in (0, 1, -1, (1 << 31), -(1 << 31), (1 << 32) - 1,
                      (1 << 40) - 1, -(1 << 40), (1 << 62), -(1 << 62)):
            for delta in (-8388608, -2048, -1, 0, 1, 2048, 8388608):
                low, high = paired_add(total & 0xffffffff, (total >> 32) & 0xffffffff, delta)
                self.assertEqual(low | (high << 32), (total + delta) & ((1 << 64) - 1))
        for _ in range(1000):
            total = rng.randrange(-(1 << 62), 1 << 62)
            delta = rng.randrange(-8388608, 8388609)
            low, high = paired_add(total & 0xffffffff, (total >> 32) & 0xffffffff, delta)
            self.assertEqual(low | (high << 32), (total + delta) & ((1 << 64) - 1))


class LinuxVulkanSessionCustody(unittest.TestCase):
    def test_uuid_publication_and_unknown_native_lifetimes(self):
        # Exercise the real creation/custody code with a recording CABI seam,
        # not a Linux device, installed loader, or qualified operation.
        from omni_core import linux_vulkan_artifacts as A, native_device_residency as N, vulkan_packed_integer as V

        with tempfile.TemporaryDirectory(prefix="omni-linux-vulkan-session-") as folder:
            loader = Path(folder) / "libvulkan.so.1"
            loader.touch()
            kernel = V._Kernel(object(), object(), b"\x03\x02\x23\x07" + bytes(16), os.fsencode(loader), ())
            uuid = bytes(range(16, 32))
            binding = V._LinuxBinding(kernel, uuid, A.file_identity(loader))
            identifier = "cuda:GPU-10111213-1415-1617-1819-1a1b1c1d1e1f"
            grant = dict(device_id=identifier, execution_device="cuda:7", memory_group_id=identifier)
            row = dict(id=identifier, executionDevice="cuda:7", memoryGroupId=identifier, backend="cuda", unifiedMemory=False)
            runner = types.SimpleNamespace(row=row, _vulkan_session=None)
            observer = object.__new__(N.NativeModuleResidency)
            observer.reading = lambda: {"grant": grant}
            lease = types.SimpleNamespace(allocator_envelope_bytes=N.MODULE_INITIALIZATION_BYTES + V.BUFFER_BYTES,
                released=False)

            def window_scope():
                window = types.SimpleNamespace(owner=runner, touched=True, native_module_initialization=True,
                    vulkan_session=None)
                scope = types.SimpleNamespace(window=window, lease=lease, observer=observer, grant=grant,
                    kernel=kernel, require=lambda: None, cancelled=None, begin_independent_driver_work=lambda: None)
                window.native_module_scope = scope
                return scope

            events, state = [], {"actualUuid": uuid, "fenceStatus": 0, "dropDestroyAck": False}
            def create(path, _shader, length, wanted, count, returned):
                events.append("create")
                self.assertEqual((path.value, length, bytes(wanted), count),
                    (kernel.runtime, len(kernel.shader), uuid, 16))
                ctypes.cast(returned, ctypes.POINTER(ctypes.c_void_p))[0] = 0x1234
                return 0
            def identity(context, output, count):
                self.assertEqual(context.value, 0x1234)
                ctypes.memmove(output, state["actualUuid"], count)
                return 0
            def poll(_context): events.append("poll"); return state["fenceStatus"]
            def destroy(_context):
                events.append("destroy")
                if state["dropDestroyAck"]: raise OSError("lost receipt")
                return 0
            def allocated(_context, output):
                ctypes.cast(output, ctypes.POINTER(ctypes.c_uint64))[0] = 2097152
                return 0
            functions = (create, identity, None, poll, destroy, allocated)
            with patch.object(V.sys, "platform", "linux"), \
                    patch.object(N, "require_native_module_scope", side_effect=lambda scope: scope), \
                    patch.object(V, "load_owned_linux_vulkan", return_value=binding), patch.object(V, "_bound", return_value=functions):
                scope = window_scope()
                session = V.open_owned_linux_vulkan(scope)
                self.assertTrue(session.ready)
                self.assertEqual(session.allocated, 2097152)
                self.assertIs(scope.window.vulkan_session, session)
                self.assertIs(runner._vulkan_session, session)
                state["fenceStatus"] = 5
                with self.assertRaises(V.VulkanUnavailable): session.retire()
                self.assertFalse(lease.released)
                self.assertEqual(session.context.value, 0x1234)
                state["fenceStatus"] = 0
                session.retire(); session.close()

                state["actualUuid"] = bytes(16)
                self.assertIsNone(V.open_owned_linux_vulkan(window_scope()))
                self.assertIsNone(runner._vulkan_session)  # Refused context was destroyed, not published.

                state.update(actualUuid=uuid, dropDestroyAck=True)
                scope = window_scope()
                session = V.open_owned_linux_vulkan(scope)
                with self.assertRaisesRegex(OSError, "lost receipt"): session.close()
                before = list(events)
                with self.assertRaises(V.VulkanUnavailable): session.retire()
                with self.assertRaises(V.VulkanUnavailable): session.close()
                self.assertEqual(events, before)  # Never use a possibly freed native pointer.
                self.assertIs(scope.window.vulkan_session, session)
                self.assertIs(runner._vulkan_session, session)
                self.assertFalse(lease.released)


class ActualVulkanPrimitive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("OMNI_TEST_VULKAN_DIRECTORY")
        if sys.platform != "darwin" or not value:
            raise unittest.SkipTest("explicit normal-builder selected-Metal Vulkan bundle is required")
        cls.directory = Path(value).resolve()
        manifest = json.loads((cls.directory / "vulkan-integer-manifest.json").read_text())
        sources = hashlib.sha256()
        for name in ("packed_vulkan_integer.h", "packed_vulkan_integer.comp", "packed_vulkan_integer.cpp"):
            sources.update(name.encode("ascii") + b"\0")
            sources.update((ROOT / "engine/omni_core/kernels" / name).read_bytes())
        if manifest.get("sourceSha256") != sources.hexdigest():
            raise AssertionError("Vulkan primitive bundle is not the current kernel source")
        for field, name in (("sha256", "file"), ("shaderSha256", "shader"), ("runtimeSha256", "runtime")):
            with (cls.directory / manifest[name]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != manifest[field]:
                    raise AssertionError("Vulkan primitive artifact hash changed")
        cls.library = ctypes.CDLL(str(cls.directory / manifest["file"]))
        prototypes = {
            "metal_registry_id": [ctypes.c_void_p],
            "create": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p],
            "project": [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 3 + [ctypes.c_void_p] * 3,
            "poll": [ctypes.c_void_p], "destroy": [ctypes.c_void_p],
            "allocated_bytes": [ctypes.c_void_p] * 2, "registry_id": [ctypes.c_void_p] * 2,
        }
        for name, arguments in prototypes.items():
            function = getattr(cls.library, "omni_vulkan_integer_" + name)
            function.argtypes, function.restype = arguments, ctypes.c_int
            setattr(cls, name, staticmethod(function))
        cls.registry = ctypes.c_uint64()
        if cls.metal_registry_id(ctypes.byref(cls.registry)) or not cls.registry.value:
            raise unittest.SkipTest("selected Metal physical identity is absent/ambiguous")
        body = (cls.directory / manifest["shader"]).read_bytes()
        cls.shader = (ctypes.c_uint32 * (len(body) // 4)).from_buffer_copy(body)
        cls.context = ctypes.c_void_p()
        code = cls.create(str(cls.directory / manifest["runtime"]).encode(), cls.shader,
            len(body), cls.registry.value, ctypes.byref(cls.context))
        if code or not cls.context.value:
            raise AssertionError("real Vulkan context initialization failed with status " + str(code))
        cls.addClassCleanup(cls.retire_context)

    @classmethod
    def retire_context(cls):
        if cls.poll(cls.context) or cls.destroy(cls.context):
            raise AssertionError("Vulkan completion unknown; actual context must remain owned until process exit")

    def run_projection(self, values, codes, states=None, *, cancelled=None):
        samples, width, rows = len(values), len(values[0]), len(codes)
        activity = (ctypes.c_int8 * (samples * width))(*(value for row in values for value in row))
        packed = [0xff] * (rows * ((width + 3) // 4))
        for row in range(rows):
            for column in range(width):
                at, shift = row * ((width + 3) // 4) + column // 4, (column % 4) * 2
                packed[at] = (packed[at] & ~(3 << shift)) | (codes[row][column] << shift)
        signs = (ctypes.c_uint8 * len(packed))(*packed)
        strengths = None if states is None else (ctypes.c_uint8 * (rows * width))(*(value for row in states for value in row))
        result = (ctypes.c_int64 * (samples * rows))(*([0x12345678] * (samples * rows)))
        callback = None if cancelled is None else CANCEL(lambda _context: int(cancelled()))
        code = self.project(self.context, activity, signs, strengths, samples, width, rows,
            result, None if callback is None else ctypes.cast(callback, ctypes.c_void_p), None)
        return code, list(result)

    def test_actual_device_and_buffer_bind_the_one_existing_metal_identity(self):
        registry, allocated = ctypes.c_uint64(), ctypes.c_uint64()
        self.assertEqual(self.registry_id(self.context, ctypes.byref(registry)), 0)
        self.assertEqual(registry.value, self.registry.value)
        self.assertEqual(self.allocated_bytes(self.context, ctypes.byref(allocated)), 0)
        self.assertGreaterEqual(allocated.value, 2097152)
        self.assertLessEqual(allocated.value, 2097152 + 65536)
        foreign = ctypes.c_void_p()
        self.assertNotEqual(self.create(str(self.directory / "libMoltenVK.dylib").encode(), self.shader,
            ctypes.sizeof(self.shader), self.registry.value + 1, ctypes.byref(foreign)), 0)
        self.assertFalse(foreign.value)

    def test_exact_packed_bytes_gains_padding_and_every_tile_boundary(self):
        rng = random.Random(5217)
        for samples, width, rows in ((1, 1, 1), (2, 9, 3), (2, 4095, 3),
                                     (8, 4096, 2), (9, 4097, 3), (9, 17, 257)):
            values = [[rng.randrange(-128, 128) for _ in range(width)] for _ in range(samples)]
            codes = [[rng.randrange(3) for _ in range(width)] for _ in range(rows)]
            strengths = [[rng.randrange(256) for _ in range(width)] for _ in range(rows)]
            for states in (None, strengths):
                expected = [sum(values[b][c] * (codes[r][c] - 1)
                    * (1 if states is None else (states[r][c] & 15) + 1) for c in range(width))
                    for b in range(samples) for r in range(rows)]
                status, actual = self.run_projection(values, codes, states)
                self.assertEqual(status, 0, (samples, width, rows))
                self.assertEqual(actual, expected, (samples, width, rows))

    def test_real_gpu_carry_exceeds_signed32_without_wrapping(self):
        width = 2097153  # Exact positive/negative totals cross unsigned32 too.
        for code, sign in ((0, 1), (2, -1)):
            activity = (ctypes.c_int8 * width)(*([-128] * width))
            packed = (ctypes.c_uint8 * ((width + 3) // 4))(*([code * 0x55] * ((width + 3) // 4)))
            states = (ctypes.c_uint8 * width)(*([0xff] * width))
            output = (ctypes.c_int64 * 1)()
            self.assertEqual(self.project(self.context, activity, packed, states, 1, width, 1, output, None, None), 0)
            self.assertEqual(output[0], sign * width * 128 * 16)

    def test_reserved_and_cancelled_results_are_not_published_and_next_work_is_safe(self):
        status, output = self.run_projection([[1, -128, 127]], [[0, 3, 2]], [[255, 255, 255]])
        self.assertEqual(status, 3); self.assertEqual(output, [0x12345678])
        status, output = self.run_projection([[1, 2, 3]], [[0, 1, 2]], cancelled=lambda: True)
        self.assertEqual(status, 4); self.assertEqual(output, [0x12345678])
        calls = []
        def after_submit():
            calls.append(None)
            return len(calls) > 1
        status, output = self.run_projection([[1, 2, 3]], [[0, 1, 2]], cancelled=after_submit)
        self.assertEqual(status, 4); self.assertEqual(self.poll(self.context), 0)
        self.assertEqual(self.run_projection([[1, 2, 3]], [[0, 1, 2]]), (0, [2]))

    def test_invalid_geometry_is_refused_before_reading_inputs(self):
        one = (ctypes.c_int8 * 1)(1); output = (ctypes.c_int64 * 1)(123)
        for samples, width, rows in ((0, 1, 1), (1, 0, 1), (-1, 1, 1), (1, (1 << 62), 1), (1 << 62, 2, 2)):
            self.assertEqual(self.project(self.context, one, one, None, samples, width, rows, output, None, None), 1)
            self.assertEqual(output[0], 123)


class ActualOwnedVulkanProjection(unittest.TestCase):
    """Real hardware/driver bytes, explicit synthetic Main selection metadata.

    No saved brain/live app grant/global workload is claimed by this fixture.
    The production owner, native scope, hashing loader and Auto path are real.
    """
    def setUp(self):
        requested = os.environ.get("OMNI_TEST_VULKAN_DIRECTORY")
        if sys.platform != "darwin" or not requested:
            self.skipTest("explicit source-owned Vulkan primitive verification only")
        if Path(requested).resolve() != (ROOT / "engine/omni_core/native").resolve():
            self.skipTest("owned production-loader test requires the normal primary-checkout bundle")
        import torch
        import psutil
        if not torch.backends.mps.is_available(): self.skipTest("actual Metal GPU required")
        self.torch, self.psutil = torch, psutil
        package = "_actual_vulkan_owned_projection"
        if package not in sys.modules:
            namespace = types.ModuleType(package)
            namespace.__path__ = [str(ROOT / "engine/omni_core")]
            sys.modules[package] = namespace
        self.C = importlib.import_module(package + ".cooperative_projection")
        self.L = importlib.import_module(package + ".shared_resource_ledger")
        self.R = importlib.import_module(package + ".native_device_residency")
        self.N = importlib.import_module(package + ".packed_native_kernel")
        self.V = importlib.import_module(package + ".vulkan_packed_integer")
        self.R._MODULES.clear()
        self.addCleanup(self.R._MODULES.clear)
        self.directory = tempfile.TemporaryDirectory(prefix="omni-vulkan-owned-primitive-")
        self.addCleanup(self.directory.cleanup)
        self.ledger = self.L.SharedResourceLedger(Path(self.directory.name) / "quota.sqlite", process_alive=lambda _: True)
        self.ram_budget = psutil.Process().memory_info().rss + 512 * 1024 * 1024
        self.gpu_budget = 256 * 1024 * 1024
        self.ledger.register_owner("tiny-vulkan-operator", 0, self.ram_budget)
        with self.ledger._transaction() as db:
            db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
            db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", ("tiny-vulkan-operator", self.ram_budget,
                self.ram_budget, 0, 1, "manual", 1, os.getpid(), "tiny-operator-data"))
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", ("tiny-vulkan-operator", "mps:0",
                "mps", "ram:system", self.gpu_budget, 1, 1, os.getpid(), "tiny-operator-data", "b" * 64))
        self.row = {"id": "mps:0", "executionDevice": "mps", "backend": "mps", "kind": "gpu", "memoryGroupId": "ram:system",
            "unifiedMemory": True, "totalBytes": psutil.virtual_memory().total, "nativeComputeSupported": True}
        def entry(*_args, **_kwargs):
            used = torch.mps.driver_allocated_memory()
            return {**self.row, "allocatedBytes": torch.mps.current_allocated_memory(), "reservedBytes": used,
                "availableBytes": max(0, torch.mps.recommended_max_memory() - used),
                "recommendedLimitBytes": torch.mps.recommended_max_memory()}, {}
        def budget(*_args, **_kwargs):
            actual, _ = entry()
            used = max(actual["allocatedBytes"], actual["reservedBytes"])
            return {"deviceId": "mps:0", "executionDevice": "mps", "memoryGroupId": "ram:system", "backend": "mps",
                "sharedWithRam": True, "capacityMeasured": True, "enabled": True, "nativeComputeSupported": True,
                "ceilingBytes": self.gpu_budget, "remainingBytes": max(0, self.gpu_budget - used), "allocatedBytes": used}
        def host(**_kwargs):
            resident = psutil.Process().memory_info().rss
            return {"ramAdmissionVerified": True, "ownerRamHeadroomBytes": max(0, self.ram_budget - resident),
                "availableSafeRamBytes": min(psutil.virtual_memory().available, max(0, self.ram_budget - resident)),
                "systemRamBudgetBytes": self.ram_budget, "admissionResidentMemoryBytes": resident}
        self.manager = types.SimpleNamespace(torch=torch, _entry=entry, device_budget=budget,
            settings={"allocations": [{"deviceId": "mps:0", "enabled": True}]},
            topology=lambda: {"devices": [entry()[0]]},
            apply_allocator_limit=lambda *_args, **_kwargs:
                torch.mps.set_per_process_memory_fraction(self.gpu_budget / torch.mps.recommended_max_memory()))
        self.policy = types.SimpleNamespace(device_resources=self.manager, shared_ledger=self.ledger,
            shared_resource_owner_id="tiny-vulkan-operator", _cooperative_projection_auto=True,
            status=host, require_device=lambda *_args: budget(),
            reserve_ram=lambda amount, *_args: self.ledger.reserve("tiny-vulkan-operator", "ram", amount,
                observed_ram_bytes=psutil.Process().memory_info().rss, ram_budget_bytes=self.ram_budget, verified=True))
        self.runner = self.C._GpuRunner(self.policy, self.row)
        self.addCleanup(lambda: torch.mps.set_per_process_memory_fraction(1.))
        self.addCleanup(self.runner.close)

    def values(self):
        t = self.torch
        return (t.tensor([[-128, 127, -1, 0, 3, -4, 99, -101, 17], [1, -2, 3, -4, 5, -6, 7, -8, 9]], dtype=t.int8),
            t.tensor([[0x64, 0x49, 0x52], [0x56, 0x61, 0x49], [0x49, 0x56, 0x61]], dtype=t.uint8),
            t.arange(27, dtype=t.uint8).reshape(3, 9) * 7)

    def test_real_production_scope_executes_and_retains_exact_native_session_charge(self):
        a, signs, states = self.values()
        self.runner.qualify(self.N.packed_forward_i8, ("actual-vulkan-primitive",), lambda: False)
        self.assertTrue(self.runner._native_kernel_qualified)
        self.runner._execution_mode = "vulkan"
        expected = self.N.packed_forward_i8(a, signs, states, 9, 3, validate_reserved=False)
        actual = self.runner.execute(self.N.packed_forward_i8, a, signs, states, 9, 3, lambda: False)
        self.assertTrue(self.torch.equal(actual, expected))
        self.assertEqual(actual.device.type, "cpu")
        self.assertTrue(self.runner._last_native_executed)
        self.assertTrue(self.runner._vulkan_session.context.value)
        self.assertFalse(self.runner.pending)
        grant = self.ledger.device_grant("tiny-vulkan-operator", "mps")
        observation = self.runner._observation(grant, grant, self.policy.status())
        self.assertEqual(observation["reusableAllocatorBytes"], 0)
        measured = self.torch.mps.driver_allocated_memory()
        self.assertEqual(observation["allocatedBytes"], measured)
        self.assertGreaterEqual(measured, self.runner._vulkan_session.allocated)
        self.assertEqual(self.ledger.device_status("tiny-vulkan-operator", "ram:system")["groupAllocatorAccountedBytes"], measured)
        with self.ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT memory_group_id FROM native_device_module_tracking").fetchall(), [("ram:system",)])
        self.runner.close()
        self.assertEqual(self.ledger.device_status("tiny-vulkan-operator", "ram:system")["groupAllocatorAccountedBytes"],
            self.torch.mps.driver_allocated_memory())

    def test_real_auto_compares_vulkan_without_duplicate_device_or_capacity(self):
        a, signs, states = self.values()
        owner = self.torch.nn.Module()  # Empty ownership facade, not a brain.
        owner._native_core_pager = types.SimpleNamespace(shared_resource_policy=self.policy, mutation_revision=0)
        try:
            actual = self.C.maybe_cooperative_projection(self.N.packed_forward_i8, a, signs, states, 9, 3, owner)
            self.assertTrue(self.torch.equal(actual, self.N.packed_forward_i8(a, signs, states, 9, 3, validate_reserved=False)))
            controller = self.policy._cooperative_projection_controller
            self.assertEqual(controller.last["eligibleDevices"], ["cpu", "mps"])
            self.assertEqual(len(self.manager.topology()["devices"]), 1)
            self.assertTrue(any(row.get("implementation") == "vulkan" for row in controller.last["candidates"]))
            self.assertFalse(controller.last["wholeBrainSpeedMeasured"])
        finally:
            if hasattr(self.policy, "_cooperative_projection_controller"):
                self.policy._cooperative_projection_controller.close()

    def test_fake_module_scope_cannot_open_the_installed_backend(self):
        a, signs, states = self.values()
        with patch.object(self.V.ctypes, "CDLL", side_effect=AssertionError("fake scope cannot map a library")):
            with self.assertRaises(self.R.NativeModuleResidencyUnavailable):
                self.V.maybe_vulkan_packed_i8(a, signs, states, 9, 3, cancelled=lambda: False, module_owner=object())

    def test_unknown_retirement_keeps_the_actual_session_and_original_promises(self):
        a, signs, states = self.values()
        self.runner.qualify(self.N.packed_forward_i8, ("owned-retirement-data",), lambda: False)
        self.runner._execution_mode = "vulkan"
        session = self.runner._vulkan_session
        # The real kernel completed. Only this fixture's retirement receipt is
        # intentionally unknown; no GPU is hung or driver failure fabricated.
        with patch.object(session, "retire", side_effect=self.V.VulkanUnavailable("synthetic unknown fence receipt")):
            with self.assertRaises(self.C.ProjectionRetirementPending):
                self.runner.execute(self.N.packed_forward_i8, a, signs, states, 9, 3, lambda: False)
        self.assertEqual(len(self.runner.pending), 1)
        window = self.runner.pending[0]
        self.assertFalse(window.closed)
        self.assertFalse(window.native.released)
        self.assertIs(window.vulkan_session, session)
        self.assertTrue(session.context.value)
        self.runner._retire()
        self.assertFalse(self.runner.pending)
        self.assertTrue(session.context.value)

    def test_insufficient_initialization_room_keeps_the_existing_route_unmodified(self):
        with patch.object(self.policy, "status", return_value={"ramAdmissionVerified": True,
                "ownerRamHeadroomBytes": 1024, "availableSafeRamBytes": 1024}), \
                patch.object(self.V.ctypes, "CDLL", side_effect=AssertionError("unadmitted initialization cannot map code")):
            self.assertEqual(self.R.prepare_native_module(self.runner, self.V.BUFFER_BYTES), (False, 0))
        self.assertIsNone(self.runner._vulkan_session)
        self.assertFalse(self.runner.pending)
        self.assertEqual(self.manager.settings, {"allocations": [{"deviceId": "mps:0", "enabled": True}]})


if __name__ == "__main__": unittest.main()
