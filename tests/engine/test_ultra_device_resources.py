"""Actual tiny MPS storage lifetimes with real policy/SQLite, never a model."""
from __future__ import annotations

import dis
import gc
import importlib
import inspect
import os
from pathlib import Path
import sys
import tempfile
import traceback
import types
import unittest
import weakref
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_device_resources_fixture"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
H = importlib.import_module(PACKAGE + ".ultra_host_resources")
D = importlib.import_module(PACKAGE + ".ultra_device_resources")
O = importlib.import_module(PACKAGE + ".offload")
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS device is unavailable")
class DeviceStorageCases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ultra-device-storage-")
        self.directory = Path(self.temp.name)
        self.environment = patch.dict(os.environ, {}, clear=True); self.environment.start()
        self.ledger = L.SharedResourceLedger(self.directory / "ledger.sqlite")
        self.policy = O.ResourcePolicy(self.directory, hardware_tier="ultra-workstation", execution_device="cpu",
            shared_resource_owner_id="brain-device", shared_ledger=self.ledger,
            device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": False,
                "autoIncreaseStorage": False, "storageDirectories": []})
        self.binding = H.UltraHostResources(self.policy)
        self.controller = self.binding.device_allocator()
        self.addCleanup(self.cleanup)
        status = self.policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            self.skipTest("actual host RAM admission cannot currently prove room for the tiny device fixture")
        self.ram_budget = status["systemRamBudgetBytes"]

    def cleanup(self):
        gc.collect()
        torch.mps.synchronize()
        self.controller.retry_cleanup()
        self.controller.close()
        self.environment.stop(); self.temp.cleanup()

    def main_grant(self):
        self.policy.shared_ledger.register_owner("brain-device", 0, self.ram_budget)
        with self.ledger._transaction() as db:
            db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER NOT NULL,maximum INTEGER NOT NULL,minimum INTEGER NOT NULL,demand INTEGER NOT NULL,mode TEXT NOT NULL,epoch INTEGER NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL)")
            db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)",
                ("brain-device", self.ram_budget, self.ram_budget, 0, 1, "manual", 1, os.getpid(), "main-device-fixture"))
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("brain-device", "mps:0", "mps", "ram:system", 128 * 1024 * 1024, 1, 1,
                    os.getpid(), "main-device-fixture", "a" * 64))

    def test_without_main_grant_no_device_allocation_or_second_ram_allowance_is_created(self):
        original = torch.empty
        def empty(*args, **kwargs):
            self.assertNotEqual(str(kwargs.get("device")), "mps")
            return original(*args, **kwargs)
        with patch.object(torch, "empty", empty), self.assertRaises(O.NeuralStateResourcePause):
            self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="missing grant")
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)
        self.assertEqual(self.controller.status()["retainedStorageLifetimes"], 0)

    def test_failed_second_fresh_mps_observation_cannot_publish_discovery_counters(self):
        self.main_grant()
        grant = self.ledger.device_grant("brain-device", "mps")
        host = self.policy.status(fresh_memory_sample=True)
        group = grant["memory_group_id"]
        self.controller.manager.topology()

        def observe():
            return self.controller._observation("mps", host, grant, grant)

        def recorded():
            with self.ledger._transaction() as db:
                return db.execute("SELECT bytes, observed_ns FROM ultra_device_samples WHERE pid=? AND session=? AND memory_group_id=?",
                    (self.ledger.pid, self.ledger.session, group)).fetchone()

        self.ledger.record_device_sample(group, observe=observe)
        before = recorded()
        native, probes = torch.mps.current_allocated_memory, []

        def counter():
            probes.append(len(probes) + 1)
            if len(probes) == 2:
                raise RuntimeError("second fresh Metal counter failed")
            return native()

        with patch.object(torch.mps, "current_allocated_memory", counter), self.assertRaises(L.SharedQuotaPause):
            self.ledger.record_device_sample(group, observe=observe)
        self.assertEqual(probes, [1, 2])
        self.assertEqual(recorded(), before)
        used = self.ledger.record_device_sample(group, observe=observe)
        self.assertGreater(recorded()[1], before[1])
        self.assertEqual(recorded()[0], used)

    def test_unknown_final_mps_sample_never_installs_the_physical_cap(self):
        self.main_grant()
        self.controller.manager.topology()
        apply_limit = self.controller._apply_limit
        set_limit = torch.mps.set_per_process_memory_fraction
        final_samples, attempted_limits = [], []

        def refuse_counter():
            final_samples.append(True)
            raise RuntimeError("inert final MPS counter refusal")

        def last_limit(*args, **kwargs):
            # Earlier allocation observations are real. Only the last sample
            # at the physical allocator setter boundary becomes unavailable.
            with patch.object(torch.mps, "current_allocated_memory", refuse_counter):
                return apply_limit(*args, **kwargs)

        def count_setter(fraction):
            attempted_limits.append(fraction)
            return set_limit(fraction)

        with (
            patch.object(self.controller, "_apply_limit", last_limit),
            patch.object(torch.mps, "set_per_process_memory_fraction", count_setter),
            self.assertRaisesRegex(O.NeuralStateResourcePause, "final limit boundary") as caught,
        ):
            self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="final-cap test")
        self.assertEqual(final_samples, [True])
        self.assertEqual(attempted_limits, [])
        self.assertIs(caught.exception.status.get("allocatorLimitApplied"), False)
        with self.ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ultra_device_leases").fetchone()[0], 0)

    def test_actual_mps_storage_and_views_hold_same_existing_ram_lease_until_storage_expires(self):
        self.main_grant()
        value = self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="actual MPS tiny activity", zero=True)
        self.assertEqual(value.device.type, "mps"); self.assertEqual(value.cpu().tolist(), [[0., 0.], [0., 0.]])
        self.assertGreaterEqual(self.ledger.status()["ramEscrowBytes"], 16)
        self.assertEqual(self.ledger.device_status("brain-device", "ram:system")["ownerDeviceBytes"], 16)
        alias = value[:, 0]
        del value; gc.collect(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 16)
        self.assertGreaterEqual(self.ledger.status()["ramEscrowBytes"], 16)
        with self.assertRaises(D.UltraDeviceCustodyError): self.controller.close()
        del alias; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedStorageLifetimes"], 0)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.controller.status()["retainedUnifiedAllocatorRamBytes"])
        self.controller.close()
        transferred = sum(item["retainedRamBytes"] for item in self.controller.status()["processRuntimeTransfers"])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], transferred)

    @unittest.skipUnless(D._STORAGE_HINTS_SUPPORTED, "reviewed storage-hint Python runtime is unavailable")
    def test_storage_hint_revalidates_live_lease_and_never_adopts_a_foreign_storage(self):
        self.main_grant()
        owner = self.controller
        neighbors = [owner.empty((1,), dtype=torch.int64, device="mps", purpose="live lookup neighbors") for _ in range(64)]
        value, second = owner._allocate_outputs((16, 16), "mps", "actual owned two-output lookup",
            lambda device: (torch.empty(2, dtype=torch.int64, device=device), torch.empty(2, dtype=torch.int64, device=device)))
        view = value[1:]
        identity = value.untyped_storage()._cdata
        with owner.read_fence((value, view)) as pins:
            self.assertEqual(len(pins), 1)
            self.assertTrue(owner.owns_storage(view))
            self.assertTrue(owner.storage_frozen(value))
        del pins
        self.assertFalse(owner.storage_frozen(view))
        token = owner._storage_hints[identity]
        self.assertIs(type(owner._leases[token]), D._DeviceBatchLease)
        # A stale/wrong hint cannot claim an unrelated exact Tensor, even
        # when the cached token still names a live device allocation.
        foreign = torch.empty(2, dtype=torch.int64, device="mps")
        foreign_id = foreign.untyped_storage()._cdata
        owner._storage_hints[foreign_id] = token
        self.assertFalse(owner.owns_storage(foreign))
        with self.assertRaisesRegex(ValueError, "foreign/unowned"):
            with owner.read_fence((foreign,)): pass

        previous = owner._storage_hints.copy()
        from torch.overrides import TorchFunctionMode

        class ReadSurface(TorchFunctionMode):
            def __init__(self): self.calls = []

            def __torch_function__(self, func, types, args=(), kwargs=None):
                self.calls.append(func)
                return func(*args, **(kwargs or {}))

        warm, literal = ReadSurface(), ReadSurface()
        with warm: self.assertTrue(owner.owns_storage(view))
        profile = sys.getprofile()
        def sensitive_profile(_frame, event, function):
            if event == "c_call" and function in (sys.gettrace, sys.getprofile):
                raise InterruptedError("introduced observer query in MPS ownership lookup")
        try:
            sys.setprofile(sensitive_profile)
            with literal: self.assertTrue(owner.owns_storage(view))
            self.assertTrue(owner.owns_storage(neighbors[0]))
            self.assertEqual(owner._storage_hints, previous)
        finally: sys.setprofile(profile)
        self.assertEqual(warm.calls, literal.calls)

        del value, view, second
        gc.collect(); torch.mps.synchronize(); owner.retry_cleanup()
        self.assertNotIn(token, owner._leases)
        self.assertFalse(owner.owns_storage(foreign))
        self.assertEqual(owner.status()["retainedLogicalBytes"], 64 * 8)
        del foreign, neighbors

    def test_autograd_saved_activity_retains_device_charge_without_retaining_a_tensor_in_the_lease(self):
        self.main_grant()
        value = self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="actual graph-pinned activity", zero=True)
        value.requires_grad_(True)
        output = (value * value).sum()
        del value; gc.collect(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 16)
        output.backward(); del output; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 0)

    def test_failed_actual_device_factory_releases_only_unallocated_promises_and_never_falls_back(self):
        self.main_grant()
        original, requested = torch.empty, []
        def empty(*args, **kwargs):
            if str(kwargs.get("device")) == "mps":
                requested.append(True); raise RuntimeError("fixture refused actual MPS allocation")
            return original(*args, **kwargs)
        with patch.object(torch, "empty", empty), self.assertRaisesRegex(RuntimeError, "actual MPS allocation"):
            self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="failed device allocation")
        self.assertEqual(requested, [True])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.controller.status()["retainedUnifiedAllocatorRamBytes"])
        self.assertEqual(self.ledger.device_status("brain-device", "ram:system")["ownerDeviceBytes"], 0)

    def test_failed_device_lease_constructor_leaves_next_real_mps_allocation_available(self):
        self.main_grant()
        failure = MemoryError("fixture cannot allocate the device lease owner")
        with patch.object(L.SharedDeviceAllocationLease, "__init__", side_effect=failure), \
                patch.object(torch, "empty", side_effect=AssertionError("allocator ran without lease")), \
                self.assertRaises(MemoryError) as caught:
            self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="lease constructor refusal")
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.ledger.device_status("brain-device", "ram:system")["ownerDeviceBytes"], 0)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.controller.status()["retainedUnifiedAllocatorRamBytes"])

        value = self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="next device allocation", zero=True)
        self.assertEqual(value.cpu().tolist(), [[0., 0.], [0., 0.]])
        del value; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.ledger.device_status("brain-device", "ram:system")["ownerDeviceBytes"], 0)

    def test_failed_device_storage_holder_construction_leaves_no_unowned_mps_charge(self):
        self.main_grant()
        def allocate_one():
            return self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="single lease owner refusal")

        def allocate_pair():
            return self.controller._allocate_outputs((4, 4), "mps", "batch lease owner refusal",
                lambda device: (torch.zeros(1, device=device), torch.zeros(1, device=device)))

        for holder, allocate in ((D._DeviceLease, allocate_one), (D._DeviceBatchLease, allocate_pair)):
            with self.subTest(holder=holder.__name__):
                failure = MemoryError("fixture cannot allocate the device storage holder")
                with patch.object(holder, "__init__", side_effect=failure), \
                        self.assertRaises(MemoryError) as caught:
                    allocate()
                self.assertIs(caught.exception, failure)
                with self.ledger._transaction() as db:
                    tokens = db.execute("SELECT token FROM ultra_device_leases").fetchall()
                for (token,) in tokens:
                    self.ledger.release_device(token)
                self.assertEqual(tokens, [])
                self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.controller.status()["retainedUnifiedAllocatorRamBytes"])

        pair = allocate_pair()
        self.assertEqual(tuple(value.cpu().item() for value in pair), (0., 0.))
        del pair; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.ledger.device_status("brain-device", "ram:system")["ownerDeviceBytes"], 0)

    def test_command_entry_stop_retires_the_original_unpublished_reservation(self):
        self.main_grant()
        with self.controller.command_window("mps", purpose="record actual allocator floor"):
            pass
        floor = self.ledger.status()["ramEscrowBytes"]
        release = self.ledger.release_device
        prior_window = object()
        context_token = D._COMMAND_WINDOW.set(prior_window)
        self.addCleanup(D._COMMAND_WINDOW.reset, context_token)
        for site, release_mode in (("before", None), ("token", "refused"), ("after", "lost")):
            with self.subTest(site=site, release_mode=release_mode):
                window = self.controller.command_window("mps", purpose="unpublished held command")
                entry = type(window).__enter__
                if site == "token":
                    position = next(ins.offset for ins in dis.get_instructions(entry)
                        if ins.opname == "STORE_ATTR" and ins.argval == "_token")
                else:
                    lines, start = inspect.getsourcelines(entry)
                    prefix = "self._token = _COMMAND_WINDOW.set(" if site == "before" else "return self"
                    position = next(start + index for index, line in enumerate(lines) if line.strip().startswith(prefix))
                stop, refused = InterruptedError("original command delivery Stop"), OSError("command release ACK failed")
                tokens, attempts = [], []
                previous = sys.gettrace()

                def trace(frame, event, arg):
                    if frame.f_code is not entry.__code__: return None
                    if site == "token" and event == "call": frame.f_trace_opcodes = True
                    if ((site == "token" and event == "opcode" and frame.f_lasti == position)
                            or (site != "token" and event == "line" and frame.f_lineno == position)):
                        tokens.append(window.lease.native.token)
                        raise stop
                    return trace

                def retire(token, **options):
                    if tokens and token == tokens[0]:
                        attempts.append(token)
                        self.assertFalse(window.active)
                        self.assertIs(D._COMMAND_WINDOW.get(), prior_window)
                        if len(attempts) == 1 and release_mode is not None:
                            if release_mode == "lost": release(token, **options)
                            raise refused
                    return release(token, **options)

                try:
                    with patch.object(self.ledger, "release_device", retire):
                        try:
                            sys.settrace(trace)
                            with self.assertRaises(InterruptedError) as caught:
                                with window: self.fail("unpublished command must not run")
                        finally:
                            sys.settrace(previous)
                        self.assertIs(caught.exception, stop)
                        self.assertEqual(len(tokens), 1)
                        self.assertEqual(attempts, tokens)
                        self.assertFalse(self.controller._busy)
                        self.assertIsNone(window._token)
                        self.assertIsNone(window.thread)
                        self.assertIs(D._COMMAND_WINDOW.get(), prior_window)
                        if release_mode is not None:
                            self.assertIs(stop.cleanup_error, refused)
                            self.assertIs(stop.device_reservation_retirement_owner, self.controller)
                            self.assertFalse(hasattr(stop, "retirement_owner"))
                            self.assertIs(self.controller._leases[tokens[0]], window.lease)
                            self.controller.retry_cleanup()
                            self.assertEqual(attempts, tokens * 2)
                    with self.ledger._transaction() as db:
                        self.assertEqual(db.execute("SELECT token FROM ultra_device_leases").fetchall(), [])
                    self.assertEqual(self.ledger.status()["ramEscrowBytes"], floor)
                    with self.controller.command_window("mps", purpose="next original command"):
                        pass
                finally:
                    # Retire only the fixture's original failed window even
                    # if assertions detect a regression before normal cleanup.
                    if D._COMMAND_WINDOW.get() is window:
                        if window._token is None: D._COMMAND_WINDOW.set(prior_window)
                        else: D._COMMAND_WINDOW.reset(window._token)
                    self.controller._busy = False
                    self.controller.retry_cleanup()
                    stop.__traceback__ = refused.__traceback__ = None

    def test_command_exit_stop_after_context_reset_keeps_prior_body_stop_and_exact_retry(self):
        self.main_grant()
        with self.controller.command_window("mps", purpose="record actual exit allocator floor"):
            pass
        floor = self.ledger.status()["ramEscrowBytes"]
        window = self.controller.command_window("mps", purpose="original held exit command")
        entry = type(window).__exit__
        position = next(op.offset for op in dis.get_instructions(entry)
            if op.opname == "STORE_ATTR" and op.argval == "_token")
        original, interrupted = InterruptedError("original command body Stop"), InterruptedError("Stop clearing context token")
        refused = OSError("exit device release ACK lost")
        release, previous = self.ledger.release_device, sys.gettrace()
        attempts, cuts = [], []

        def trace(frame, event, _arg):
            if frame.f_code is not entry.__code__: return None
            if event == "call": frame.f_trace_opcodes = True
            if event == "opcode" and frame.f_lasti == position:
                cuts.append(D._COMMAND_WINDOW.get())
                raise interrupted
            return trace

        def retire(token, **options):
            if token != window.lease.native.token: return release(token, **options)
            attempts.append(token)
            self.assertIsNone(self.controller.current_command_window())
            release(token, **options)
            if len(attempts) == 1: raise refused

        try:
            with patch.object(self.ledger, "release_device", retire):
                try:
                    with self.assertRaises(InterruptedError) as caught:
                        with window:
                            sys.settrace(trace)
                            raise original
                finally:
                    sys.settrace(previous)
                self.assertIs(caught.exception, original)
                self.assertEqual(cuts, [None])
                self.assertFalse(window.active)
                self.assertFalse(self.controller._busy)
                self.assertIsNone(window._token)
                self.assertIsNone(window.thread)
                self.assertIs(original.cleanup_error, refused)
                self.assertIs(original.device_reservation_retirement_owner, self.controller)
                self.assertFalse(hasattr(original, "retirement_owner"))
                token = window.lease.native.token
                self.assertEqual(attempts, [token])
                self.assertIs(self.controller._leases[token], window.lease)
                self.controller.retry_cleanup()
                self.assertEqual(attempts, [token, token])
            with self.ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT token FROM ultra_device_leases").fetchall(), [])
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], floor)
            with self.controller.command_window("mps", purpose="next original command after Stop"):
                pass
        finally:
            # Recover only this fixture's own held window if the unfixed
            # path leaves the lock and lease after consuming its token.
            if window.active:
                if D._COMMAND_WINDOW.get() is window: D._COMMAND_WINDOW.reset(window._token)
                window.lease.release()
                self.controller._leases.pop(window.lease.native.token, None)
                self.controller._busy = False
                self.controller._lock.release()
            self.controller.retry_cleanup()
            original.__traceback__ = interrupted.__traceback__ = refused.__traceback__ = None

    def test_stop_after_native_reservation_commit_keeps_exact_owner_until_cleanup(self):
        self.main_grant()
        native_code = L.SharedResourceLedger.reserve_device_allocation.__code__
        stop, issued = InterruptedError("Stop at native allocation return"), []
        previous = sys.gettrace()
        def trace(frame, event, value):
            if event == "return" and frame.f_code is native_code and type(value) is L.SharedDeviceAllocationLease:
                issued.append(value)
                sys.settrace(None)
                raise stop
            return trace

        try:
            sys.settrace(trace)
            with self.assertRaises(InterruptedError) as caught:
                self.controller.empty((2,), dtype=torch.float32, device="mps", purpose="native reservation return Stop")
        finally:
            sys.settrace(previous)
        self.assertIs(caught.exception, stop)
        actual, = issued
        try:
            holder = self.controller._leases.get(actual.token)
            self.assertIsNotNone(holder)
            self.assertIs(stop.device_reservation_retirement_owner, self.controller)
            self.assertFalse(hasattr(stop, "retirement_owner"))  # A caller must not close the graph's shared allocator.
            self.assertIs(holder.native, actual)
            self.assertIsNone(holder.weak)
            self.assertFalse(holder.read_envelope_held)
            self.assertEqual(self.ledger.device_status("brain-device", "ram:system")["ownerDeviceBytes"], 8)
            if holder.ram is not None:
                with self.ledger._transaction() as db:
                    self.assertIsNotNone(db.execute("SELECT 1 FROM leases WHERE token=?", (holder.ram._lease.token,)).fetchone())
        finally:
            if actual.token not in self.controller._leases:
                actual.release()
        original = self.ledger.release_device
        lost = OSError("device retirement acknowledgement was lost")
        def release(token, **options):
            original(token, **options)
            if token == actual.token:
                raise lost

        with patch.object(self.ledger, "release_device", release), \
                self.assertRaises(D.UltraDeviceCustodyError) as cleanup:
            self.controller.retry_cleanup()
        self.assertIs(cleanup.exception.operation_error, lost)
        self.assertIs(self.controller._leases[actual.token], holder)
        self.controller.retry_cleanup()
        self.assertTrue(actual.released)
        self.assertNotIn(actual.token, self.controller._leases)
        self.assertEqual(self.ledger.device_status("brain-device", "ram:system")["ownerDeviceBytes"], 0)
        value = self.controller.empty((2,), dtype=torch.float32, device="mps", purpose="after native reservation Stop", zero=True)
        self.assertEqual(value.cpu().tolist(), [0., 0.])
        del value; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()

    def test_pause_after_native_reservation_commit_does_not_reclaim_and_retry(self):
        self.main_grant()
        original = self.ledger.reserve_device_allocation
        pause, issued = O.NeuralStateResourcePause("actual return paused", {}), []
        def interrupted(*args, **kwargs):
            issued.append(original(*args, **kwargs))
            raise pause

        with patch.object(self.ledger, "reserve_device_allocation", interrupted), \
                patch.object(self.controller, "_reclaim_packed_tiles", side_effect=AssertionError("retried committed allocation")), \
                self.assertRaises(O.NeuralStateResourcePause) as caught:
            self.controller.empty((2,), dtype=torch.float32, device="mps", purpose="native reservation return pause")
        self.assertIs(caught.exception, pause)
        self.assertFalse(hasattr(pause, "retirement_owner"))
        actual, = issued
        try:
            self.assertIs(self.controller._leases[actual.token].native, actual)
        finally:
            if actual.token not in self.controller._leases:
                actual.release()
        self.controller.retry_cleanup()
        self.assertTrue(actual.released)

    def test_lost_binding_ack_retains_real_storage_and_typed_cleanup_custody(self):
        self.main_grant()
        original = self.ledger.bind_device
        def bind(token, **options):
            original(token, **options)
            raise OSError("fixture lost actual device binding acknowledgement")
        with patch.object(self.ledger, "bind_device", bind), self.assertRaises(D.UltraDeviceCustodyError) as raised:
            self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="lost binding")
        error = raised.exception
        self.assertIs(error.retirement_owner, self.controller)
        self.assertIsInstance(error.operation_error, OSError)
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 16)
        self.assertGreaterEqual(self.ledger.status()["ramEscrowBytes"], 16)
        traceback.clear_frames(error.__traceback__)
        traceback.clear_frames(error.operation_error.__traceback__)
        error.__traceback__ = error.operation_error.__traceback__ = None
        error.__cause__ = error.__context__ = None
        gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 0)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.controller.status()["retainedUnifiedAllocatorRamBytes"])

    def _check_existing_allocator_cache_publication(self, *, appended):
        self.main_grant()
        refusal = MemoryError("existing allocator cache record publication refused")
        native_reserve = self.policy.reserve_ram
        issued = []

        class FailFirstAppend(list):
            failed = False

            def append(self, item):
                if not self.failed:
                    self.failed = True
                    if appended: super().append(item)
                    raise refusal
                return super().append(item)

        def pending_ram():
            with self.ledger._transaction() as db:
                return dict(db.execute("SELECT token, bytes FROM leases WHERE kind='ram' AND state='pending'"))

        def reserve(size, operation):
            result = native_reserve(size, operation)
            if operation == "Ultra existing unified allocator pool custody": issued.append((size, result))
            return result

        before = pending_ram()
        # A tiny already-live allocation exercises measured process allocator
        # custody. The counters, Main grant and SQL issue/shrink are all real.
        resident = torch.zeros((16,), dtype=torch.uint8, device="mps")
        torch.mps.synchronize()
        records = self.controller._cache_ram = FailFirstAppend(self.controller._cache_ram)
        try:
            with patch.object(self.policy, "reserve_ram", side_effect=reserve):
                with self.assertRaises(MemoryError) as failed:
                    self.controller.empty((1,), dtype=torch.uint8, device="mps", purpose="first owned native byte")
                self.assertIs(failed.exception, refusal)
                self.assertTrue(records.failed)
                outstanding = pending_ram()
                counted = self.controller.status()["retainedUnifiedAllocatorRamBytes"]
                self.controller.retry_cleanup()
            self.assertEqual(len(issued), 1, "one already resident pool must not be charged twice")
            (size, lease), = issued
            self.assertGreater(size, 0)
            self.assertEqual(outstanding, {**before, lease._lease.token: size})
            self.assertEqual(pending_ram(), outstanding)
            self.assertEqual(counted, size)
            self.assertEqual(self.controller.status()["retainedUnifiedAllocatorRamBytes"], size)
            record, = records
            self.assertIs(record["lease"], lease)
            self.assertEqual(resident.cpu().tolist(), [0] * 16)
        finally:
            resident = None
            refusal.__traceback__ = None
            gc.collect(); torch.mps.synchronize(); torch.mps.empty_cache()
            self.controller.retry_cleanup()
            remaining = pending_ram()
            floor = {record["lease"]._lease.token: record["size"] for record in records}
            # On a regression, clean only captured stray fixture tokens after
            # the raw allocation has died, without masking the first failure.
            for _, lease in issued:
                if lease._lease.token in remaining and lease._lease.token not in floor: lease.release()
            self.controller._cache_ram = list(records)
        # Real Metal can retain a nonzero driver floor. Only its exact tracked
        # tokens may remain; don't assume the whole driver pool becomes zero.
        self.assertEqual(remaining, {**before, **floor})
        with self.ledger._transaction() as db:
            sampled, = db.execute("SELECT bytes FROM ultra_device_samples WHERE pid=? AND session=? AND memory_group_id=?",
                (self.ledger.pid, self.ledger.session, "ram:system")).fetchone()
        self.assertEqual(sum(floor.values()), sampled)

    def test_existing_allocator_cache_append_refusal_keeps_original_ram_custody(self):
        self._check_existing_allocator_cache_publication(appended=False)

    def test_existing_allocator_cache_append_lost_ack_does_not_duplicate_record(self):
        self._check_existing_allocator_cache_publication(appended=True)

    def _check_allocated_pool_ram_handoff(self, *, appended):
        self.main_grant()
        torch.mps.synchronize(); torch.mps.empty_cache()
        refusal = MemoryError("actual allocator RAM handoff publication refused")
        native_shrink, native_release = self.ledger.shrink_pending_ram, self.ledger.release
        shrinks, releases, failed = [], [], []
        wrapped = None

        class FailPositiveHandOff(list):
            def append(self, record):
                if shrinks and record["lease"]._lease.token == shrinks[0][0] and not failed:
                    failed.append(record)
                    if appended: super().append(record)
                    raise refusal
                return super().append(record)

        def pending_ram():
            with self.ledger._transaction() as db:
                return dict(db.execute("SELECT token, bytes FROM leases WHERE kind='ram' AND state='pending'"))

        def shrink(token, size):
            if size > 0 or shrinks and token == shrinks[0][0]: shrinks.append((token, size))
            return native_shrink(token, size)

        def release(token):
            if shrinks and token == shrinks[0][0]: releases.append(token)
            return native_release(token)

        before = pending_ram()
        records = self.controller._cache_ram = FailPositiveHandOff(self.controller._cache_ram)
        try:
            with patch.object(self.ledger, "shrink_pending_ram", shrink), patch.object(self.ledger, "release", release):
                try:
                    self.controller.empty((2 * 1024 * 1024,), dtype=torch.uint8, device="mps",
                        purpose="owned raw Tensor allocator growth")
                except D.UltraDeviceCustodyError as error:
                    wrapped = error
                else: self.fail("positive allocator growth did not reach the tested handoff")
                self.assertIs(wrapped.operation_error, refusal)
                self.assertIs(wrapped.retirement_owner, self.controller)
                token, size = shrinks[0]
                self.assertGreater(size, 0)
                self.assertEqual(pending_ram()[token], size)
                holder, = self.controller._leases.values()
                # Preserve the unpublished real Tensor through the original
                # traceback, so retry cannot settle by treating it as retired.
                self.assertFalse(holder.expired())
                self.controller.retry_cleanup()
                self.assertEqual(pending_ram().get(token), size)
                self.assertEqual(shrinks, [(token, size)])
                self.assertEqual(releases, [])
                record, = [entry for entry in records if entry["lease"]._lease.token == token]
                self.assertIs(record, failed[0])
                self.assertIsNone(holder.ram)
                self.assertNotIn("source", record)
        finally:
            for error in (wrapped, refusal):
                if error is not None:
                    if error.__traceback__ is not None: traceback.clear_frames(error.__traceback__)
                    error.__traceback__ = error.__cause__ = error.__context__ = None
            remaining = pending_ram()
            # A stock regression can retain a record for a row it deleted.
            # Remove only that test-fixture artifact before real retirement.
            self.controller._cache_ram = [entry for entry in records if entry["lease"]._lease.token in remaining]
            gc.collect(); torch.mps.synchronize(); torch.mps.empty_cache()
            self.controller.retry_cleanup()
        floor = {entry["lease"]._lease.token: entry["size"] for entry in self.controller._cache_ram}
        self.assertEqual(pending_ram(), {**before, **floor})
        with self.ledger._transaction() as db:
            sampled, = db.execute("SELECT bytes FROM ultra_device_samples WHERE pid=? AND session=? AND memory_group_id=?",
                (self.ledger.pid, self.ledger.session, "ram:system")).fetchone()
        self.assertEqual(sum(floor.values()), sampled)

    def test_allocated_pool_ram_refused_append_reuses_the_original_shrunken_loan(self):
        self._check_allocated_pool_ram_handoff(appended=False)

    def test_allocated_pool_ram_lost_append_ack_never_releases_a_live_cache_row(self):
        self._check_allocated_pool_ram_handoff(appended=True)

    def _check_allocated_pool_ram_shrink_receipt(self, *, committed, expire):
        self.main_grant()
        torch.mps.synchronize(); torch.mps.empty_cache()
        fault = InterruptedError("actual allocator RAM shrink acknowledgement was lost")
        original = self.ledger.shrink_pending_ram
        attempts = []
        issued = retry_error = fresh_storage = None
        completed = False

        def pending():
            with self.ledger._transaction() as db:
                return dict(db.execute("SELECT token,bytes FROM leases WHERE kind='ram' AND state='pending'"))

        def forget(error):
            if error is not None:
                if error.__traceback__ is not None: traceback.clear_frames(error.__traceback__)
                error.__traceback__ = error.__cause__ = error.__context__ = None

        def shrink(token, size):
            if not attempts and size > 0:
                attempts.append((token, size))
                if committed: original(token, size)
                raise fault
            attempts.append((token, size))
            return original(token, size)

        def records():
            return {record["lease"]._lease.token: record["size"] for record in self.controller._cache_ram}

        try:
            with patch.object(self.ledger, "shrink_pending_ram", shrink):
                try:
                    self.controller.empty((2048,), dtype=torch.uint8, device="mps",
                        purpose="bounded exact raw positive allocator growth")
                except D.UltraDeviceCustodyError as error:
                    issued = error
                else: self.fail("raw storage did not reach the positive RAM shrink")
                self.assertIs(issued.operation_error, fault)
                self.assertIs(issued.retirement_owner, self.controller)
                holder, = self.controller._leases.values()
                self.assertFalse(holder.expired())
                token, target = attempts[0]
                self.assertLess(target, holder.ram_size)
                self.assertEqual(pending()[token], target if committed else holder.ram_size)
                old_cache = sum(records().values())
                if expire:
                    forget(issued); forget(fault); issued = None
                    gc.collect(); torch.mps.synchronize()
                    self.assertTrue(holder.expired())
                # Cross the real Metal small-vs-large allocator pool boundary
                # while leaving the fixture's original RAM receipt untouched.
                fresh_storage = torch.empty((2 * 1024 * 1024,), dtype=torch.uint8, device="mps")
                torch.mps.synchronize()
                physical = max(torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory())
                self.assertGreater(physical, old_cache + target)
                try:
                    self.controller.retry_cleanup()
                    completed = True
                except D.UltraDeviceCustodyError as error:
                    retry_error = error
                    raise
                self.assertIsNone(holder.ram)
                self.assertEqual(pending(), records())
                self.assertEqual(sum(records().values()), physical)
                self.assertEqual(pending()[token], target if committed else physical - old_cache)
                self.assertEqual([size for key, size in attempts if key == token],
                    [target] if committed else [target, physical - old_cache])
        finally:
            fresh_storage = None
            for error in (issued, retry_error, fault): forget(error)
            gc.collect(); torch.mps.synchronize(); torch.mps.empty_cache()
            if not completed and "mps" in self.controller._known_grants:
                # A stock failure has removed the device row with its last
                # stale observation. Restore only the fixture observation
                # so the error above is not masked by test cleanup.
                grant = self.controller._known_grants["mps"]
                self.controller._observation("mps", self.controller._host_status["mps"], grant, grant, retirement=True)
            self.controller.retry_cleanup()
        self.assertEqual(pending(), records())
        with self.ledger._transaction() as db:
            sampled, = db.execute("SELECT bytes FROM ultra_device_samples WHERE pid=? AND session=? AND memory_group_id=?",
                (self.ledger.pid, self.ledger.session, "ram:system")).fetchone()
        self.assertEqual(sum(records().values()), sampled)

    def test_allocated_pool_ram_committed_shrink_receipt_does_not_try_to_grow_existing_loan(self):
        self._check_allocated_pool_ram_shrink_receipt(committed=True, expire=True)

    def test_allocated_pool_ram_refused_shrink_resamples_live_storage_before_retry(self):
        self._check_allocated_pool_ram_shrink_receipt(committed=False, expire=False)

    def test_unused_ram_release_lost_ack_retries_the_same_retirement_without_shrinking_again(self):
        self.main_grant()
        warm = self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="warm actual allocator pool")
        del warm; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        original_shrink, original_release = self.ledger.shrink_pending_ram, self.ledger.release
        zeroed, released = [], []
        lost = OSError("actual zero-growth RAM release acknowledgement lost")
        retry_lost = OSError("second acknowledgement of the same RAM release lost")

        def shrink(token, size):
            original_shrink(token, size)
            if size == 0: zeroed.append(token)

        def release(token):
            original_release(token)
            if token in zeroed:
                released.append(token)
                if len(released) == 1: raise lost
                if len(released) == 2: raise retry_lost

        with patch.object(self.ledger, "shrink_pending_ram", shrink), patch.object(self.ledger, "release", release):
            with self.assertRaises(D.UltraDeviceCustodyError) as caught:
                self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="zero growth ack control")
            self.assertIs(caught.exception.operation_error, lost)
            self.assertIs(caught.exception.retirement_owner, self.controller)
            self.assertEqual(zeroed, released)
            original_token, = zeroed
            with self.ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (original_token,)).fetchone())
            with self.assertRaises(D.UltraDeviceCustodyError) as retry:
                self.controller.retry_cleanup()
            self.assertIs(retry.exception.operation_error, retry_lost)
            self.assertEqual(zeroed, [original_token])
            self.controller.retry_cleanup()
            self.assertEqual(zeroed, [original_token])
            self.assertEqual(released, [original_token] * 3)
        for error in (caught.exception, lost, retry.exception, retry_lost):
            traceback.clear_frames(error.__traceback__)
            error.__traceback__ = error.__cause__ = error.__context__ = None
        gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 0)

    def test_unused_ram_shrink_lost_ack_cannot_be_reinterpreted_as_growth_on_retry(self):
        self.main_grant()
        warm = self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="actual warm zero-growth control")
        del warm; gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        original = self.ledger.shrink_pending_ram
        updates = []
        stop = InterruptedError("actual zero-growth shrink stopped after commit")

        def shrink(token, size):
            updates.append((token, size))
            original(token, size)
            if len(updates) == 1: raise stop

        with patch.object(self.ledger, "shrink_pending_ram", shrink):
            with self.assertRaises(D.UltraDeviceCustodyError) as caught:
                self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="shrink acknowledgement control")
            self.assertIs(caught.exception.operation_error, stop)
            transaction, = updates
            self.assertEqual(transaction[1], 0)
            # A later paid pool observation is not permission to grow the
            # original zero-disposition token, even with its ACK uncertain.
            observation = self.controller._observations["mps"]
            self.controller._observations["mps"] = {**observation,
                "allocatedBytes": self.controller._cache_bytes("mps") + 4096}
            self.controller.retry_cleanup()
            self.assertEqual(updates, [transaction, transaction])
        for error in (caught.exception, stop):
            traceback.clear_frames(error.__traceback__)
            error.__traceback__ = error.__cause__ = error.__context__ = None
        gc.collect(); torch.mps.synchronize(); self.controller.retry_cleanup()
        self.assertEqual(self.controller.status()["retainedLogicalBytes"], 0)

    def test_runtime_custody_has_no_policy_graph_and_same_owner_reload_does_not_duplicate_it(self):
        self.main_grant()
        value = self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="runtime transfer", zero=True)
        del value; gc.collect(); self.controller.close()
        retained = self.ledger.status()["ramEscrowBytes"]
        self.assertEqual(retained, sum(item["retainedRamBytes"] for item in self.controller.status()["processRuntimeTransfers"]))
        prior_policy = weakref.ref(self.policy)
        self.binding = None; self.controller = None; self.policy = None
        gc.collect()
        self.assertIsNone(prior_policy())
        self.policy = O.ResourcePolicy(self.directory, hardware_tier="ultra-workstation",
            shared_resource_owner_id="brain-device", shared_ledger=self.ledger,
            device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": False,
                "autoIncreaseStorage": False, "storageDirectories": []})
        self.binding = H.UltraHostResources(self.policy)
        self.controller = self.binding.device_allocator()
        value = self.controller.empty((2, 2), dtype=torch.float32, device="mps", purpose="reloaded runtime transfer", zero=True)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], torch.mps.driver_allocated_memory())
        del value; gc.collect(); self.controller.close()
        # The driver can return a different number of pages after each
        # empty_cache. Compare to the actual final observation, not the old one.
        with self.ledger._transaction() as db:
            measured, = db.execute("SELECT bytes FROM ultra_device_samples WHERE pid=? AND session=? AND memory_group_id=?",
                (self.ledger.pid, self.ledger.session, "ram:system")).fetchone()
        transferred = sum(item["retainedRamBytes"] for item in self.controller.status()["processRuntimeTransfers"])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], measured)
        self.assertEqual(transferred, measured)


if __name__ == "__main__": unittest.main()
