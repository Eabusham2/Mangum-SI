"""Real SQLite/main-grant device escrow; no model or accelerator allocation."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2] / "engine/omni_core/shared_resource_ledger.py"
SPEC = importlib.util.spec_from_file_location("ultra_device_atomic_ledger_fixture", SOURCE)
L = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(L)


class DeviceLedgerCases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ultra-device-ledger-")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "ledger.sqlite"
        self.ledger = L.SharedResourceLedger(self.path, process_alive=lambda _pid: True)
        self.ledger.register_owner("brain-a", 0, 1000)
        self.ledger.register_owner("brain-b", 0, 1000)
        self.leases = []
        self.addCleanup(lambda: [lease.release() for lease in self.leases])

    def main_grant(self, owner="brain-a", *, ceiling=100, group="cuda:actual-uuid", execution="cuda:0", epoch=1):
        # Deliberately a main-process fixture, not a production worker grant API.
        with self.ledger._transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER NOT NULL,maximum INTEGER NOT NULL,minimum INTEGER NOT NULL,demand INTEGER NOT NULL,mode TEXT NOT NULL,epoch INTEGER NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
            db.execute("INSERT OR REPLACE INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)",
                (owner, 1000, 1000, 0, 1, "manual", epoch, os.getpid(), "main-issued-session"))
            db.execute("INSERT OR REPLACE INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)",
                (owner, "gpu:actual-uuid", execution, group, ceiling, int(group == "ram:system"), epoch,
                    os.getpid(), "main-issued-session", "a" * 64))

    @staticmethod
    def observation(grant, *, room=1000):
        return {"deviceId": grant["device_id"], "executionDevice": grant["execution_device"],
            "memoryGroupId": grant["memory_group_id"], "backend": "mps" if grant["execution_device"] == "mps" else "cuda",
            "sharedWithRam": bool(grant["shared_with_ram"]), "enabled": True, "capacityMeasured": True,
            "nativeComputeSupported": True, "ceilingBytes": grant["ceiling"], "liveCeilingBytes": grant["ceiling"],
            "remainingBytes": room}

    def reserve(self, size, *, owner="brain-a", execution="cuda:0", observe=None, ledger=None):
        lease = (ledger or self.ledger).reserve_device(owner, execution, size,
            observe=observe or self.observation)
        self.leases.append(lease)
        return lease

    def test_missing_main_tables_or_grant_cannot_be_replaced_by_worker_numeric_capacity(self):
        calls = []
        with self.assertRaises(L.SharedQuotaPause):
            self.reserve(1, observe=lambda grant: calls.append(grant) or self.observation(grant))
        self.assertEqual(calls, [])
        self.assertNotIn("deviceGrantVerified", self.ledger.status())
        with self.ledger._transaction() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='active_runtime_devices'").fetchone())

    def test_grant_must_match_exact_current_main_ram_epoch_pid_and_session(self):
        for column, value in (("epoch", 2), ("pid", os.getpid() + 10000), ("session", "untrusted-session")):
            self.main_grant()
            with self.ledger._transaction() as db:
                db.execute("UPDATE active_runtime_devices SET " + column + "=?", (value,))
            calls = []
            with self.assertRaises(L.SharedQuotaPause):
                self.reserve(1, observe=lambda grant: calls.append(grant) or self.observation(grant))
            self.assertEqual(calls, [])

    def test_owner_and_physical_group_ceiling_are_not_summed_across_brains(self):
        self.main_grant(ceiling=80); self.main_grant("brain-b", ceiling=80)
        first = self.reserve(50)
        with self.assertRaises(L.SharedQuotaPause): self.reserve(31)
        second = self.reserve(30, owner="brain-b")
        with self.assertRaises(L.SharedQuotaPause): self.reserve(1, owner="brain-b")
        first.bind_allocated(); second.bind_allocated()
        status = self.ledger.device_status("brain-a", "cuda:actual-uuid")
        self.assertEqual(status["groupDeviceBytes"], 80)
        self.assertEqual(status["groupPendingDeviceBytes"], 0)
        self.assertEqual(status["ownerDeviceBytes"], 50)
        with self.assertRaises(L.SharedQuotaPause): self.reserve(1)

    def test_actual_observation_is_taken_inside_the_atomic_pending_promise_boundary(self):
        self.main_grant(ceiling=100); self.main_grant("brain-b", ceiling=100)
        barrier, results, errors, probes = threading.Barrier(2), [], [], []
        def request(owner):
            local = L.SharedResourceLedger(self.path, process_alive=lambda _pid: True)
            try:
                barrier.wait(3)
                def observe(grant):
                    probes.append(owner)
                    # Hardware has not seen either promise yet; ledger escrow
                    # must serialize the two independent allocation requests.
                    return self.observation(grant, room=100)
                results.append(local.reserve_device(owner, "cuda:0", 60, observe=observe))
            except BaseException as error: errors.append(error)
        threads = [threading.Thread(target=request, args=(owner,)) for owner in ("brain-a", "brain-b")]
        for thread in threads: thread.start()
        for thread in threads: thread.join(5)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.leases.extend(results)
        self.assertEqual(len(results), 1); self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], L.SharedQuotaPause); self.assertEqual(len(probes), 2)
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupPendingDeviceBytes"], 60)

    def test_bound_lifetime_survives_grant_reduction_removal_and_epoch_changes(self):
        self.main_grant(ceiling=100)
        lease = self.reserve(80); lease.bind_allocated()
        self.main_grant(ceiling=30, epoch=2)
        with self.assertRaises(L.SharedQuotaPause): self.reserve(1)
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["ownerDeviceBytes"], 80)
        with self.ledger._transaction() as db: db.execute("DELETE FROM active_runtime_devices")
        with self.assertRaises(L.SharedQuotaPause): self.reserve(1)
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["ownerDeviceBytes"], 80)
        lease.release(); self.main_grant(ceiling=30, epoch=3)
        self.reserve(25)

    def test_wrong_or_unverified_device_observation_cannot_create_an_allocation(self):
        self.main_grant()
        changes = (("deviceId", "gpu:foreign"), ("memoryGroupId", "ram:system"), ("executionDevice", "cuda:1"),
            ("backend", "mps"), ("sharedWithRam", True), ("enabled", False), ("capacityMeasured", False),
            ("nativeComputeSupported", False), ("remainingBytes", None), ("ceilingBytes", True), ("liveCeilingBytes", -1))
        for name, value in changes:
            def observe(grant): return {**self.observation(grant), name: value}
            with self.subTest(name=name), self.assertRaises(L.SharedQuotaPause): self.reserve(1, observe=observe)
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupDeviceBytes"], 0)

    def test_physical_pending_promises_gate_even_when_declared_capacity_is_larger(self):
        self.main_grant(ceiling=1000); self.main_grant("brain-b", ceiling=1000)
        lease = self.reserve(60, observe=lambda grant: self.observation(grant, room=100))
        with self.assertRaises(L.SharedQuotaPause): self.reserve(50, owner="brain-b", observe=lambda grant: self.observation(grant, room=100))
        lease.bind_allocated()
        # The fresh physical probe now observes the first actual allocation.
        with self.assertRaises(L.SharedQuotaPause): self.reserve(50, owner="brain-b", observe=lambda grant: self.observation(grant, room=40))

    def test_foreign_session_cannot_bind_or_release_another_engines_storage_lease(self):
        self.main_grant()
        local = L.SharedResourceLedger(self.path, pid=123456, session="engine-a", process_alive=lambda _pid: True)
        foreign = L.SharedResourceLedger(self.path, pid=123457, session="engine-b", process_alive=lambda _pid: True)
        lease = self.reserve(10, ledger=local)
        with self.assertRaises(ValueError): foreign.bind_device(lease.token)
        with self.assertRaises(ValueError): foreign.release_device(lease.token)
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["ownerDeviceBytes"], 10)

    def test_only_proved_process_death_retires_foreign_device_lifetime(self):
        self.main_grant()
        local = L.SharedResourceLedger(self.path, pid=123456, session="dead-engine", process_alive=lambda _pid: True)
        lease = self.reserve(70, ledger=local); lease.bind_allocated()
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["ownerDeviceBytes"], 70)
        reader = L.SharedResourceLedger(self.path, process_alive=lambda pid: pid != 123456)
        self.assertEqual(reader.device_status("brain-a", "cuda:actual-uuid")["ownerDeviceBytes"], 0)

    def test_unified_device_record_is_only_a_constraint_not_another_ram_pool(self):
        self.main_grant(group="ram:system", execution="mps", ceiling=100)
        before = self.ledger.status()
        self.reserve(60, execution="mps")
        self.assertEqual(self.ledger.status(), before)
        self.assertEqual(self.ledger.device_status("brain-a", "ram:system")["ownerDeviceBytes"], 60)

    def test_failed_hardware_probe_is_failure_atomic_and_invalid_requests_never_probe(self):
        self.main_grant()
        def unavailable(_grant): raise RuntimeError("actual device observation unavailable")
        with self.assertRaisesRegex(RuntimeError, "observation unavailable"): self.reserve(1, observe=unavailable)
        for size in (True, -1, 1.0, 1 << 53):
            with self.assertRaises(ValueError): self.reserve(size, observe=unavailable)
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupDeviceBytes"], 0)

    def test_device_lease_construction_failure_leaves_no_unowned_promise(self):
        self.main_grant()
        def observe(grant):
            return {**self.observation(grant), "allocatedBytes": 0}

        def reserve_allocator():
            return self.ledger.reserve_device_allocation("brain-a", "cuda:0", 4,
                observe=observe, apply_limit=lambda *_: None, maximum_growth_bytes=80)

        for reserve in (lambda: self.ledger.reserve_device("brain-a", "cuda:0", 4, observe=observe),
                        reserve_allocator):
            with self.subTest(reserve=reserve.__name__):
                with self.ledger._transaction() as db:
                    before = db.execute("SELECT * FROM ultra_device_samples").fetchall()
                failure = MemoryError("device lease object could not be created")
                with patch.object(L.SharedDeviceAllocationLease, "__init__", side_effect=failure), \
                        self.assertRaises(MemoryError) as caught:
                    reserve()
                self.assertIs(caught.exception, failure)
                with self.ledger._transaction() as db:
                    tokens = db.execute("SELECT token FROM ultra_device_leases").fetchall()
                    after = db.execute("SELECT * FROM ultra_device_samples").fetchall()
                # A failing subcase must not poison the other fixture arm.
                for (token,) in tokens:
                    self.ledger.release_device(token)
                self.assertEqual(tokens, [])
                self.assertEqual(after, before)

        original = reserve_allocator()
        self.leases.append(original)
        self.assertEqual(original.allocator_envelope_bytes, 80)
        self.assertTrue(callable(original.observer))
        original.bind_allocated()
        original.release()
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupDeviceBytes"], 0)

    def allocator_reserve(self, owner, pid, state, limits, *, size=4):
        ledger = L.SharedResourceLedger(self.path, pid=pid, session="engine-" + owner, process_alive=lambda _pid: True)
        def observe(grant):
            return {**self.observation(grant, room=1000), "allocatedBytes": state["used"],
                "reusableAllocatorBytes": max(0, state["used"] - state.get("active", 0))}
        lease = ledger.reserve_device_allocation(owner, "cuda:0", size, observe=observe,
            apply_limit=lambda _grant, maximum: limits.append(maximum), maximum_growth_bytes=100)
        self.leases.append(lease)
        return lease

    def test_explicit_byte_storage_uses_same_real_grant_without_native_compute_eligibility(self):
        self.main_grant()
        used, limits = [0], []
        def observe(grant):
            return {**self.observation(grant), "allocatedBytes": used[0],
                "nativeComputeSupported": False, "retainedStorageSupported": True}
        options = dict(observe=observe, apply_limit=lambda _grant, maximum: limits.append(maximum), maximum_growth_bytes=100)
        with self.assertRaises(L.SharedQuotaPause):
            self.ledger.reserve_device_allocation("brain-a", "cuda:0", 4, **options)
        self.assertEqual(limits, [])
        lease = self.ledger.reserve_device_allocation("brain-a", "cuda:0", 4, byte_storage=True, **options)
        self.leases.append(lease)
        self.assertEqual(limits, [100])
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupPendingDeviceBytes"], 100)
        used[0] = 32
        lease.bind_allocated()
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupAllocatorAccountedBytes"], 32)
        with self.assertRaises(L.SharedQuotaPause):
            self.reserve(1, observe=observe)  # Native arithmetic still rejected.
        lease.release()
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupDeviceBytes"], 0)
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupAllocatorAccountedBytes"], 32)

    def test_byte_storage_cannot_bypass_missing_grant_identity_or_storage_support(self):
        def reserve(changes=None):
            def observe(grant):
                return {**self.observation(grant), "allocatedBytes": 0,
                    "nativeComputeSupported": False, "retainedStorageSupported": True, **(changes or {})}
            return self.ledger.reserve_device_allocation("brain-a", "cuda:0", 4, observe=observe,
                apply_limit=lambda *_: self.fail("Invalid byte storage must not install an allocator cap"),
                maximum_growth_bytes=100, byte_storage=True)
        with self.assertRaises(L.SharedQuotaPause): reserve()
        self.main_grant()
        for changes in ({"deviceId": "foreign"}, {"memoryGroupId": "foreign"}, {"executionDevice": "cuda:1"},
                {"retainedStorageSupported": False}, {"sharedWithRam": True}, {"backend": "mps"},
                {"enabled": False}, {"capacityMeasured": False}):
            with self.subTest(changes=changes), self.assertRaises(L.SharedQuotaPause): reserve(changes)
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupDeviceBytes"], 0)

    def test_retained_optional_read_envelope_allows_other_owner_and_same_owner_read_without_losing_charges(self):
        self.main_grant(ceiling=40, group="npu:physical", execution="npu:0")
        self.main_grant("brain-b", ceiling=100, group="npu:physical", execution="npu:0")
        used, caps = [0], []
        def observe(grant):
            return {**self.observation(grant), "backend": "npu", "nativeComputeSupported": False,
                "retainedStorageSupported": True, "allocatedBytes": used[0]}
        def reserve(owner, size, growth, *, read=False):
            lease = self.ledger.reserve_device_allocation(owner, "npu:0", size, observe=observe,
                apply_limit=lambda grant, maximum: caps.append((grant, maximum)), maximum_growth_bytes=growth,
                byte_storage=True, read_only_envelope=read)
            self.leases.append(lease); return lease
        data = reserve("brain-a", 4, 4); used[0] = 4; data.bind_allocated()
        retained = reserve("brain-a", 0, 36, read=True)
        self.assertEqual(retained.allocator_envelope_bytes, 36)
        status = self.ledger.device_status("brain-a", "npu:physical")
        self.assertEqual(status["ownerDeviceBytes"] + status["ownerReadEnvelopeBytes"], 40)
        other = reserve("brain-b", 60, 60)
        self.assertEqual(caps[-1][1], 100)  # 4 used + 36 retained read + 60 new.
        self.assertEqual(caps[-1][0]["process_allocator_ceiling"], 100)
        used[0] = 64; other.bind_allocated()
        nested = reserve("brain-a", 0, 36, read=True)
        self.assertEqual(nested.allocator_envelope_bytes, 0)  # Shares charged read margin.
        self.assertEqual(caps[-1][1], 100)
        self.assertEqual(self.ledger.device_status("brain-a", "npu:physical")["groupAllocatorAccountedBytes"], 100)
        with self.assertRaises(L.SharedQuotaPause): reserve("brain-b", 1, 1)
        nested.release()
        self.assertEqual(self.ledger.device_status("brain-a", "npu:physical")["ownerReadEnvelopeBytes"], 36)

    def test_read_role_cannot_tag_positive_or_native_allocations_and_normal_pending_remains_serial(self):
        self.main_grant(ceiling=100, group="npu:physical", execution="npu:0")
        self.main_grant("brain-b", ceiling=100, group="npu:physical", execution="npu:0")
        def observe(grant):
            return {**self.observation(grant), "backend": "npu", "nativeComputeSupported": False,
                "retainedStorageSupported": True, "allocatedBytes": 0}
        options = dict(observe=observe, apply_limit=lambda *_args: None, maximum_growth_bytes=10, byte_storage=True)
        with self.assertRaises(ValueError):
            self.ledger.reserve_device_allocation("brain-a", "npu:0", 1, read_only_envelope=True, **options)
        with self.assertRaises(ValueError):
            self.ledger.reserve_device_allocation("brain-a", "cuda:0", 0, read_only_envelope=True, **options)
        normal = self.ledger.reserve_device_allocation("brain-a", "npu:0", 1, **options)
        self.leases.append(normal)
        with self.assertRaises(L.SharedQuotaPause):
            self.ledger.reserve_device_allocation("brain-b", "npu:0", 1, **options)

    def test_durable_allocator_envelope_covers_slab_growth_before_actual_allocation(self):
        self.main_grant(); self.main_grant("brain-b")
        first_state, second_state, limits = {"used": 0}, {"used": 0}, []
        first = self.allocator_reserve("brain-a", 10001, first_state, limits)
        self.assertEqual(first.allocator_envelope_bytes, 100)
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupAllocatorAccountedBytes"], 100)
        with self.assertRaises(L.SharedQuotaPause): self.allocator_reserve("brain-b", 10002, second_state, [])
        first_state.update(used=32, active=4); first.bind_allocated()
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupAllocatorAccountedBytes"], 32)
        second = self.allocator_reserve("brain-b", 10002, second_state, limits)
        self.assertEqual(second.allocator_envelope_bytes, 68)
        self.assertEqual(limits, [100, 68])
        second_state.update(used=32, active=4); second.bind_allocated()
        first.release(); second.release()
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupDeviceBytes"], 0)
        # Expired Tensor storage did not make still-resident allocator caches
        # available to another private process as a phantom second allowance.
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupAllocatorAccountedBytes"], 64)

    def test_lost_allocator_bind_probe_keeps_durable_growth_promise_until_real_retry(self):
        self.main_grant(); self.main_grant("brain-b")
        state, limits = {"used": 0}, []
        lease = self.allocator_reserve("brain-a", 10001, state, limits)
        state["used"] = 32
        original = lease.observer
        def unavailable(): raise RuntimeError("device counter unavailable")
        lease.observer = unavailable
        with self.assertRaises(RuntimeError): lease.bind_allocated()
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupPendingDeviceBytes"], 100)
        with self.assertRaises(L.SharedQuotaPause): self.allocator_reserve("brain-b", 10002, {"used": 0}, [])
        with self.assertRaises(RuntimeError): lease.release()
        lease.observer = original; lease.bind_allocated()
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupPendingDeviceBytes"], 0)

    def test_retiring_actual_allocator_sample_does_not_require_a_new_or_existing_grant(self):
        self.main_grant()
        state = {"used": 0}
        lease = self.allocator_reserve("brain-a", 10001, state, [])
        with self.ledger._transaction() as db: db.execute("DELETE FROM active_runtime_devices")
        state["used"] = 32; lease.bind_allocated()
        state["used"] = 0; lease.release()
        self.assertEqual(self.ledger.device_status("brain-a", "cuda:actual-uuid")["groupAllocatorAccountedBytes"], 0)

    def test_ram_envelope_shrink_cannot_increase_or_touch_a_foreign_process_promise(self):
        lease = self.ledger.reserve("brain-a", "ram", 100, ram_budget_bytes=1000,
            observed_ram_bytes=0, observed_ns=1, verified=True)
        self.addCleanup(lease.release)
        lease.shrink_pending(50)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 50)
        with self.assertRaises(ValueError): lease.shrink_pending(51)
        foreign = L.SharedResourceLedger(self.path, pid=10003, session="foreign", process_alive=lambda _pid: True)
        with self.assertRaises(ValueError): foreign.shrink_pending_ram(lease.token, 0)
        lease.shrink_pending(0); self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)


if __name__ == "__main__": unittest.main()
