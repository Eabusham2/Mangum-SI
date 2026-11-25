"""Inert process tables, resource readings and SQLite escrow; no neural owners."""

import ast
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

ENGINE = (Path(__file__).resolve().parents[2] / "engine")
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from omni_core.managed_process_memory import ManagedProcessMemorySampler, ProcessRow, ProcessTable
from omni_core.owner_process_inventory import OwnerProcessInventory
from omni_core.offload import GIB, MIB, NeuralStateResourcePause, ResourcePolicy, ResourceReading
from omni_core.shared_resource_ledger import SharedQuotaPause, SharedResourceLedger
from omni_core.native_core_paging import shared_native_residency_budget


def process_table(reader=None):
    values = ((1, 0, 10), (10, 1, 100), (11, 10, 200), (12, 10, 60),
              (13, 11, 40), (14, 10, 300), (15, 14, 50), (99, 1, 9999))
    return ProcessTable({pid: ProcessRow(pid, parent, None if reader else rss, f"darwin:{pid}:0") for pid, parent, rss in values}, reader,
        frozenset(pid for pid, _, _ in values))


def owner_inventory():
    return OwnerProcessInventory("11111111-1111-1111-1111-111111111111", 10, "darwin:10:0", 1, "a" * 64, "brain-a", {"brain-a": {}})


def scoped_sampler(**arguments):
    return ManagedProcessMemorySampler(**arguments, owner_inventory_provider=owner_inventory)


def scoped_reading(**overrides):
    values = dict(total_memory_bytes=16 * GIB, available_memory_bytes=13 * GIB,
        process_memory_bytes=GIB, disk_total_bytes=500 * GIB, disk_free_bytes=300 * GIB,
        managed_process_memory_bytes=2 * GIB, managed_worker_rss_bytes=GIB,
        managed_memory_verified=True, managed_memory_scope="managed-brain-worker-process-family",
        managed_memory_root_pid=11, managed_memory_process_count=2, managed_process_pids=(11, 13),
        managed_memory_sample_started_ns=10, global_managed_process_memory_bytes=8 * GIB,
        global_managed_memory_root_pid=10, global_managed_memory_process_count=6,
        global_managed_memory_verified=True, global_managed_memory_sample_started_ns=10,
        global_managed_process_pids=(10, 11, 12, 13, 14, 15))
    values.update(overrides)
    return ResourceReading(**values)


class MultiBrainRamScopes(unittest.TestCase):
    def test_trusted_actor_binds_stdio_and_reviewed_overlays_without_a_second_owner(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ledger = SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _: True)
            ledger.register_owner("saved-brain", 10 * GIB, 3 * GIB); ledger.set_ram_ceiling(10 * GIB)
            environment = {"OMNI_MEMORY_OWNER_SCOPE": "brain-worker-family", "OMNI_MEMORY_BRAIN_OWNER_ID": "saved-brain"}
            with patch.dict(os.environ, environment, clear=True):
                stdio = ResourcePolicy(root, reading_provider=scoped_reading, system_ram_share_percent=100,
                    shared_resource_owner_id="stdio:123", shared_ledger=ledger)
                self.assertEqual(stdio.shared_resource_owner_id, "saved-brain")
                self.assertEqual(os.environ["OMNI_MEMORY_BRAIN_WORKER_PID"], str(os.getpid()))
                self.assertFalse(stdio.status()["memoryPressure"])
                overlay = ResourcePolicy(root, reading_provider=scoped_reading, system_ram_share_percent=50,
                    shared_resource_owner_id="reviewed-source-brain", shared_storage_pool_bytes=50 * GIB, shared_ledger=ledger)
                self.assertEqual(overlay.shared_ledger.status()["largestConfiguredPoolBytes"], 10 * GIB)
                overlay.configure_shared_resources(owner_id="other-overlay", storage_pool_bytes=80 * GIB)
                self.assertEqual(overlay.shared_resource_owner_id, "saved-brain")
            with sqlite3.connect(ledger.path) as db:
                self.assertEqual(db.execute("SELECT owner,ram FROM owners").fetchall(), [("saved-brain", 3 * GIB)])
            with patch.dict(os.environ, {"OMNI_MEMORY_BRAIN_OWNER_ID": "ignored-without-scope"}, clear=True):
                ordinary = ResourcePolicy(root, shared_resource_owner_id="ordinary")
                self.assertEqual(ordinary.shared_resource_owner_id, "ordinary")

    def test_pooled_resource_actor_requires_a_valid_main_issued_saved_identity(self):
        for invalid in (None, "", "../another-owner", "bad owner", "a" * 129):
            environment = {"OMNI_MEMORY_OWNER_SCOPE": "brain-worker-family"}
            if invalid is not None: environment["OMNI_MEMORY_BRAIN_OWNER_ID"] = invalid
            with patch.dict(os.environ, environment, clear=True), self.assertRaisesRegex(ValueError, "trusted saved brain"):
                ResourcePolicy(Path("/fixture"), shared_resource_owner_id="stdio:123")

    def test_own_family_and_global_family_come_from_one_inventory(self):
        provider = Mock(return_value=process_table())
        sample = scoped_sampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family", provider=provider).sample()
        self.assertTrue(sample.verified); self.assertTrue(sample.global_verified)
        self.assertEqual((sample.rss_bytes, sample.global_rss_bytes), (240, 750))
        self.assertEqual((sample.root_pid, sample.global_root_pid), (11, 10))
        self.assertEqual(sample.owned_pids, (11, 13))
        self.assertEqual(sample.global_owned_pids, (10, 11, 12, 13, 14, 15))
        provider.assert_called_once()

    def test_helper_inherits_original_brain_worker_family_not_only_itself(self):
        sample = scoped_sampler(worker_pid=13, owner_pid="10", owner_scope="brain-worker-family",
            owner_worker_pid="11", provider=process_table).sample()
        self.assertTrue(sample.verified); self.assertEqual(sample.root_pid, 11)
        self.assertEqual(sample.rss_bytes, 240); self.assertEqual(sample.worker_rss_bytes, 40)
        self.assertEqual(sample.global_rss_bytes, 750)
        for invalid in ("14", "10", "bad", "0"):
            sample = scoped_sampler(worker_pid=13, owner_pid="10", owner_scope="brain-worker-family",
                owner_worker_pid=invalid, provider=process_table).sample()
            self.assertFalse(sample.verified)

    def test_windows_style_rss_is_sampled_once_per_owned_pid_not_twice(self):
        rss = {10: 100, 11: 200, 12: 60, 13: 40, 14: 300, 15: 50}
        reader = Mock(side_effect=lambda pid: rss[pid])
        sample = scoped_sampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family", provider=lambda: process_table(reader)).sample()
        self.assertEqual(sample.global_rss_bytes, 750)
        self.assertEqual(sorted(call.args[0] for call in reader.call_args_list), sorted(rss))

    def test_production_readings_carry_both_scopes_without_any_os_probe(self):
        sampler = scoped_sampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family", provider=process_table)
        policy = ResourcePolicy(Path("/fixture"), include_accelerator_memory=False)
        with ExitStack() as stack:
            stack.enter_context(patch("omni_core.offload.shutil.disk_usage", return_value=SimpleNamespace(total=500 * GIB, free=300 * GIB)))
            for name in ("_mac_memory", "_linux_memory", "_windows_memory", "_fallback_memory"):
                stack.enter_context(patch("omni_core.offload." + name, return_value=(16 * GIB, 13 * GIB)))
            stack.enter_context(patch("omni_core.offload._process_memory", return_value=(200, 200)))
            stack.enter_context(patch("omni_core.offload.default_managed_process_sampler", return_value=sampler))
            data = policy.readings(fresh_memory_sample=True)
        self.assertEqual((data.managed_process_memory_bytes, data.global_managed_process_memory_bytes), (240, 750))
        self.assertEqual(data.global_managed_memory_root_pid, 10)
        self.assertEqual(data.global_managed_process_pids, (10, 11, 12, 13, 14, 15))
        self.assertEqual(data.managed_memory_sample_started_ns, data.global_managed_memory_sample_started_ns)
        self.assertTrue(data.global_managed_memory_verified)

    def test_missing_unrelated_or_unknown_trusted_scope_fails_closed(self):
        for owner, scope in (("99", "brain-worker-family"), ("10", "unrecognized")):
            sample = ManagedProcessMemorySampler(worker_pid=11, owner_pid=owner, owner_scope=scope, provider=process_table).sample()
            self.assertFalse(sample.verified); self.assertIsNone(sample.rss_bytes)
        with patch.dict(os.environ, {}, clear=True):
            sample = ManagedProcessMemorySampler(worker_pid=11, owner_scope="brain-worker-family", provider=process_table).sample()
            self.assertFalse(sample.verified); self.assertFalse(sample.global_verified)

    def test_legacy_app_and_standalone_scope_remain_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            standalone = ManagedProcessMemorySampler(worker_pid=11, provider=process_table).sample()
            legacy = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="app-family", provider=process_table).sample()
        self.assertEqual(standalone.rss_bytes, 240); self.assertIsNone(standalone.global_verified)
        self.assertEqual(legacy.rss_bytes, 750); self.assertIsNone(legacy.global_verified)

    def test_owner_escrow_and_global_escrow_are_not_the_same_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = SharedResourceLedger(Path(folder) / "quota.sqlite3", pid=11, process_alive=lambda _: True)
            ledger.register_owner("a", 100, 100); ledger.register_owner("b", 200, 100); ledger.set_ram_ceiling(385)
            args = dict(observed_ram_bytes=50, ram_budget_bytes=100, verified=True, separate_ram_scopes=True,
                global_observed_ram_bytes=300, global_verified=True)
            a = ledger.reserve("a", "ram", 40, **args)
            b = ledger.reserve("b", "ram", 40, **args)
            self.assertEqual(ledger.status(owner="a")["ownerRamEscrowBytes"], 40)
            self.assertEqual(ledger.status()["ramEscrowBytes"], 80)
            with self.assertRaisesRegex(SharedQuotaPause, "per-owner"):
                ledger.reserve("a", "ram", 11, **args)
            with self.assertRaisesRegex(SharedQuotaPause, "global"):
                ledger.reserve("a", "ram", 10, **args)
            a.release(); b.release()

    def test_worker_registration_preserves_host_budget_and_caller_cannot_raise_it(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = SharedResourceLedger(Path(folder) / "quota.sqlite3", process_alive=lambda _: True)
            ledger.register_owner("a", 100, 100); ledger.set_ram_ceiling(1000)
            ledger.register_owner("a", 200)
            self.assertEqual(ledger.status(owner="a")["ownerRamCeilingBytes"], 100)
            self.assertEqual(ledger.status()["largestConfiguredPoolBytes"], 200)
            with self.assertRaisesRegex(SharedQuotaPause, "per-owner"):
                ledger.reserve("a", "ram", 60, observed_ram_bytes=50, ram_budget_bytes=1000,
                    verified=True, separate_ram_scopes=True, global_observed_ram_bytes=50, global_verified=True)

    def test_new_scope_requires_both_registered_limits_and_verified_global_reading(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = SharedResourceLedger(Path(folder) / "quota.sqlite3", process_alive=lambda _: True)
            ledger.register_owner("a", 100)
            args = dict(observed_ram_bytes=10, ram_budget_bytes=100, verified=True,
                separate_ram_scopes=True, global_observed_ram_bytes=20, global_verified=True)
            with self.assertRaises(SharedQuotaPause): ledger.reserve("a", "ram", 1, **args)
            ledger.register_owner("a", 100, 100)
            with self.assertRaises(SharedQuotaPause): ledger.reserve("a", "ram", 1, **args)
            ledger.set_ram_ceiling(200)
            args["global_verified"] = False
            with self.assertRaises(SharedQuotaPause): ledger.reserve("a", "ram", 1, **args)
            self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_local_sample_cannot_retire_sibling_and_global_sample_needs_exact_members(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "quota.sqlite3"
            a = SharedResourceLedger(path, pid=11, now_ns=lambda: 20, process_alive=lambda _: True)
            b = SharedResourceLedger(path, pid=22, now_ns=lambda: 20, process_alive=lambda _: True)
            a.register_owner("a", 100, 100); b.register_owner("b", 100, 100); a.set_ram_ceiling(500)
            lease = b.reserve("b", "ram", 40, observed_ram_bytes=20, ram_budget_bytes=100,
                verified=True, separate_ram_scopes=True, global_observed_ram_bytes=100, global_verified=True)
            lease.mark_allocated()
            self.assertEqual(a.status(owner="a", observed_ns=30, verified=True, observed_pids=(11,))["ramEscrowBytes"], 40)
            self.assertEqual(a.status(owner="a", global_observed_ns=30, global_verified=True, global_observed_pids=(11,))["ramEscrowBytes"], 40)
            self.assertEqual(a.status(owner="a", global_observed_ns=10, global_verified=True, global_observed_pids=(22,))["ramEscrowBytes"], 40)
            self.assertEqual(a.status(owner="a", global_observed_ns=30, global_verified=True, global_observed_pids=(22,))["ramEscrowBytes"], 0)

    def test_resource_policy_does_not_charge_global_residency_to_each_owner(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ledger = SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _: True)
            ledger.register_owner("a", 10 * GIB, 3 * GIB); ledger.set_ram_ceiling(10 * GIB)
            policy = ResourcePolicy(root, reading_provider=scoped_reading, system_ram_share_percent=50,
                shared_resource_owner_id="a", shared_storage_pool_bytes=10 * GIB, shared_ledger=ledger)
            status = policy.status(estimated_ram_bytes=MIB)
            self.assertFalse(status["memoryPressure"])
            self.assertEqual(status["admissionResidentMemoryBytes"], 2 * GIB)
            self.assertEqual(status["globalAdmissionResidentMemoryBytes"], 8 * GIB)
            self.assertEqual(status["systemRamBudgetBytes"], 3 * GIB)
            with policy.reserve_ram(MIB): pass
            self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_resource_policy_obeys_both_owner_and_aggregate_pressure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ledger = SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _: True)
            ledger.register_owner("a", 10 * GIB, 3 * GIB); ledger.register_owner("b", 10 * GIB, 3 * GIB); ledger.set_ram_ceiling(10 * GIB)
            sibling = ledger.reserve("b", "ram", GIB, observed_ram_bytes=GIB, ram_budget_bytes=3 * GIB,
                verified=True, separate_ram_scopes=True, global_observed_ram_bytes=8 * GIB, global_verified=True)
            data = [scoped_reading()]
            policy = ResourcePolicy(root, reading_provider=lambda: data[0], system_ram_share_percent=50,
                shared_resource_owner_id="a", shared_storage_pool_bytes=10 * GIB, shared_ledger=ledger)
            status = policy.status(estimated_ram_bytes=512 * MIB)
            self.assertFalse(status["memoryPressure"])
            self.assertEqual(status["projectedProcessMemoryBytes"], 2 * GIB + 512 * MIB)
            self.assertEqual(status["projectedGlobalMemoryBytes"], 9 * GIB + 512 * MIB)
            with self.assertRaises(NeuralStateResourcePause): policy.reserve_ram(GIB + 1)
            data[0] = scoped_reading(global_managed_process_memory_bytes=10 * GIB)
            with self.assertRaises(NeuralStateResourcePause): policy.reserve_ram(1)
            sibling.release()

    def test_owned_sibling_helper_cannot_spend_the_native_owner_cap_again(self):
        values = {10: (1, GIB), 11: (10, GIB), 12: (10, 2 * GIB),
            13: (11, 128 * MIB), 14: (10, 2 * GIB), 15: (14, 128 * MIB)}
        sample_table = ProcessTable({pid: ProcessRow(pid, parent, rss, f"darwin:{pid}:0")
            for pid, (parent, rss) in values.items()}, present_pids=frozenset(values))
        custody = OwnerProcessInventory("11111111-1111-1111-1111-111111111111", 10, "darwin:10:0", 1, "a" * 64,
            "a", {"a": {12: "darwin:12:0"}, "b": {14: "darwin:14:0"}})
        sample = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=lambda: sample_table, owner_inventory_provider=lambda: custody).sample()
        self.assertTrue(sample.verified); self.assertEqual(sample.owned_pids, (11, 12, 13))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ledger = SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _: True)
            ledger.register_owner("a", 10 * GIB, 3 * GIB); ledger.set_ram_ceiling(12 * GIB)
            data = scoped_reading(managed_process_memory_bytes=sample.rss_bytes, managed_worker_rss_bytes=sample.worker_rss_bytes,
                process_memory_bytes=GIB, managed_process_pids=sample.owned_pids,
                global_managed_process_memory_bytes=sample.global_rss_bytes, global_managed_process_pids=sample.global_owned_pids)
            policy = ResourcePolicy(root, reading_provider=lambda: data, system_ram_share_percent=50,
                shared_resource_owner_id="a", shared_ledger=ledger)
            self.assertLess(sample.global_rss_bytes + MIB, 12 * GIB)
            with self.assertRaises(NeuralStateResourcePause): policy.reserve_ram(MIB)
            self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_unknown_global_scope_or_grants_cannot_be_treated_as_zero_usage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ledger = SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _: True)
            ledger.register_owner("a", 10 * GIB, 3 * GIB); ledger.set_ram_ceiling(10 * GIB)
            data = scoped_reading(global_managed_memory_verified=False, global_managed_process_memory_bytes=None)
            policy = ResourcePolicy(root, reading_provider=lambda: data, system_ram_share_percent=50,
                shared_resource_owner_id="a", shared_storage_pool_bytes=10 * GIB, shared_ledger=ledger)
            status = policy.status()
            self.assertTrue(status["memoryPressure"]); self.assertFalse(status["ramAdmissionVerified"])
            self.assertIsNone(status["globalAdmissionResidentMemoryBytes"])
            with self.assertRaises(NeuralStateResourcePause): policy.reserve_ram(1)

    def test_worker_footprint_floor_is_added_once_to_each_scope(self):
        data = scoped_reading(process_memory_bytes=2 * GIB, global_managed_process_memory_bytes=6 * GIB)
        own, _, verified = ResourcePolicy._admission_resident_memory(data)
        global_total, global_verified = ResourcePolicy._global_admission_resident_memory(data, own, verified)
        self.assertEqual(own, 3 * GIB); self.assertEqual(global_total, 7 * GIB); self.assertTrue(global_verified)

    def test_stdio_headroom_reads_both_scopes_without_constructing_a_worker_or_brain(self):
        tree = ast.parse((ENGINE / "worker.py").read_text(encoding="utf-8"))
        method = next(method for node in tree.body if isinstance(node, ast.ClassDef)
            for method in node.body if isinstance(method, ast.FunctionDef) and method.name == "stdio_memory_headroom")
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "inert-stdio-headroom", "exec"), namespace)
        status = {"ramAdmissionVerified": True, "separateOwnerMemoryAccounting": True,
            "ownerRamHeadroomBytes": 100, "globalRamHeadroomBytes": 30,
            "availableMemoryBytes": 1000, "ramReserveBytes": 10,
            "sharedQuota": {"ramEscrowBytes": 10000}}
        controller = SimpleNamespace(_stdio_resource_policy=lambda: SimpleNamespace(status=lambda: status))
        self.assertEqual(namespace["stdio_memory_headroom"](controller), 30)
        status["ownerRamHeadroomBytes"] = 20
        self.assertEqual(namespace["stdio_memory_headroom"](controller), 20)
        status["ramAdmissionVerified"] = False
        self.assertEqual(namespace["stdio_memory_headroom"](controller), 0)

    def test_two_inert_processes_cannot_spend_the_same_global_headroom(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "quota.sqlite3"
            ledger = SharedResourceLedger(path, process_alive=lambda _: True)
            ledger.register_owner("a", 100, 100); ledger.register_owner("b", 100, 100); ledger.set_ram_ceiling(150)
            source = str(ENGINE / "omni_core" / "shared_resource_ledger.py")
            code = '''import importlib.util,sys
spec=importlib.util.spec_from_file_location("inert_quota_only",sys.argv[1]); module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
ledger=module.SharedResourceLedger(sys.argv[2],process_alive=lambda _:True)
input()
try:
 lease=ledger.reserve(sys.argv[3],"ram",60,observed_ram_bytes=20,ram_budget_bytes=100,verified=True,separate_ram_scopes=True,global_observed_ram_bytes=50,global_verified=True);print("accepted",flush=True)
except module.SharedQuotaPause:
 lease=None;print("paused",flush=True)
input()
if lease:lease.release()
'''
            children = [subprocess.Popen([sys.executable, "-c", code, source, str(path), owner],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for owner in ("a", "b")]
            try:
                for child in children: child.stdin.write("start\n"); child.stdin.flush()
                self.assertEqual(sorted(child.stdout.readline().strip() for child in children), ["accepted", "paused"])
                for child in children: child.stdin.write("done\n"); child.stdin.flush()
                for child in children:
                    _, error = child.communicate(timeout=10)
                    self.assertEqual(child.returncode, 0, error)
            finally:
                for child in children:
                    if child.poll() is None: child.kill(); child.wait(timeout=10)
            self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_training_plan_uses_remaining_global_headroom_without_running_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); ledger = SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _: True)
            ledger.register_owner("a", 10 * GIB, 3 * GIB); ledger.set_ram_ceiling(10 * GIB)
            policy = ResourcePolicy(root, reading_provider=lambda: scoped_reading(global_managed_process_memory_bytes=10 * GIB - 64 * MIB),
                system_ram_share_percent=50, shared_resource_owner_id="a", shared_storage_pool_bytes=10 * GIB, shared_ledger=ledger)
            plan = policy.training_plan(max_window_tokens=4096, requested_batch_size=1,
                requested_gradient_accumulation=1, trainable_parameter_bytes=0, activation_bytes_per_token=MIB)
            self.assertLessEqual(plan["memory"]["ramHeadroomBytes"], 64 * MIB)

    def test_hot_core_plan_uses_aggregate_headroom_without_resizing_parameters_or_context(self):
        data = {"systemRamBudgetBytes": 4 * GIB, "availableSafeRamBytes": 10 * GIB,
            "processMemoryBytes": GIB, "admissionResidentMemoryBytes": GIB,
            "ramAdmissionVerified": True, "separateOwnerMemoryAccounting": True,
            "globalMemoryAccountingVerified": True, "globalRamHeadroomBytes": 64 * MIB,
            "ownerRamHeadroomBytes": GIB}
        plan = shared_native_residency_budget(data, baseline_bytes=GIB)
        self.assertEqual(plan["selectedEnvelopeBytes"], 4 * GIB)
        self.assertEqual(plan["liveCoreHotBytes"], 64 * MIB)
        kept = shared_native_residency_budget(data, baseline_bytes=GIB, current_core_heap_bytes=128 * MIB)
        self.assertEqual(kept["liveCoreHotBytes"], 192 * MIB)
        data["globalMemoryAccountingVerified"] = False
        self.assertEqual(shared_native_residency_budget(data, baseline_bytes=GIB)["liveCoreHotBytes"], 0)


if __name__ == "__main__":
    unittest.main()
