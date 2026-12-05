"""Injected process tables/resource/control fixtures; never an OS/device probe."""

import sys
import types
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

ENGINE = (Path(__file__).resolve().parents[2] / "engine")
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

PACKAGE = "_managed_ram_ceiling_fixture"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ENGINE / "omni_core")]
sys.modules[PACKAGE] = namespace

from _managed_ram_ceiling_fixture.managed_process_memory import (
    ManagedMemorySample, ManagedProcessMemorySampler, ProcessRow, ProcessTable,
    managed_family_sample, native_family_memory_containment, parse_posix_process_table,
)
from _managed_ram_ceiling_fixture.offload import GIB, MIB, NeuralStateResourcePause, ResourcePolicy, ResourceReading
from _managed_ram_ceiling_fixture.native_core_paging import shared_native_residency_budget
from _managed_ram_ceiling_fixture.shared_resource_ledger import SharedResourceLedger
from _managed_ram_ceiling_fixture.working_attention_paging import WorkingAttentionPager
from _managed_ram_ceiling_fixture.owner_process_inventory import OwnerProcessInventory


def reading(**overrides):
    fields = dict(total_memory_bytes=16 * GIB, available_memory_bytes=13 * GIB,
        process_memory_bytes=256 * MIB, disk_total_bytes=500 * GIB, disk_free_bytes=300 * GIB)
    fields.update(overrides)
    return ResourceReading(**fields)


class ManagedRamCeilingFixtures(unittest.TestCase):
    def custody_frame(self, sequence):
        return OwnerProcessInventory("00000000-0000-0000-0000-000000000001", 10, "darwin:100:1",
            sequence, str(sequence) * 64, "jem", {"jem": {11: "darwin:101:1"}})

    def custody_table(self, rss=200):
        return ProcessTable({10: ProcessRow(10, 1, 100, "darwin:100:1"),
            11: ProcessRow(11, 10, rss, "darwin:101:1")}, present_pids=frozenset({10, 11}))

    def test_changed_custody_reobserves_once_with_fresh_rss_not_a_matching_old_cache(self):
        first, second = self.custody_frame(1), self.custody_frame(2)
        inventory = Mock(side_effect=[first, second, second, second])
        provider = Mock(side_effect=[self.custody_table(), self.custody_table(240)])
        sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=provider, owner_inventory_provider=inventory, now=lambda: 100.)
        sampler._sample = ManagedMemorySample(999, 999, 11, 1, True, sampler.scope, owner_inventory_sequence=2)
        sampler._at = 100.
        result = sampler.sample()
        self.assertTrue(result.verified)
        self.assertFalse(result.cached)
        self.assertIsNone(result.error)
        self.assertEqual((result.rss_bytes, result.global_rss_bytes, result.owner_inventory_sequence), (240, 340, 2))
        self.assertEqual(provider.call_count, 2)

    def test_continuously_changed_custody_fails_closed_after_two_fresh_observations(self):
        first, second, third = (self.custody_frame(index) for index in (1, 2, 3))
        inventory = Mock(side_effect=[first, second, second, third])
        provider = Mock(return_value=self.custody_table())
        sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=provider, owner_inventory_provider=inventory)
        result = sampler.sample(force=True)
        self.assertFalse(result.verified)
        self.assertIsNone(result.rss_bytes)
        self.assertIsNone(result.owner_inventory_sequence)
        self.assertIn("custody-changed-during-observation", result.error)
        self.assertTrue(result.measurement_retryable)
        self.assertEqual(provider.call_count, 2)

    def test_changed_launch_identity_is_not_a_retryable_inventory_refresh(self):
        first = self.custody_frame(1)
        for changed in (replace(self.custody_frame(2), session="00000000-0000-0000-0000-000000000002"),
                        replace(self.custody_frame(2), root_birth_token="darwin:999:1"),
                        replace(self.custody_frame(2), actor="other")):
            with self.subTest(changed=changed):
                provider = Mock(return_value=self.custody_table())
                sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
                    provider=provider, owner_inventory_provider=Mock(side_effect=[first, changed]))
                result = sampler.sample(force=True)
                self.assertFalse(result.verified)
                self.assertIn("custody-identity-changed", result.error)
                self.assertFalse(result.measurement_retryable)
                self.assertEqual(provider.call_count, 1)

    def test_reobserved_invalid_worker_birth_fails_closed_instead_of_reusing_first_rss(self):
        first, second = self.custody_frame(1), self.custody_frame(2)
        invalid = self.custody_table(240)
        invalid = replace(invalid, rows={**invalid.rows, 11: replace(invalid.rows[11], birth_token="darwin:999:1")})
        provider = Mock(side_effect=[self.custody_table(), invalid])
        sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=provider, owner_inventory_provider=Mock(side_effect=[first, second, second]))
        result = sampler.sample(force=True)
        self.assertFalse(result.verified)
        self.assertIsNone(result.rss_bytes)
        self.assertIn("owner-process-custody", result.error)
        self.assertEqual(provider.call_count, 2)

    def test_unavailable_os_observation_has_bounded_reason_without_retry_or_private_error_text(self):
        provider = Mock(side_effect=OSError("/private/sensitive/fixture"))
        sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=provider, owner_inventory_provider=lambda: self.custody_frame(1))
        result = sampler.sample(force=True)
        self.assertFalse(result.verified)
        self.assertIn("process-observation", result.error)
        self.assertIn("OSError", result.error)
        self.assertNotIn("sensitive", result.error)
        self.assertLess(len(result.error), 160)
        self.assertEqual(provider.call_count, 1)

    def test_only_allowlisted_validation_details_are_exposed_with_exception_class(self):
        allowed = "native process actor was not explicitly prepared by main"
        for detail in (allowed, "/private/sensitive/arbitrary-validation-message"):
            with self.subTest(detail=detail):
                provider = Mock(return_value=self.custody_table())
                sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
                    provider=provider, owner_inventory_provider=Mock(side_effect=ValueError(detail)))
                result = sampler.sample(force=True)
                self.assertFalse(result.verified)
                self.assertIn("ValueError", result.error)
                self.assertEqual(allowed in result.error, detail == allowed)
                self.assertNotIn("sensitive", result.error)
                self.assertLessEqual(len(result.error), 320)
                provider.assert_not_called()

    def test_numeric_native_probe_evidence_survives_only_the_typed_internal_error(self):
        import managed_memory_inventory as inventory
        from .test_managed_memory_inventory_entrypoint import NumericDarwin
        library = NumericDarwin("permission", failed_pid=11)
        def observe():
            return inventory.observe_managed_memory(10, required_pids=(10, 11), pass_provider=inventory._darwin_pass)
        sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=observe, owner_inventory_provider=lambda: self.custody_frame(1))
        with patch.object(inventory, "_darwin_api", return_value=library):
            result = sampler.sample(force=True)
        self.assertFalse(result.verified)
        self.assertFalse(result.measurement_retryable)
        for detail in ("pid=11", "errno=1", "received=0", "expected=", "root=0", "required=1", "present=-1"):
            self.assertIn(detail, result.error)
        self.assertLessEqual(len(result.error), 320)
        self.assertEqual(library.root_reads, 1)
        # An unrelated OS exception cannot smuggle attributes into diagnostics.
        untrusted = OSError("/private/sensitive/path")
        untrusted.failed_pid = 123
        sampler.provider = Mock(side_effect=untrusted)
        rejected = sampler.sample(force=True)
        self.assertNotIn("pid=123", rejected.error)
        self.assertNotIn("sensitive", rejected.error)
        self.assertFalse(rejected.measurement_retryable)

    def test_only_typed_unrequired_nonroot_esrch_present_or_eperm_marks_measurement_retryable(self):
        import managed_memory_inventory as inventory
        for pid, code, received, required, want in ((12, 3, 0, False, True), (11, 3, 0, True, False),
                (10, 3, 0, True, False), (12, 0, 0, False, False), (12, 1, 0, False, True),
                (11, 1, 0, True, False), (10, 1, 0, True, False), (12, 13, 0, False, False), (12, 3, 231, False, False)):
            with self.subTest(pid=pid, code=code, received=received):
                error = inventory._DarwinProcessProbeError(pid, code, received, 232, 10, 1)
                error.is_required = required
                sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
                    provider=Mock(side_effect=error), owner_inventory_provider=lambda: self.custody_frame(1))
                result = sampler.sample(force=True)
                self.assertFalse(result.verified)
                self.assertIsNone(result.rss_bytes)
                self.assertEqual(result.measurement_retryable, want)

    def test_eperm_preallocation_remeasurement_grants_once_only_after_a_complete_verified_sample(self):
        import managed_memory_inventory as inventory
        import types
        for outcome in ("recovers", "persistent", "required"):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as folder:
                denied = inventory._DarwinProcessProbeError(11 if outcome == "required" else 12, 1, 0, 232, 10)
                denied.is_required = outcome == "required"
                samples, waits, clock = [], [], [0.]
                sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
                    provider=Mock(side_effect=[denied, self.custody_table()] if outcome == "recovers" else denied),
                    owner_inventory_provider=lambda: self.custody_frame(1))
                def observed():
                    sample = sampler.sample(force=True); samples.append(sample)
                    # An injected ordinary family envelope isolates the real
                    # selected-cap/atomic-lease boundary from Main's live ledger.
                    return reading(managed_process_memory_bytes=sample.rss_bytes,
                        managed_worker_rss_bytes=sample.worker_rss_bytes, managed_memory_verified=sample.verified,
                        managed_memory_scope="managed-app-process-family", managed_memory_error=sample.error,
                        managed_memory_retryable=sample.measurement_retryable,
                        managed_memory_sample_started_ns=sample.sample_started_ns)
                ledger = SharedResourceLedger(Path(folder) / "quota.sqlite3")
                policy = ResourcePolicy(Path(folder), reading_provider=observed, system_ram_share_percent=50,
                    shared_resource_owner_id="inert-eperm", shared_storage_pool_bytes=MIB, shared_ledger=ledger)
                def wait(delay): waits.append(delay); clock[0] += delay
                with patch(PACKAGE + ".offload.time", types.SimpleNamespace(monotonic=lambda: clock[0], sleep=wait)), \
                     patch.object(ledger, "reserve", wraps=ledger.reserve) as reserve:
                    if outcome == "recovers":
                        lease = policy.reserve_ram(4096, "inert permission-race preallocation")
                        self.assertEqual(reserve.call_count, 1)
                        self.assertEqual(ledger.status()["ramEscrowBytes"], 4096)
                        lease.release()
                        self.assertEqual(len(samples), 2)
                        self.assertTrue(samples[-1].verified)
                    else:
                        with self.assertRaises(NeuralStateResourcePause): policy.reserve_ram(4096)
                        self.assertEqual(reserve.call_count, 0)
                        self.assertEqual(len(samples), 1 if outcome == "required" else 4)
                    self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
                self.assertEqual(len(waits), 1 if outcome == "recovers" else 0 if outcome == "required" else 3)

    def test_three_partial_unrequired_exits_remain_invalid_but_fresh_complete_remeasurement_grants_once(self):
        import managed_memory_inventory as inventory
        import types
        from .test_managed_memory_inventory_entrypoint import NumericDarwin
        library, samples, waits, clock = NumericDarwin("partial-exits"), [], [], [0.]
        custody = replace(self.custody_frame(1), root_birth_token="darwin:1700000010:1",
            owners={"jem": {11: "darwin:1700000011:1"}})
        def observe():
            frame = inventory.observe_managed_memory(10, required_pids=(10, 11), pass_provider=inventory._darwin_pass)
            return ProcessTable({pid: ProcessRow(pid, row.parent_pid, row.rss_bytes, row.birth_token)
                for pid, row in frame.rows.items()}, present_pids=frame.present_pids)
        sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=observe, owner_inventory_provider=lambda: custody)
        def observed():
            if samples: library.mode = "between-passes"
            sample = sampler.sample(force=True); samples.append(sample)
            return reading(managed_process_memory_bytes=sample.rss_bytes,
                managed_worker_rss_bytes=sample.worker_rss_bytes, managed_memory_verified=sample.verified,
                managed_memory_scope="managed-app-process-family", managed_memory_error=sample.error,
                managed_memory_retryable=sample.measurement_retryable,
                managed_memory_sample_started_ns=sample.sample_started_ns)
        def wait(delay): waits.append(delay); clock[0] += delay
        with tempfile.TemporaryDirectory() as folder:
            ledger = SharedResourceLedger(Path(folder) / "quota.sqlite3")
            policy = ResourcePolicy(Path(folder), reading_provider=observed, system_ram_share_percent=50,
                shared_resource_owner_id="inert-partial-exit", shared_storage_pool_bytes=MIB, shared_ledger=ledger)
            with patch.object(inventory, "_darwin_api", return_value=library), \
                 patch(PACKAGE + ".offload.time", types.SimpleNamespace(monotonic=lambda: clock[0], sleep=wait)), \
                 patch.object(ledger, "reserve", wraps=ledger.reserve) as reserve:
                lease = policy.reserve_ram(4096, "inert partial-exit preallocation")
                self.assertEqual(reserve.call_count, 1)
                self.assertEqual(ledger.status()["ramEscrowBytes"], 4096)
                lease.release()
            self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
        self.assertEqual(len(samples), 2)
        self.assertFalse(samples[0].verified)
        self.assertIsNone(samples[0].rss_bytes)
        self.assertTrue(samples[0].measurement_retryable)
        self.assertTrue(samples[1].verified)
        self.assertEqual(library.root_reads, 5)
        self.assertEqual(waits, [.05])

    def test_only_proven_compatible_topology_exhaustion_marks_measurement_retryable(self):
        import managed_memory_inventory as inventory
        calls = []
        def provider(_root, within_window):
            within_window(); calls.append(None)
            pids = (10, 11) if len(calls) % 2 else (10, 11, 12)
            rows = {pid: inventory.NumericProcessRow(pid, 1 if pid == 10 else 10, 100,
                f"darwin:{90 + pid}:1") for pid in pids}
            return inventory.ObservationPass(rows, frozenset(rows))
        def observe():
            return inventory.observe_managed_memory(10, required_pids=(10, 11), pass_provider=provider)
        sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=observe, owner_inventory_provider=lambda: self.custody_frame(1))
        with patch.object(inventory, "_darwin_pass", provider): result = sampler.sample(force=True)
        self.assertFalse(result.verified)
        self.assertIsNone(result.rss_bytes)
        self.assertTrue(result.measurement_retryable)
        self.assertEqual(len(calls), 6)
        for unproven in (ValueError("managed process family changed during observation"), inventory._DarwinFamilyChanged()):
            sampler.provider = Mock(side_effect=unproven)
            self.assertFalse(sampler.sample(force=True).measurement_retryable)

    def test_refresh_does_not_bypass_claimed_live_outsider_or_known_required_pid(self):
        import managed_memory_inventory as inventory
        for required_helper in (False, True):
            with self.subTest(required_helper=required_helper):
                calls = []
                def provider(_root, within_window):
                    within_window(); calls.append(None)
                    pids = (10, 11, 12) if len(calls) == 1 else (10, 11)
                    rows = {pid: inventory.NumericProcessRow(pid, 1 if pid == 10 else 10, 100,
                        f"darwin:{90 + pid}:1") for pid in pids}
                    # PID12 remains genuinely present outside the accepted family.
                    return inventory.ObservationPass(rows, frozenset((10, 11, 12)))
                def observe():
                    frame = inventory.observe_managed_memory(10,
                        required_pids=(10, 11, 12) if required_helper else (10, 11), pass_provider=provider)
                    return ProcessTable({pid: ProcessRow(pid, row.parent_pid, row.rss_bytes, row.birth_token)
                        for pid, row in frame.rows.items()}, present_pids=frame.present_pids)
                custody = replace(self.custody_frame(1), owners={"jem": {11: "darwin:101:1", 12: "darwin:102:1"}})
                sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
                    provider=observe, owner_inventory_provider=lambda: custody)
                with patch.object(inventory, "_darwin_pass", provider): result = sampler.sample(force=True)
                self.assertFalse(result.verified)
                self.assertIsNone(result.rss_bytes)
                self.assertFalse(result.measurement_retryable)
                self.assertIn("a required managed process is absent" if required_helper
                    else "a published helper remains present outside its attributable family", result.error)
                self.assertEqual(len(calls), 2 if required_helper else 4)

    def test_trusted_app_root_sums_only_main_renderer_gpu_and_owned_children(self):
        table = parse_posix_process_table(b"1 0 100\n10 1 1000\n11 10 2000\n12 10 3000\n13 11 4000\n20 1 99999\n21 20 99999\n")
        result = managed_family_sample(table, 10, 11, "managed-app-process-family")
        self.assertEqual(result.rss_bytes, 10_000 * 1024)
        self.assertEqual(result.worker_rss_bytes, 2000 * 1024)
        self.assertEqual(result.process_count, 4)
        with self.assertRaisesRegex(ValueError, "ancestor"):
            managed_family_sample(table, 20, 11, "managed-app-process-family")

    def test_standalone_default_never_uses_the_terminal_shell_as_owner(self):
        table = parse_posix_process_table(b"1 0 1\n5 1 99999\n10 5 1000\n11 10 2000\n12 5 99999\n")
        with patch.dict("os.environ", {}, clear=True):
            sampler = ManagedProcessMemorySampler(worker_pid=10, provider=lambda: table)
            self.assertEqual(sampler.root_pid, 10)
            self.assertEqual(sampler.sample().rss_bytes, 3000 * 1024)

    def test_windows_style_native_reader_queries_only_owned_ids(self):
        rss = Mock(side_effect=lambda pid: {10: 100, 11: 200}[pid])
        table = ProcessTable({pid: ProcessRow(pid, parent, None) for pid, parent in ((1, 0), (10, 1), (11, 10), (20, 1))}, rss)
        result = managed_family_sample(table, 10, 11, "managed-app-process-family")
        self.assertEqual(result.rss_bytes, 300)
        self.assertEqual({call.args[0] for call in rss.call_args_list}, {10, 11})

    def test_cache_and_measurement_failures_are_explicit_not_zero_residency(self):
        clock = [0.0]
        provider = Mock(return_value=parse_posix_process_table(b"10 1 100\n11 10 200\n"))
        sampler = ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", provider=provider, now=lambda: clock[0])
        self.assertFalse(sampler.sample().cached)
        clock[0] = 0.5
        cached = sampler.sample()
        self.assertTrue(cached.cached)
        self.assertEqual(cached.sample_age_seconds, 0.5)
        provider.assert_called_once()
        forced = sampler.sample(force=True)
        self.assertFalse(forced.cached)
        self.assertEqual(provider.call_count, 2)
        clock[0] = 1.6; provider.side_effect = OSError("fixture inaccessible")
        failure = sampler.sample()
        self.assertFalse(failure.verified)
        self.assertIsNone(failure.rss_bytes)
        for invalid in ("", "0", "-1", "x", "9" * 5000):
            self.assertFalse(ManagedProcessMemorySampler(worker_pid=11, owner_pid=invalid, provider=provider).sample().verified)

    def test_existing_native_cgroup_bound_is_credited_only_for_every_sampled_member(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            proc, groups = root / "proc", root / "cgroup"
            for pid in (10, 11, 12):
                path = proc / str(pid)
                path.mkdir(parents=True)
                (path / "cgroup").write_text("0::/omni\n", encoding="ascii")
            (groups / "omni").mkdir(parents=True)
            (groups / "omni" / "memory.max").write_text("1024", encoding="ascii")
            args = dict(root_pid=10, worker_pid=11, member_pids=(10, 11, 12),
                platform_name="linux", proc_root=proc, cgroup_root=groups)
            capped = native_family_memory_containment(2048, **args)
            self.assertTrue(capped["selectedCeilingNativeBounded"])
            self.assertFalse(capped["hardRssIsolation"])
            self.assertFalse(native_family_memory_containment(512, **args)["selectedCeilingNativeBounded"])
            (proc / "12" / "cgroup").write_text("0::/other\n", encoding="ascii")
            self.assertFalse(native_family_memory_containment(2048, **args)["existingNativeBound"])

    def test_fresh_reservation_and_active_watchdog_pause_then_recover(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ledger = SharedResourceLedger(root / "quota.sqlite3")
            resident = [GIB]
            def current():
                return reading(managed_process_memory_bytes=resident[0], managed_worker_rss_bytes=256 * MIB,
                    managed_memory_verified=True, managed_memory_root_pid=10,
                    managed_memory_sample_started_ns=time.time_ns())
            policy = ResourcePolicy(root, reading_provider=current, system_ram_share_percent=50,
                shared_resource_owner_id="fixture", shared_storage_pool_bytes=10 * GIB, shared_ledger=ledger)
            with patch.object(policy, "readings", wraps=policy.readings) as observed:
                with policy.reserve_ram(MIB, "fixture allocation"):
                    pass
            self.assertTrue(observed.call_args.kwargs["fresh_memory_sample"])
            with policy.active_operation("fixture compute", interval_seconds=0.05):
                self.assertFalse(policy.check_active_pressure("fixture compute")["memoryPressure"])
                resident[0] = 9 * GIB
                for _ in range(50):
                    with policy._active_ram_lock:
                        seen_pressure = bool(policy._active_ram_status and policy._active_ram_status["memoryPressure"])
                    if seen_pressure: break
                    time.sleep(0.01)
                self.assertTrue(seen_pressure)
                recovered = policy.check_active_pressure("fixture compute", reclaim=lambda: resident.__setitem__(0, GIB))
                self.assertFalse(recovered["memoryPressure"])
                resident[0] = 9 * GIB
                for _ in range(50):
                    with policy._active_ram_lock:
                        seen_pressure = bool(policy._active_ram_status and policy._active_ram_status["memoryPressure"])
                    if seen_pressure: break
                    time.sleep(0.01)
                self.assertTrue(seen_pressure)
                with self.assertRaises(NeuralStateResourcePause) as error:
                    policy.check_active_pressure("fixture compute")
                self.assertTrue(error.exception.status["recoverable"])
                self.assertTrue(error.exception.status["activeWatchdog"])
            self.assertEqual(policy._active_ram_watchers, 0)

    def test_manual_and_auto_caps_do_not_raise_for_a_larger_allocation(self):
        for share in (0, 50):
            policy = ResourcePolicy(Path("/fixture"), system_ram_share_percent=share, reading_provider=lambda: reading())
            before = policy.status()
            projected = policy.status(estimated_ram_bytes=10 * GIB)
            self.assertEqual(projected["systemRamBudgetBytes"], before["systemRamBudgetBytes"])
            self.assertEqual(projected["systemRamSharePercent"], before["systemRamSharePercent"])
            self.assertTrue(projected["memoryPressure"])
            self.assertFalse(projected["hardRssIsolation"])
            self.assertFalse(projected["osPhysicalPagePinning"])

    def test_family_not_worker_alone_governs_training_and_admission(self):
        data = reading(managed_process_memory_bytes=7 * GIB, managed_worker_rss_bytes=256 * MIB,
            managed_memory_verified=True, managed_memory_scope="managed-app-process-family", managed_memory_process_count=4)
        policy = ResourcePolicy(Path("/fixture"), system_ram_share_percent=50, reading_provider=lambda: data)
        projected = policy.status(estimated_ram_bytes=GIB)
        self.assertTrue(projected["memoryPressure"])
        self.assertEqual(projected["admissionResidentMemoryBytes"], 7 * GIB)
        self.assertEqual(projected["processMemoryBytes"], 256 * MIB)
        self.assertEqual(projected["projectedProcessMemoryBytes"], 8 * GIB)
        self.assertIn("double-counted", projected["memoryAccountingBasis"])
        plan = policy.training_plan(max_window_tokens=4096, requested_batch_size=1,
            requested_gradient_accumulation=1, trainable_parameter_bytes=0, activation_bytes_per_token=MIB)
        self.assertEqual(plan["memory"]["ramHeadroomBytes"], 512 * MIB)

    def test_worker_footprint_floor_and_unknown_residency_are_conservative(self):
        data = reading(process_memory_bytes=2 * GIB, managed_process_memory_bytes=3 * GIB,
            managed_worker_rss_bytes=GIB, managed_memory_verified=True)
        policy = ResourcePolicy(Path("/fixture"), reading_provider=lambda: data)
        self.assertEqual(policy.status()["admissionResidentMemoryBytes"], 4 * GIB)
        for data in (reading(process_memory_bytes=None, process_peak_memory_bytes=2 * GIB),
                     reading(process_memory_bytes=None), reading(managed_memory_verified=False)):
            policy = ResourcePolicy(Path("/fixture"), reading_provider=lambda: data)
            status = policy.status(estimated_ram_bytes=MIB)
            self.assertTrue(status["memoryPressure"])
            self.assertFalse(status["ramAdmissionVerified"])
            self.assertNotEqual(status["projectedProcessMemoryBytes"], MIB)
            plan = policy.training_plan(max_window_tokens=4096, requested_batch_size=1,
                requested_gradient_accumulation=1, trainable_parameter_bytes=0, activation_bytes_per_token=MIB)
            self.assertTrue(plan["pauseBeforeStep"])
            self.assertEqual(plan["admittedWindowTokens"], 0)

    def test_policy_production_readings_consumes_real_sampler_result_without_any_probe(self):
        policy = ResourcePolicy(Path("/fixture"), include_accelerator_memory=False)
        sample = ManagedMemorySample(900 * MIB, 100 * MIB, 10, 4, True, "managed-app-process-family", sample_duration_ms=2.5)
        fake_sampler = Mock(); fake_sampler.sample.return_value = sample
        with patch(PACKAGE + ".offload.shutil.disk_usage", return_value=type("Disk", (), {"total": 500 * GIB, "free": 300 * GIB})()), \
             patch(PACKAGE + ".offload._mac_memory", return_value=(16 * GIB, 13 * GIB)), \
             patch(PACKAGE + ".offload._linux_memory", return_value=(16 * GIB, 13 * GIB)), \
             patch(PACKAGE + ".offload._windows_memory", return_value=(16 * GIB, 13 * GIB)), \
             patch(PACKAGE + ".offload._fallback_memory", return_value=(16 * GIB, 13 * GIB)), \
             patch(PACKAGE + ".offload._process_memory", return_value=(100 * MIB, 200 * MIB)), \
             patch(PACKAGE + ".offload.default_managed_process_sampler", return_value=fake_sampler):
            status = policy.status()
            fake_sampler.sample.return_value = ManagedMemorySample(None, None, 10, 0, False, "managed-app-process-family",
                error="managed process family residency unavailable (main-owner-inventory); admission must pause")
            failed = policy.status()
            fake_sampler.sample.return_value = replace(fake_sampler.sample.return_value, measurement_retryable=True)
            transient = policy.status()
            with self.assertRaisesRegex(NeuralStateResourcePause, "main-owner-inventory"):
                policy.reserve_ram(1, "fixture admission")
        self.assertEqual(status["admissionResidentMemoryBytes"], 900 * MIB)
        self.assertEqual(status["managedMemorySampleDurationMs"], 2.5)
        self.assertIsNone(status["managedMemoryError"])
        self.assertIn("main-owner-inventory", failed["managedMemoryError"])
        self.assertTrue(failed["memoryPressure"])
        self.assertFalse(failed["ramAdmissionVerified"])
        self.assertFalse(failed["managedMemoryRetryable"])
        self.assertTrue(transient["managedMemoryRetryable"])
        self.assertFalse(transient["ramAdmissionVerified"])

    def test_existing_cached_activity_and_core_headroom_do_not_erase_family_pressure(self):
        status = {"availableMemoryBytes": 12 * GIB, "ramReserveBytes": GIB,
            "systemRamBudgetBytes": 4 * GIB, "processMemoryBytes": 128 * MIB,
            "admissionResidentMemoryBytes": 5 * GIB, "ramAdmissionVerified": True}
        pager = WorkingAttentionPager.__new__(WorkingAttentionPager)
        pager._state_lock = threading.RLock()
        pager.resource_policy = Mock(); pager._policy_snapshot = status
        pager._policy_at = 0.0
        with patch(PACKAGE + ".working_attention_paging.time.monotonic", return_value=0.1):
            self.assertTrue(pager._resource_status(MIB)["memoryPressure"])
        budget = shared_native_residency_budget(status, baseline_bytes=128 * MIB)
        self.assertEqual(budget["liveCoreHotBytes"], 0)
        self.assertEqual(budget["measuredBaselineBytes"], 4 * GIB)
        status.update(admissionResidentMemoryBytes=128 * MIB, ramAdmissionVerified=False)
        with patch(PACKAGE + ".working_attention_paging.time.monotonic", return_value=0.1):
            self.assertTrue(pager._resource_status(0)["memoryPressure"])

    def test_family_baseline_is_not_repromised_to_each_ram_subpool(self):
        snapshot = {"systemRamBudgetBytes": 8 * GIB, "availableSafeRamBytes": 12 * GIB,
            "processMemoryBytes": GIB, "admissionResidentMemoryBytes": 3 * GIB}
        budget = shared_native_residency_budget(snapshot, baseline_bytes=GIB)
        self.assertEqual(budget["measuredBaselineBytes"], 3 * GIB)
        self.assertEqual(budget["otherManagedProcessResidentBytes"], 2 * GIB)
        self.assertEqual(sum(budget[key] for key in ("corePartitionBytes", "workingActivityPartitionBytes", "trainingTransferPartitionBytes")), 5 * GIB)


if __name__ == "__main__":
    unittest.main()
