"""AST boundaries and injected numeric libproc fixtures; no real OS/model probes."""
import ast
import ctypes
import errno
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = (Path(__file__).resolve().parents[2] / "engine")
SPEC = importlib.util.spec_from_file_location("managed_inventory_contract", ROOT / "managed_memory_inventory.py")
M = importlib.util.module_from_spec(SPEC); sys.modules[SPEC.name] = M; SPEC.loader.exec_module(M)


class NumericDarwin:
    def __init__(self, mode="exit", failed_pid=12):
        self.mode, self.failed_pid = mode, failed_pid
        self.alive, self.queries = {10, 11, 12}, {}
        self.root_reads = self.presence_reads = 0
    def proc_listpids(self, flavor, parent, buffer, _size):
        if flavor == 1:
            self.presence_reads += 1
            if self.mode == "between-passes" and self.presence_reads == 3: self.alive.remove(12)
            values = self.alive - {self.failed_pid} if self.mode == "presence-gap" else self.alive
        else: values = (self.alive - {10}) if parent == 10 else set()
        for index, pid in enumerate(sorted(values)): buffer[index] = pid
        return len(values) * ctypes.sizeof(ctypes.c_int)
    def proc_pidinfo(self, pid, _flavor, _argument, pointer, size):
        if pid == 10 and self.mode == "partial-exits":
            self.failed_pid = 12 + self.root_reads
            self.alive.add(self.failed_pid)
        self.queries[pid] = self.queries.get(pid, 0) + 1
        if pid == 10: self.root_reads += 1
        if pid == self.failed_pid and self.mode not in {"between-passes", "presence-gap"}:
            if self.mode in {"exit", "permission", "partial-exits"}: self.alive.discard(pid)
            ctypes.set_errno(errno.EPERM if self.mode == "permission" else 0 if self.mode == "zero-present" else errno.ESRCH)
            return size - 1 if self.mode == "short" else 0
        info = pointer._obj
        info.bsd.pid, info.bsd.parent_pid = pid, 1 if pid == 10 else 10
        info.bsd.start_seconds, info.bsd.start_microseconds = 1700000000 + pid, 1
        info.task.resident = self.root_reads * 100 if pid == 10 else 200
        if self.mode == "presence-gap" and pid == self.failed_pid:
            self.alive.discard(pid)
            info.task.resident = 0  # A fully read retired child, never an RSS fallback.
        return size


class ManagedInventoryEntrypoint(unittest.TestCase):
    def test_exited_unrequired_child_restarts_complete_passes_without_stale_rss(self):
        library = NumericDarwin()
        with patch.object(M, "_darwin_api", return_value=library):
            result = M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=M._darwin_pass)
        self.assertEqual(set(result.rows), {10, 11})
        self.assertNotIn(12, result.present_pids)
        self.assertEqual(result.rows[10].rss_bytes, 300)
        self.assertEqual(library.root_reads, 3)
        self.assertEqual(library.queries[12], 1)

    def test_unrequired_family_change_between_passes_requires_a_new_complete_pair(self):
        library = NumericDarwin("between-passes")
        with patch.object(M, "_darwin_api", return_value=library):
            result = M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=M._darwin_pass)
        self.assertEqual(set(result.rows), {10, 11})
        self.assertNotIn(12, result.present_pids)
        self.assertEqual(result.rows[10].rss_bytes, 400)
        self.assertEqual(library.root_reads, 4)

    def test_child_born_and_retired_between_presence_reads_requires_a_fresh_complete_pair(self):
        library = NumericDarwin("presence-gap")
        with patch.object(M, "_darwin_api", return_value=library):
            result = M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=M._darwin_pass)
        self.assertEqual(set(result.rows), {10, 11})
        self.assertNotIn(12, result.present_pids)
        self.assertEqual(result.rows[10].rss_bytes, 300)
        self.assertEqual(result.rows[11].rss_bytes, 200)
        self.assertEqual(library.root_reads, 3)
        self.assertEqual(library.queries[12], 1)

    def test_required_presence_gap_is_never_retried_as_a_smaller_family(self):
        for pid in (10, 11, 12):
            with self.subTest(pid=pid):
                library = NumericDarwin("presence-gap", failed_pid=pid)
                with patch.object(M, "_darwin_api", return_value=library):
                    with self.assertRaises(ValueError) as failed:
                        M.observe_managed_memory(10, required_pids=(10, 11, 12), pass_provider=M._darwin_pass)
                self.assertEqual(library.root_reads, 1)
                self.assertFalse(getattr(failed.exception, "measurement_retryable", False))

    def test_presence_gap_cannot_hide_malformed_required_residency_or_identity(self):
        for field in ("rss", "birth"):
            with self.subTest(field=field):
                calls = []
                def provider(_root, within_window):
                    within_window(); calls.append(None)
                    rows = {pid: M.NumericProcessRow(pid, 1 if pid == 10 else 10,
                        -1 if field == "rss" and pid == 10 else 100,
                        "invalid" if field == "birth" and pid == 10 else f"darwin:{1700000000 + pid}:1")
                        for pid in (10, 11, 12)}
                    return M.ObservationPass(rows, frozenset((10, 11)))
                with patch.object(M, "_darwin_pass", provider):
                    with self.assertRaises(ValueError) as failed:
                        M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=provider)
                self.assertEqual(len(calls), 1)
                self.assertFalse(getattr(failed.exception, "measurement_retryable", False))

    def test_persistent_unrequired_presence_gaps_remain_unverified_and_bounded(self):
        calls = []
        def provider(_root, within_window):
            within_window(); calls.append(None)
            rows = {pid: M.NumericProcessRow(pid, 1 if pid == 10 else 10, 100, f"darwin:{1700000000 + pid}:1")
                for pid in (10, 11, 12)}
            return M.ObservationPass(rows, frozenset((10, 11)))
        with patch.object(M, "_darwin_pass", provider):
            with self.assertRaises(ValueError) as failed:
                M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=provider)
        self.assertEqual(len(calls), 3)
        self.assertTrue(failed.exception.measurement_retryable)

    def test_present_zero_errno_pid_permission_and_abi_failures_are_not_retried(self):
        for mode in ("zero-present", "permission", "short"):
            with self.subTest(mode=mode):
                library = NumericDarwin(mode)
                with patch.object(M, "_darwin_api", return_value=library):
                    with self.assertRaisesRegex(OSError, "identity/residency is unavailable"):
                        M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=M._darwin_pass)
                self.assertEqual(library.root_reads, 1)
                self.assertEqual(library.queries[12], 1)

    def test_native_probe_failure_retains_numeric_pid_errno_sizes_and_required_relation(self):
        for mode in ("zero-present", "permission", "short"):
            for pid in (10, 11, 12):
                with self.subTest(mode=mode, pid=pid):
                    library = NumericDarwin(mode, failed_pid=pid)
                    with patch.object(M, "_darwin_api", return_value=library):
                        with self.assertRaises(OSError) as failed:
                            M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=M._darwin_pass)
                    error = failed.exception
                    expected = ctypes.sizeof(M._DarwinInfo)
                    self.assertEqual(getattr(error, "failed_pid", None), pid)
                    self.assertEqual(error.probe_errno, errno.EPERM if mode == "permission" else 0 if mode == "zero-present" else errno.ESRCH)
                    self.assertEqual(error.received_bytes, expected - 1 if mode == "short" else 0)
                    self.assertEqual(error.expected_bytes, expected)
                    self.assertEqual(error.is_root, pid == 10)
                    self.assertEqual(error.is_required, pid in (10, 11))
                    self.assertEqual(error.present, 1 if mode == "zero-present" and pid != 10 else -1)
                    self.assertEqual(library.root_reads, 1)

    def test_enumerated_esrch_descendant_yields_for_reaping_then_reobserves_complete_fresh_pair(self):
        library, waits = NumericDarwin("present"), []
        def reap(delay):
            waits.append(delay); library.alive.remove(12)
        with patch.object(M, "_darwin_api", return_value=library), patch.object(M.time, "sleep", side_effect=reap):
            result = M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=M._darwin_pass)
        self.assertEqual(set(result.rows), {10, 11})
        self.assertNotIn(12, result.present_pids)
        self.assertEqual(result.rows[10].rss_bytes, 300)
        self.assertEqual(library.root_reads, 3)
        self.assertEqual(library.queries[12], 1)
        self.assertEqual(waits, [.005])

    def test_persistent_enumerated_esrch_descendant_is_never_dropped_or_accepted(self):
        library, waits = NumericDarwin("present"), []
        with patch.object(M, "_darwin_api", return_value=library), patch.object(M.time, "sleep", side_effect=waits.append):
            with self.assertRaises(OSError) as failed:
                M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=M._darwin_pass)
        self.assertEqual(failed.exception.failed_pid, 12)
        self.assertEqual(failed.exception.present, 1)
        self.assertEqual(library.root_reads, 3)
        self.assertEqual(library.queries[12], 3)
        self.assertEqual(waits, [.005, .01])

    def test_enumerated_esrch_required_root_or_worker_never_gains_a_retry(self):
        for pid in (10, 11):
            with self.subTest(pid=pid):
                library = NumericDarwin("present", failed_pid=pid)
                with patch.object(M, "_darwin_api", return_value=library), patch.object(M.time, "sleep") as wait:
                    with self.assertRaises(OSError):
                        M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=M._darwin_pass)
                self.assertEqual(library.root_reads, 1)
                wait.assert_not_called()

    def test_required_root_or_worker_disappearance_cannot_be_retried_as_a_smaller_family(self):
        for pid in (10, 11):
            with self.subTest(pid=pid):
                library = NumericDarwin(failed_pid=pid)
                with patch.object(M, "_darwin_api", return_value=library):
                    with self.assertRaises((OSError, ValueError)):
                        M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=M._darwin_pass)
                self.assertEqual(library.root_reads, 1)

    def test_persistent_topology_churn_is_bounded_to_three_complete_attempts(self):
        calls = []
        def provider(_root, within_window):
            within_window(); calls.append(None)
            rows = {pid: M.NumericProcessRow(pid, 1 if pid == 10 else 10, 100, f"darwin:{1700000000 + pid}:1")
                for pid in ((10, 11, 12) if len(calls) % 2 else (10, 11))}
            return M.ObservationPass(rows, frozenset(rows))
        with patch.object(M, "_darwin_pass", provider):
            with self.assertRaisesRegex(ValueError, "family changed during observation") as failed:
                M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=provider, now=lambda: 0.)
        self.assertEqual(len(calls), 6)
        self.assertTrue(failed.exception.measurement_retryable)

    def test_added_unrequired_child_is_included_with_nonzero_rss_after_a_fresh_complete_pair(self):
        for original in ((10, 11), (10, 11, 12)):
            with self.subTest(original=original):
                calls = []
                def provider(_root, within_window):
                    within_window(); calls.append(None)
                    pids = original if len(calls) == 1 else (10, 11, 13)
                    rows = {pid: M.NumericProcessRow(pid, 1 if pid == 10 else 10,
                        100 * len(calls) if pid == 10 else 4096 if pid == 13 else 200,
                        f"darwin:{1700000000 + pid}:1") for pid in pids}
                    return M.ObservationPass(rows, frozenset(rows))
                with patch.object(M, "_darwin_pass", provider):
                    frame = M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=provider)
                self.assertEqual(set(frame.rows), {10, 11, 13})
                self.assertEqual(frame.rows[13].rss_bytes, 4096)
                self.assertEqual(sum(row.rss_bytes for row in frame.rows.values()), 4696)
                self.assertEqual(len(calls), 4)

    def test_topology_refresh_never_marks_required_identity_or_absence_retryable(self):
        for invalid in ("required-birth", "required-missing"):
            with self.subTest(invalid=invalid):
                calls = []
                def provider(_root, within_window):
                    within_window(); calls.append(None)
                    pids = (10, 11, 12) if len(calls) == 1 else (10, 13) if invalid == "required-missing" else (10, 11, 13)
                    rows = {pid: M.NumericProcessRow(pid, 1 if pid == 10 else 10, 100,
                        "darwin:999:1" if pid == 11 and len(calls) == 2 and invalid == "required-birth"
                        else f"darwin:{1700000000 + pid}:1") for pid in pids}
                    return M.ObservationPass(rows, frozenset(rows))
                with patch.object(M, "_darwin_pass", provider):
                    with self.assertRaises(ValueError) as failed:
                        M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=provider)
                self.assertFalse(getattr(failed.exception, "measurement_retryable", False))
                self.assertEqual(len(calls), 2)

    def test_stale_union_presence_discards_old_pair_and_requires_complete_post_reap_frames(self):
        calls = []
        def provider(_root, within_window):
            within_window(); calls.append(None)
            pids = (10, 11, 12) if len(calls) == 1 else (10, 11)
            rows = {pid: M.NumericProcessRow(pid, 1 if pid == 10 else 10,
                len(calls) * 100 if pid == 10 else 200, f"darwin:{1700000000 + pid}:1") for pid in pids}
            presence = frozenset((10, 11, 12)) if len(calls) <= 2 else frozenset(rows)
            return M.ObservationPass(rows, presence)
        with patch.object(M, "_darwin_pass", provider):
            frame = M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=provider)
        self.assertEqual(set(frame.rows), {10, 11})
        self.assertNotIn(12, frame.present_pids)
        self.assertEqual(frame.rows[10].rss_bytes, 400)
        self.assertEqual(len(calls), 4)

    def test_reobservations_share_the_original_one_second_deadline(self):
        clock, calls = [0.], []
        def provider(_root, within_window):
            within_window(); clock[0] += .3; calls.append(None)
            pids = (10, 11, 12) if len(calls) == 1 else (10, 11)
            rows = {pid: M.NumericProcessRow(pid, 1 if pid == 10 else 10, 100, f"darwin:{1700000000 + pid}:1") for pid in pids}
            return M.ObservationPass(rows, frozenset(rows))
        with patch.object(M, "_darwin_pass", provider):
            with self.assertRaisesRegex(OSError, "bounded deadline"):
                M.observe_managed_memory(10, required_pids=(10, 11), pass_provider=provider, now=lambda: clock[0])
        self.assertEqual(len(calls), 4)

    def test_packaged_dispatch_exits_before_neural_imports(self):
        worker = ast.parse((ROOT / "worker.py").read_text(encoding="utf8"))
        dispatch = [index for index, node in enumerate(worker.body)
                    if isinstance(node, ast.If) and any(isinstance(child, ast.Constant)
                        and child.value == "--managed-memory-inventory" for child in ast.walk(node.test))]
        self.assertEqual(len(dispatch), 1)
        branch = worker.body[dispatch[0]]
        self.assertTrue(any(isinstance(node, ast.ImportFrom) and node.module == "managed_memory_inventory"
                            for node in branch.body))
        self.assertTrue(any(isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                            and isinstance(node.exc.func, ast.Name) and node.exc.func.id == "SystemExit"
                            for node in branch.body))
        neural = [index for index, node in enumerate(worker.body)
                  if isinstance(node, ast.Import) and any(alias.name == "torch" for alias in node.names)]
        self.assertTrue(neural)
        self.assertLess(dispatch[0], neural[0])

    def test_inventory_module_has_no_neural_or_process_memory_dependency(self):
        module = ast.parse((ROOT / "managed_memory_inventory.py").read_text(encoding="utf8"))
        imported = []
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                imported.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append((node.module or "").split(".")[0])
        self.assertFalse(set(imported) & {"torch", "omni_core", "process_memory_helper", "worker"})
        self.assertLessEqual(set(imported), {"__future__", "ctypes", "errno", "json", "os", "re", "sys", "time", "types",
                                           "dataclasses", "functools", "pathlib", "typing"})


if __name__ == "__main__":
    unittest.main()
