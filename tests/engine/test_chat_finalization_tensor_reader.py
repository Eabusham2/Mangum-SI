"""Actual bounded CPU/MPS byte reads with inert privately issued requests.

Real ResourcePolicy/SQLite custody; controlled RAM readings, no OS pressure or
whole-host qualification claim. No Brain/Decoder constructor, generation,
training, provider or save/finalization pipeline is executed.
"""
from contextlib import ExitStack
import hashlib
import importlib
import os
import platform
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_unbounded_generation import PACKAGE, offload, ledger_module, model, brain_module


R = importlib.import_module(PACKAGE + ".chat_finalization_tensor_reader")
C = importlib.import_module(PACKAGE + ".chat_finalization")
O = importlib.import_module(PACKAGE + ".chat_output_custody")
D = importlib.import_module(PACKAGE + ".device_resources")


class FinalizationReaderCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        self.stack.enter_context(patch.object(model.OmniDecoder, "__init__", side_effect=AssertionError("full decoder forbidden")))
        self.stack.enter_context(patch.object(brain_module.AdaptiveBrain, "__init__", side_effect=AssertionError("full brain forbidden")))
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-finalization-bytes-")))
        reading = offload.ResourceReading(32 * offload.GIB, 30 * offload.GIB, offload.MIB,
            128 * offload.GIB, 100 * offload.GIB)
        self.ledger = ledger_module.SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = offload.ResourcePolicy(root, reading_provider=lambda: reading,
            shared_resource_owner_id="source-fixture", shared_storage_pool_bytes=offload.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.brain = SimpleNamespace(brain_id="source-fixture", resource_policy=self.policy,
            device=torch.device("cpu"), decoder=SimpleNamespace(last_generation_stop_reason="complete"))
        self.worker = SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            _active_request=("chat", "actual-reader-request"), _active_request_lock=threading.Lock())
        self.issue_scope()
        self.readers, self.cursors = [], []
        self.stack.callback(self.close_readers)

    def issue_scope(self):
        self.scope = O.issue_chat_output_request(self.worker, self.brain, "actual-reader-request",
            turn_id="original-turn", input_sha256="a" * 64)

    def close_readers(self):
        for cursor in self.cursors: cursor.close()
        for reader in self.readers: reader.close()
        if self.scope.source_reader is not None: self.scope.source_reader.close()

    def reader(self):
        reader = R.FinalizationSourceReader.for_request(self.scope)
        if reader not in self.readers: self.readers.append(reader)
        return reader

    def cursor(self, *, cue=None):
        context = dict.fromkeys(C.FINAL_FIELDS)
        context.update(turn_id="original-turn", clean="tiny source", input_sha256="a" * 64,
            generated=torch.tensor([[1, 100, 68, 69]], dtype=torch.long, device=self.brain.device),
            prompt_ids=torch.tensor([[1, 100]], dtype=torch.long, device=self.brain.device),
            before_parameters=object(), proposed_actions=[], entropies=[.5, .5], cue=cue)
        cursor = C.capture_chat_finalization_cursor(self.brain, context)
        self.cursors.append(cursor)
        return cursor

    def rows(self):
        with self.ledger._transaction() as db:
            return db.execute("SELECT state,bytes FROM leases WHERE kind='ram'").fetchall()

    def mps(self):
        self.scope.leave()  # An issued scope cannot change its device manager.
        self.policy.execution_device = "mps"
        self.brain.device = torch.device("mps")
        self.policy.device_resources = D.DeviceResourceManager({"version": 1, "allocations": [],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}, policy=self.policy)
        self.issue_scope()

    def test_actual_request_owns_prepaid_window_before_first_callback_and_allocation(self):
        reserve, calls = self.policy.reserve_ram, []
        def admitted(size, purpose):
            reader = self.scope.source_reader
            self.assertIs(type(reader), R.FinalizationSourceReader)
            self.assertIs(reader.require_owner(self.scope), reader)
            with self.assertRaisesRegex(RuntimeError, "active"):
                reader.close()
            calls.append((size, purpose)); return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", admitted):
            reader = self.reader()
        self.assertIs(self.scope.source_reader, reader)
        self.assertEqual(calls, [(R.WORKSPACE_BYTES, "original chat bounded tensor-source reader")])
        self.assertEqual(tuple(reader._buffer.shape), (R.CHUNK_BYTES,))
        self.assertEqual(self.rows(), [("pending", R.WORKSPACE_BYTES)])
        self.assertIs(self.reader(), reader)

    def test_cpu_exact_multichunk_bytes_scalars_empty_and_no_second_admission(self):
        reader = self.reader()
        values = [torch.arange(R.CHUNK_BYTES + 37, dtype=torch.int64), torch.tensor(2.5),
            torch.empty((0, 3)), torch.tensor([True, False]), torch.tensor([-2, 3], dtype=torch.int8),
            torch.tensor([-3, 7], dtype=torch.int16), torch.tensor([4, -9], dtype=torch.int32),
            torch.tensor([.25, -.5], dtype=torch.float16), torch.tensor([.75], dtype=torch.bfloat16),
            torch.tensor([.125], dtype=torch.float64)]
        cursor = self.cursor(cue=values); reader.bind_sources(cursor)
        expected = [hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for value in values]
        pointer = reader._buffer.data_ptr()
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("late RAM callback")), \
                patch.object(self.policy, "require_device", side_effect=AssertionError("late device callback")), \
                patch.object(torch, "empty", side_effect=AssertionError("new tensor allocation")), \
                patch.object(torch.Tensor, "cpu", side_effect=AssertionError("whole CPU transfer")), \
                patch.object(torch.Tensor, "clone", side_effect=AssertionError("whole clone")):
            with reader.read_scope(cursor):
                self.assertEqual([reader.digest(value) for value in values], expected)
        self.assertEqual(reader._buffer.data_ptr(), pointer)
        self.assertEqual(self.rows(), [("pending", R.WORKSPACE_BYTES)])

    def test_data_alias_mutation_is_reread_even_without_a_version_or_pointer_change(self):
        reader = self.reader(); cursor = self.cursor(); reader.bind_sources(cursor)
        source = cursor.generated
        with reader.read_scope(cursor): before = reader.digest(source)
        version, pointer = source._version, source.data_ptr()
        source.data[0, -1] = 99
        self.assertEqual((source._version, source.data_ptr()), (version, pointer))
        with reader.read_scope(cursor): self.assertNotEqual(reader.digest(source), before)

    def test_output_callback_cannot_modify_data_alias_retire_or_reenter_read_scope(self):
        reader = self.reader(); cursor = self.cursor(); reader.bind_sources(cursor)
        source = cursor.generated
        with reader.read_scope(cursor): before = reader.digest(source)
        with reader.admission_guard(cursor):
            with self.assertRaisesRegex(RuntimeError, "read-only"):
                source.data.add_(1)
            with self.assertRaisesRegex(RuntimeError, "active"):
                reader.close()
            with self.assertRaisesRegex(RuntimeError, "reenter"):
                with reader.admission_guard(cursor): pass
            with reader.read_scope(cursor): self.assertEqual(reader.digest(source), before)

    def test_raw_dispatch_bypass_mutation_cannot_be_labeled_preserved_output_pressure(self):
        reader = self.reader(); cursor = self.cursor(); reader.bind_sources(cursor)
        cause = offload.NeuralStateResourcePause("controlled output denial", {"fixture": True})
        version = cursor.generated._version
        with self.assertRaisesRegex(ValueError, "raw tensor bytes changed") as changed:
            with reader.admission_guard(cursor):
                with torch._C._DisableTorchDispatch(): cursor.generated.data.fill_(123)
                raise cause
        self.assertIs(changed.exception.operation_error, cause)
        self.assertEqual(cursor.generated._version, version)

    def test_actual_output_reservation_denial_leaves_same_source_and_prepaid_lease(self):
        reader = self.reader(); cursor = self.cursor(); reader.bind_sources(cursor)
        reserve = self.policy.reserve_ram
        def pressure(size, purpose):
            if purpose == "controlled output callback":
                raise offload.NeuralStateResourcePause("controlled denied output", {"fixture": True})
            return reserve(size, purpose)
        with reader.read_scope(cursor): before = reader.digest(cursor.generated)
        with patch.object(self.policy, "reserve_ram", pressure), \
                self.assertRaisesRegex(offload.NeuralStateResourcePause, "controlled denied output"):
            with reader.admission_guard(cursor): self.policy.reserve_ram(123, "controlled output callback")
        with reader.read_scope(cursor): self.assertEqual(reader.digest(cursor.generated), before)
        self.assertEqual(self.rows(), [("pending", R.WORKSPACE_BYTES)])

    def test_streamed_inventory_has_no_tensor_count_cap_or_per_leaf_identity_table(self):
        reader = self.reader()
        values = [torch.tensor(index) for index in range(513)]
        cursor = self.cursor(cue=values)
        reader.bind_sources(cursor)
        self.assertFalse(hasattr(reader, "_records")); self.assertFalse(hasattr(reader, "_bindings"))
        with reader.read_scope(cursor):
            self.assertEqual(reader.digest(values[-1]), hashlib.sha256(values[-1].reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
        self.assertEqual(self.rows(), [("pending", R.WORKSPACE_BYTES)])

    def test_inventory_removal_before_alias_write_and_foreign_digest_are_rejected(self):
        reader = self.reader(); cue = torch.tensor([.5]); cursor = self.cursor(cue=cue); reader.bind_sources(cursor)
        with reader.read_scope(cursor), self.assertRaisesRegex(ValueError, "foreign undeclared"):
            reader.digest(torch.tensor([.5]))
        with self.assertRaisesRegex(ValueError, "closure changed"):
            with reader.admission_guard(cursor):
                cursor.context["cue"] = None
                cue.data.fill_(3)
        self.assertEqual(cue.item(), .5)

    def test_forged_request_cursor_unknown_dtype_and_wrong_device_are_refused(self):
        with self.assertRaisesRegex(ValueError, "privately issued"):
            R.FinalizationSourceReader.for_request(object.__new__(O.ChatOutputRequest))
        reader = self.reader()
        with self.assertRaisesRegex(ValueError, "issued cursor"):
            reader.bind_sources(object.__new__(C.NativeChatFinalizationCursor))
        with self.assertRaisesRegex(ValueError, "supported strided"):
            R._binding(torch.tensor([1 + 2j]), torch.device("cpu"))
        self.brain.device = torch.device("mps")
        with self.assertRaisesRegex(ValueError, "device/RCC policy"):
            reader.require()

    def test_failed_release_keeps_window_and_exact_charge_for_retry(self):
        reader = self.reader(); cursor = self.cursor(); reader.bind_sources(cursor)
        lease, pointer = reader._lease, reader._buffer.data_ptr()
        with patch.object(lease, "release", side_effect=OSError("controlled release refusal")), \
                self.assertRaisesRegex(OSError, "release refusal") as failed:
            reader.close()
        self.assertIs(failed.exception.retirement_owner, reader)
        self.assertEqual(reader._buffer.data_ptr(), pointer)
        self.assertEqual(self.rows(), [("pending", R.WORKSPACE_BYTES)])
        reader.retry_cleanup(); reader.close()
        self.assertIsNone(reader._buffer); self.assertEqual(self.rows(), [])

    def test_initial_allocation_failure_keeps_retryable_request_cleanup_custody(self):
        with patch.object(torch, "empty", side_effect=MemoryError("controlled byte-window failure")), \
                self.assertRaisesRegex(MemoryError, "byte-window failure"):
            self.reader()
        self.assertIs(type(self.scope.source_reader), R.FinalizationSourceReader)
        self.assertEqual(self.scope.source_reader._state, "closed")
        self.assertEqual(self.rows(), [])

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable; not qualified")
    def test_actual_mps_strided_byte_readback_is_prepaid_bounded_and_observes_raw_edits(self):
        self.mps(); reader = self.reader()
        base = torch.arange(30000, dtype=torch.float32, device="mps").reshape(100, 300)
        values = [base, base.t(), base[1:4, 2::3], base[:0], torch.tensor(.25, device="mps")]
        cursor = self.cursor(cue=values); reader.bind_sources(cursor)
        expected = [hashlib.sha256(value.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for value in values]
        pointer = reader._buffer.data_ptr()
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("late RAM callback")), \
                patch.object(self.policy, "require_device", side_effect=AssertionError("late device callback")), \
                patch.object(torch, "empty", side_effect=AssertionError("new CPU/GPU Tensor")), \
                patch.object(torch.Tensor, "cpu", side_effect=AssertionError("whole GPU readback")), \
                patch.object(torch.Tensor, "clone", side_effect=AssertionError("whole GPU clone")):
            with reader.read_scope(cursor): self.assertEqual([reader.digest(value) for value in values], expected)
        self.assertEqual(reader._buffer.data_ptr(), pointer)
        version, address = cursor.generated._version, cursor.generated.data_ptr()
        with reader.read_scope(cursor): before = reader.digest(cursor.generated)
        cursor.generated.data[0, -1] = 77
        self.assertEqual((cursor.generated._version, cursor.generated.data_ptr()), (version, address))
        with reader.read_scope(cursor): self.assertNotEqual(reader.digest(cursor.generated), before)
        with reader.admission_guard(cursor), self.assertRaisesRegex(RuntimeError, "read-only"):
            cursor.generated.data.zero_()

    def test_cuda_unavailable_is_explicitly_not_qualified_not_a_cpu_substitution(self):
        if torch.cuda.is_available(): self.skipTest("actual CUDA available; a real CUDA qualification is required")
        with self.assertRaisesRegex(R.FinalizationReadNotQualified, "CUDA.*not qualified"):
            R._canonical_device("cuda:0")

    @unittest.skipUnless(torch.backends.mps.is_available() and platform.system() == "Darwin"
        and platform.machine().lower() in ("arm64", "aarch64"), "actual unified MPS unavailable; not qualified")
    def test_legacy_unified_mps_without_manager_reads_original_frontier_under_same_ram_policy(self):
        self.brain.device, self.policy.execution_device = torch.device("mps"), "mps"
        self.assertIsNone(self.policy.device_resources)
        reader = self.reader(); cursor = self.cursor(); reader.bind_sources(cursor)
        self.assertEqual(reader._legacy_budget[1:3], ("mps", "ram:system"))
        expected = hashlib.sha256(cursor.generated.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("late RAM callback")), \
                patch.object(self.policy, "require_device", side_effect=AssertionError("invented GPU manager/grant")):
            with reader.read_scope(cursor): self.assertEqual(reader.digest(cursor.generated), expected)
            with reader.admission_guard(cursor), self.assertRaisesRegex(RuntimeError, "read-only"):
                cursor.generated.data.fill_(123)
        self.assertIsNone(self.policy.device_resources)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 0.)
        self.assertEqual(self.rows(), [("pending", R.WORKSPACE_BYTES)])

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable; not qualified")
    def test_legacy_mps_discrete_or_unknown_device_observation_cannot_borrow_system_ram_permission(self):
        self.brain.device, self.policy.execution_device = torch.device("mps"), "mps"
        topology = importlib.import_module(PACKAGE + ".device_topology")
        observed = topology.collect_device_topology(policy=self.policy, measure=False, native_support={})
        for value in observed["devices"]:
            if value.get("executionDevice") == "mps":
                value["unifiedMemory"], value["memoryGroupId"] = False, "mps:0"
        with patch.object(topology, "collect_device_topology", return_value=observed), \
                self.assertRaisesRegex(R.FinalizationReadNotQualified, "physical unified-device"):
            self.reader()
        self.assertIsNone(self.policy.device_resources); self.assertEqual(self.rows(), [])

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable; not qualified")
    def test_legacy_mps_probe_callback_cannot_substitute_policy_device_owner_or_retire_window(self):
        self.brain.device, self.policy.execution_device = torch.device("mps"), "mps"
        topology = importlib.import_module(PACKAGE + ".device_topology")
        collect = topology.collect_device_topology
        def changed(**options):
            actual = self.scope.source_reader
            with self.assertRaisesRegex(RuntimeError, "active"): actual.close()
            result = collect(**options)
            self.policy.execution_device = "cpu"
            return result
        with patch.object(topology, "collect_device_topology", changed), \
                self.assertRaisesRegex(ValueError, "device/RCC policy"):
            self.reader()
        self.assertEqual(self.rows(), [])


if __name__ == "__main__": unittest.main()
