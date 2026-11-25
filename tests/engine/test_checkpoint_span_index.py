"""Guarded index on the real atomic tensor writer; no brain or training."""
from contextlib import ExitStack
import importlib
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.overrides import TorchFunctionMode

from .test_bounded_tensor_cpu_copy import M


class StopOnSecondDeviceRead(TorchFunctionMode):
    def __init__(self, target, stop):
        self.target, self.stop, self.calls = target, stop, 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        descriptor = getattr(func, "__self__", None)
        if args and args[0] is self.target and getattr(descriptor, "__name__", None) == "device":
            self.calls += 1
            if self.calls == 2:
                raise self.stop
        return func(*args, **(kwargs or {}))


class CheckpointSpanIndexCases(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="omni-save-index-test-")
        self.addCleanup(directory.cleanup)
        self.target = Path(directory.name) / "state.safetensors"
        self.target.write_bytes(b"original committed file")
        self.source = torch.arange(32 * 256, dtype=torch.int64).to(torch.uint8)
        physical = list(range(256))
        random.Random(13).shuffle(physical)
        self.rows = {f"t.{i:03d}": self.source[j * 32:(j + 1) * 32] for i, j in enumerate(physical)}
        self.rows["t.empty"] = self.source[0:0]

    def test_real_save_matches_literal_wire_and_keeps_neighbor_alias_refusal(self):
        class LiteralMapping(dict): pass
        reference = self.target.with_name("literal.safetensors")
        def save(target, values):
            return M.atomic_save_tensors_bounded(target, values, {"name": "café"}, chunk_bytes=16)
        save(reference, LiteralMapping(self.rows))
        save(self.target, self.rows)
        before = reference.read_bytes()
        self.assertEqual(self.target.read_bytes(), before)
        for alias in (self.source[22:27], self.source[31:34], self.source[9:160], self.source[-4:]):
            with self.assertRaisesRegex(ValueError, "share storage"):
                save(self.target, {**self.rows, "z.alias": alias})
            self.assertEqual(self.target.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.target.parent.iterdir()), ["literal.safetensors", "state.safetensors"])

    def test_current_and_late_torch_mode_keep_original_second_device_read_and_stop(self):
        for late in (False, True):
            with self.subTest(late=late), ExitStack() as stack:
                target = self.rows["t.064"]
                stop = InterruptedError("original second device query")
                mode = StopOnSecondDeviceRead(target, stop)
                if late:
                    original = target.data_ptr
                    def late_data_ptr():
                        result = original()
                        stack.enter_context(mode)
                        return result
                    stack.enter_context(patch.object(target, "data_ptr", late_data_ptr))
                else:
                    stack.enter_context(mode)
                with self.assertRaises(InterruptedError) as outcome:
                    M.atomic_save_tensors_bounded(self.target, self.rows)
                self.assertIs(outcome.exception, stop)
                self.assertEqual(mode.calls, 2)
        self.assertEqual(self.target.read_bytes(), b"original committed file")

    def test_late_profiler_still_reaches_original_scan_without_new_profile_probe_events(self):
        target = self.rows["t.064"]
        original = target.data_ptr
        stop = InterruptedError("original overlapping-storage scan")
        def profile(frame, event, arg):
            if frame.f_code is M._SPAN_WRITER_CODE and event == "c_call":
                if arg is sys.getprofile or arg is sys.gettrace:
                    self.fail("new profiler probe must not be directly observable")
                if arg is any:
                    raise stop
        prior = sys.getprofile()
        def late_data_ptr():
            result = original()
            sys.setprofile(profile)
            return result
        try:
            with patch.object(target, "data_ptr", late_data_ptr), self.assertRaises(InterruptedError) as outcome:
                M.atomic_save_tensors_bounded(self.target, self.rows)
        finally:
            sys.setprofile(prior)
        self.assertIs(outcome.exception, stop)
        self.assertEqual(self.target.read_bytes(), b"original committed file")

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires local monitor events")
    def test_local_scan_observer_keeps_literal_entry(self):
        monitor, code = sys.monitoring, M._SPAN_SCAN_CODE
        slot = next((slot for slot in range(6) if monitor.get_tool(slot) is None
            and not monitor.get_events(slot) and not monitor.get_local_events(slot, code)), None)
        if slot is None:
            self.skipTest("no free local monitor slot")
        stop = InterruptedError("local observer on literal generator")
        def callback(*_args): raise stop
        monitor.use_tool_id(slot, "save index fixture")
        monitor.register_callback(slot, monitor.events.PY_START, callback)
        monitor.set_local_events(slot, code, monitor.events.PY_START)
        try:
            with self.assertRaises(InterruptedError) as outcome:
                M.atomic_save_tensors_bounded(self.target, self.rows)
            self.assertIs(outcome.exception, stop)
        finally:
            monitor.set_local_events(slot, code, 0)
            monitor.register_callback(slot, monitor.events.PY_START, None)
            monitor.free_tool_id(slot)
        self.assertEqual(self.target.read_bytes(), b"original committed file")

    def test_optional_index_memory_refusal_reuses_original_source_order(self):
        reference = self.target.with_name("stock.safetensors")
        M.atomic_save_tensors_bounded(reference, self.rows)
        calls, original = [], M._SPAN_BISECT
        def fail_late(*args, **kwargs):
            calls.append(True)
            if len(calls) == 65:
                raise MemoryError("optional index scratch")
            return original(*args, **kwargs)
        with patch.object(M, "bisect_left", fail_late), patch.object(M, "_SPAN_BISECT", fail_late):
            M.atomic_save_tensors_bounded(self.target, self.rows)
        self.assertEqual(len(calls), 65)
        self.assertEqual(self.target.read_bytes(), reference.read_bytes())

    def test_replaced_length_is_not_called_on_optional_ordered_rows(self):
        reference = self.target.with_name("stock.safetensors")
        M.atomic_save_tensors_bounded(reference, self.rows)
        calls = []
        def observed(value):
            # The literal writer only calls this binding on encoded bytes.
            self.assertIs(type(value), bytes)
            calls.append(True)
            return len(value)
        with patch.object(M, "len", observed, create=True):
            M.atomic_save_tensors_bounded(self.target, self.rows)
        self.assertTrue(calls)
        self.assertEqual(self.target.read_bytes(), reference.read_bytes())

    def test_indexed_owned_writer_keeps_actual_file_accounting_until_retirement(self):
        ledger_module = importlib.import_module(M.__package__ + ".shared_resource_ledger")
        directory = self.target.parent
        ledger = ledger_module.SharedResourceLedger(directory / "quota.sqlite3", process_alive=lambda _: True)
        ledger.register_owner("indexed-owned", 1 << 20)
        target = directory.resolve() / "owned.safetensors"
        lease = ledger.reserve("indexed-owned", "spill", 128 << 10)
        lease.bind_path(target)
        publication = M._begin_owned_tensor_publication(target)
        M.atomic_save_tensors_bounded(target, self.rows, spill_lease=lease, _publication=publication, chunk_bytes=23)
        publication.require_published()
        self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
        view = M.BoundedTensorFile(target)
        self.assertEqual(view.specs["t.064"].byte_count, 32)
        publication.close()
        lease.backing_closed()
        lease.release()
        self.assertFalse(target.exists())
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

