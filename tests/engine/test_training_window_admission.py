"""Neural-free measured-budget tests for exhaustive small-window admission."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ENGINE = (Path(__file__).resolve().parents[2] / "engine")
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from omni_core.offload import GIB, MIB, ResourcePolicy, ResourceReading
from omni_core.tokenizer import ByteTokenizer
from omni_core import tokenizer as tokenizer_module


def literal_windows(tokenizer, text, maximum, add_bos=True, add_eos=True):
    raw = text.encode("utf-8")
    total = len(raw) + int(add_bos) + int(add_eos)
    for offset in (0,) if total < 2 else range(0, total - 1, maximum - 1):
        values = []
        for position in range(offset, min(total, offset + maximum)):
            if add_bos and position == 0:
                values.append(tokenizer.bos_id)
            elif add_eos and position == total - 1:
                values.append(tokenizer.eos_id)
            else:
                values.append(int(raw[position - int(add_bos)]) + tokenizer.byte_offset)
        yield values


class TrainingWindowAdmissionFixtures(unittest.TestCase):
    def plan(self, partition, max_window=4096, activation=MIB):
        with tempfile.TemporaryDirectory() as directory:
            reading = ResourceReading(
                total_memory_bytes=8 * GIB,
                available_memory_bytes=7 * GIB,
                process_memory_bytes=128 * MIB,
                disk_total_bytes=200 * GIB,
                disk_free_bytes=180 * GIB,
            )
            policy = ResourcePolicy(Path(directory), reading_provider=lambda: reading)
            return policy.training_plan(
                max_window_tokens=max_window,
                requested_batch_size=1,
                requested_gradient_accumulation=1,
                trainable_parameter_bytes=0,
                activation_bytes_per_token=activation,
                resource_mode="manual",
                manual_ram_budget_bytes=partition,
            )

    def test_a_real_two_token_window_fits_without_forcing_sixty_four(self):
        plan = self.plan(4 * MIB)
        self.assertFalse(plan["pauseBeforeStep"])
        self.assertEqual(plan["windowTokens"], 3)
        self.assertEqual(plan["admittedWindowTokens"], 3)
        self.assertEqual(plan["minimumWindowTokens"], 2)
        self.assertEqual(plan["windowOverlapTokens"], 1)
        self.assertLess(plan["memory"]["allocatorMarginBytes"], 128 * MIB)
        self.assertFalse(plan["coverageConfirmed"])

    def test_exactly_two_tokens_are_supported_and_one_token_pauses(self):
        admitted = self.plan(3 * MIB, max_window=2)
        self.assertFalse(admitted["pauseBeforeStep"])
        self.assertEqual(admitted["admittedWindowTokens"], 2)
        paused = self.plan(2 * MIB)
        self.assertTrue(paused["pauseBeforeStep"])
        self.assertEqual(paused["admittedWindowTokens"], 0)
        self.assertEqual(paused["requestedWindowTokens"], 4096)
        self.assertEqual(paused["maximumAffordableWindowTokens"], 1)

    def test_invalid_label_window_is_rejected_not_silently_enlarged(self):
        with self.assertRaisesRegex(ValueError, "two tokens"):
            self.plan(64 * MIB, max_window=1)

    def test_larger_budget_keeps_preferred_floor_metadata_without_imposing_it(self):
        plan = self.plan(96 * MIB)
        self.assertFalse(plan["pauseBeforeStep"])
        self.assertEqual(plan["preferredWindowTokens"], 64)
        self.assertEqual(plan["windowTokens"], 72)
        self.assertTrue(plan["allSourceBytesVisited"])
        self.assertTrue(plan["labelTargetsCoveredOnce"])

    def test_two_token_unicode_windows_cover_each_target_once(self):
        tokenizer = ByteTokenizer()
        text = "one 🌊 café\nlast"
        wanted = tokenizer.encode(text, add_bos=True, add_eos=True)
        for maximum in (2, 3, 8, 64):
            windows = list(tokenizer.windows(text, maximum))
            actual = windows[0][:1] + [token for window in windows for token in window[1:]]
            self.assertEqual(actual, wanted)
            self.assertTrue(all(2 <= len(window) <= maximum for window in windows))
            for previous, current in zip(windows, windows[1:]):
                self.assertEqual(previous[-1], current[0])
            self.assertEqual(sum(len(window) - 1 for window in windows), len(wanted) - 1)

    def test_window_boundaries_and_optional_specials_are_not_repeated(self):
        tokenizer = ByteTokenizer()
        for text in ("", "x", "xy", "some UTF8 é bytes"):
            for bos, eos in ((True, True), (True, False), (False, True), (False, False)):
                wanted = tokenizer.encode(text, add_bos=bos, add_eos=eos)
                windows = list(tokenizer.windows(text, 2, bos, eos))
                actual = windows[0][:1] + [token for window in windows for token in window[1:]]
                self.assertEqual(actual, wanted)
        with self.assertRaisesRegex(ValueError, "two tokens"):
            list(tokenizer.windows("retained", 1))

    def test_large_window_tensors_keep_literal_ids_and_final_specials(self):
        tokenizer = ByteTokenizer()
        for text in ("é\N{CAT FACE}\0 x" * 2201, "a" * 8191, "a" * 8192, "a" * 8193):
            for maximum in (2047, 2048, 4096, 16384, 32768):
                for bos, eos in ((True, True), (True, False), (False, True), (False, False)):
                    with self.subTest(length=len(text), maximum=maximum, bos=bos, eos=eos):
                        actual = tokenizer.window_tensors(text, torch.device("cpu"), maximum, bos, eos)
                        expected = literal_windows(tokenizer, text, maximum, bos, eos)
                        for tensor, window in zip(actual, expected, strict=True):
                            self.assertEqual(tensor.dtype, torch.int64)
                            self.assertEqual(tensor.tolist(), [window])

    def test_proof_is_fresh_after_yield_and_observed_literal_appends_remain(self):
        tokenizer = ByteTokenizer()
        text, maximum = "é🦊" * 3000, 4096
        actual, expected = tokenizer.windows(text, maximum), literal_windows(tokenizer, text, maximum)
        self.assertEqual(next(actual), next(expected))
        appends, probes, code = [], [], ByteTokenizer.windows.__code__
        def profile(frame, event, arg):
            if frame.f_code is code and event == "c_call":
                if arg is sys.getprofile or arg is sys.gettrace:
                    probes.append(arg)
                if getattr(arg, "__name__", "") == "append":
                    appends.append(True)
        old = sys.getprofile()
        sys.setprofile(profile)
        try:
            self.assertEqual(next(actual), next(expected))
        finally:
            sys.setprofile(old)
        self.assertEqual(len(appends), maximum)
        self.assertEqual(probes, [])
        tokenizer.byte_offset = 19
        self.assertEqual(list(actual), list(expected))

    def test_large_optional_view_refusal_retries_exact_literal_window(self):
        tokenizer = ByteTokenizer()
        text = "é🦊" * 2000
        attempts = []
        def refuse(payload):
            attempts.append(len(payload))
            raise MemoryError("optional view")
        with patch.object(tokenizer_module, "memoryview", refuse, create=True), \
                patch.object(tokenizer_module, "_WINDOW_VIEW", refuse):
            actual = list(tokenizer.windows(text, 4096))
        self.assertEqual(attempts, [len(text.encode("utf-8"))] * 3)
        self.assertEqual(actual, list(literal_windows(tokenizer, text, 4096)))

    def test_a_late_stock_int_does_not_requalify_a_custom_original_total(self):
        tokenizer = ByteTokenizer()
        maximum, text = 4096, "a" * 7000
        actual = tokenizer.windows(text, maximum)
        # Make the original generation's conceptual length one byte longer.
        # Keep the first window's arithmetic unchanged after those two reads.
        reads = []
        def adjusted(value):
            if type(value) is bool and len(reads) < 2:
                reads.append(value)
                return 2 if len(reads) == 1 else int(value)
            return int(value)
        with patch.object(tokenizer_module, "int", adjusted, create=True):
            self.assertEqual(next(actual), next(literal_windows(tokenizer, text, maximum)))
        with self.assertRaises(IndexError):
            next(actual)  # The original second range would reach past raw.

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires local Python monitoring events")
    def test_optional_qualifier_is_never_entered_with_its_own_local_observer(self):
        monitor = sys.monitoring
        code = tokenizer_module._COLD_MAPPING_CODE
        slot = next((slot for slot in range(6) if monitor.get_tool(slot) is None
            and not monitor.get_events(slot) and not monitor.get_local_events(slot, code)), None)
        if slot is None:
            self.skipTest("no free local observer slot")
        seen = []
        tokenizer, text = ByteTokenizer(), "ñ" * 4096
        monitor.use_tool_id(slot, "window exactness fixture")
        monitor.register_callback(slot, monitor.events.PY_START, lambda *_: seen.append(True))
        monitor.set_local_events(slot, code, monitor.events.PY_START)
        try:
            self.assertEqual(list(tokenizer.windows(text, 4096)), list(literal_windows(tokenizer, text, 4096)))
            self.assertEqual(seen, [])
        finally:
            monitor.set_local_events(slot, code, 0)
            monitor.register_callback(slot, monitor.events.PY_START, None)
            monitor.free_tool_id(slot)


if __name__ == "__main__":
    unittest.main()
