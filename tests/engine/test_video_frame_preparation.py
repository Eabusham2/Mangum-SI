"""Synthetic Pillow video primitives only; no brain/decoder/model or learning."""
from __future__ import annotations

import ast
import builtins
import functools
import importlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageSequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
PACKAGE = "_video_input_preparation_component"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
M = importlib.import_module(PACKAGE + ".video_frame_preparation")
O = importlib.import_module(PACKAGE + ".offload")
S = importlib.import_module(PACKAGE + ".text_spool")
A = importlib.import_module(PACKAGE + ".acceleration")


class Lease:
    def __init__(self, policy, amount):
        self.policy, self.amount, self.live, self.allocated = policy, amount, True, False
        policy.live += amount
    def mark_allocated(self): self.allocated = True
    def release(self):
        if self.live: self.policy.live -= self.amount
        self.live = False


class Policy:
    """Explicit budget/lifetime DATA, not a live app admission claim."""
    def __init__(self, maximum=128 * 1024 * 1024):
        self.maximum, self.live, self.leases = maximum, 0, []
    def reserve_ram(self, amount, purpose):
        if self.live + amount > self.maximum:
            raise O.NeuralStateResourcePause("synthetic selected RAM ceiling", {"memoryPressure": True})
        lease = Lease(self, amount); self.leases.append(lease)
        return lease


def normalize(frame, side=64):
    resized = frame.convert("RGB").resize((side, side))
    return np.asarray(resized, dtype="float32").copy()


def animation(path, *, count=9, size=(512, 512), kind="PNG"):
    frames = []
    for index in range(count):
        values = np.empty((size[1], size[0], 4), dtype=np.uint8)
        values[..., 0] = index * 19 % 256
        values[..., 1] = np.arange(size[0], dtype=np.uint8)[None, :]
        values[..., 2] = np.arange(size[1], dtype=np.uint8)[:, None]
        values[..., 3] = 255
        if index % 3 == 1: values[size[1] // 4:, size[0] // 4:, 3] = 0
        frames.append(Image.fromarray(values))
    options = {"duration": [17 + index * 3 for index in range(count)], "loop": 0}
    if kind == "PNG": options.update(disposal=[index % 3 for index in range(count)], blend=[index % 2 for index in range(count)])
    elif kind == "GIF": options.update(disposal=[1 + index % 2 for index in range(count)])
    elif kind == "WEBP": options.update(lossless=True)
    try: frames[0].save(path, format=kind, save_all=True, append_images=frames[1:], **options)
    finally:
        for frame in frames: frame.close()


class VideoPreparationCases(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="omni-video-frame-primitive-")
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "video.png"
        animation(self.path)

    def collect(self, path=None, *, policy=None, count=4, **overrides):
        options = dict(side=64, frames_per_window=count, normalize=None if policy is not None else normalize, policy=policy)
        options.update(overrides)
        with Image.open(path or self.path) as opened:
            return list(M.pillow_video_windows(opened, **options))

    def assert_windows(self, actual, expected):
        self.assertEqual([len(window) for window in actual], [len(window) for window in expected])
        for left, right in zip(actual, expected):
            for a, b in zip(left, right):
                self.assertEqual(a.dtype, np.float32)
                self.assertEqual(a.shape, b.shape)
                self.assertEqual(a.tobytes(), b.tobytes())

    def test_acceleration_off_keeps_serial_frame_values_order_and_tail(self):
        expected, policy = self.collect(), Policy()
        with A.acceleration_scope(False), patch.object(M, "_eligible", side_effect=AssertionError("Off cannot probe")):
            self.assert_windows(self.collect(policy=policy), expected)
        self.assertFalse(policy.leases)

    def test_real_apng_gif_webp_disposal_blending_and_tail_values_are_exact(self):
        for kind in ("PNG", "GIF", "WEBP"):
            path = Path(self.directory.name) / ("clip." + kind.lower())
            animation(path, kind=kind)
            expected = self.collect(path)
            policy = Policy()
            with patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0): actual = self.collect(path, policy=policy)
            self.assert_windows(actual, expected)
            self.assertEqual([len(window) for window in actual], [4, 4, 1])
            self.assertTrue(policy.leases)
            self.assertEqual(policy.live, 0)

    def test_workers_overlap_but_publication_and_decode_timestamps_stay_ordered(self):
        expected = self.collect()
        policy, lock, overlap = Policy(), threading.Lock(), threading.Barrier(2)
        active, peak, worker_ids, decoded, publications = [0], [0], set(), [], []
        original_iterator = ImageSequence.Iterator
        owner = threading.get_ident()
        class ObservedPool(M.ThreadPoolExecutor):
            def submit(pool, function, *arguments, **keywords):
                def run():
                    with lock:
                        active[0] += 1; peak[0] = max(peak[0], active[0]); worker_ids.add(threading.get_ident())
                    try:
                        overlap.wait(timeout=2)
                        return function(*arguments, **keywords)
                    finally:
                        with lock: active[0] -= 1
                return super().submit(run)
        def frames(opened):
            for frame in original_iterator(opened):
                self.assertEqual(threading.get_ident(), owner)
                decoded.append((frame.tell(), frame.info.get("duration")))
                yield frame
        with Image.open(self.path) as opened, patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0), \
                patch.object(M, "ThreadPoolExecutor", ObservedPool), patch.object(ImageSequence, "Iterator", frames):
            actual = []
            for window in M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=policy):
                publications.append((len(decoded), opened.tell()))
                actual.append(window)
        self.assert_windows(actual, expected)
        self.assertEqual(peak[0], 2); self.assertEqual(len(worker_ids), 2)
        self.assertEqual(publications, [(4, 3), (8, 7), (9, 8)])
        with Image.open(self.path) as opened:
            self.assertEqual(decoded, [(frame.tell(), frame.info.get("duration")) for frame in original_iterator(opened)])
        self.assertEqual(policy.live, 0)

    def test_memory_denial_first_tail_and_custom_sources_keep_literal_serial_work(self):
        expected = self.collect()
        with patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0), \
                patch.object(M, "ThreadPoolExecutor", side_effect=AssertionError("serial fallback cannot start workers")):
            self.assert_windows(self.collect(policy=Policy(1)), expected)
            path = Path(self.directory.name) / "single.png"; animation(path, count=1)
            self.assertEqual([len(window) for window in self.collect(path, policy=Policy())], [1])
            owner, calls = threading.get_ident(), []
            class Frame:
                def convert(self, _mode): return self
                def resize(self, _size): return np.zeros((64, 64, 3), dtype=np.float32)
            def custom(frame):
                calls.append(threading.get_ident())
                return normalize(frame)
            with patch.object(ImageSequence, "Iterator", return_value=iter([Frame(), Frame(), Frame()])):
                result = list(M.pillow_video_windows(types.SimpleNamespace(), side=64,
                    frames_per_window=2, normalize=custom, policy=Policy()))
            self.assertEqual([len(window) for window in result], [2, 1])
            self.assertEqual(calls, [owner] * 3)

    def test_late_decoder_error_keeps_only_the_original_complete_prefix(self):
        policy, original = Policy(), ImageSequence.Iterator
        def broken(opened):
            for index, frame in enumerate(original(opened)):
                if index == 6: raise OSError("synthetic late frame failure")
                yield frame
        observed = []
        with Image.open(self.path) as opened, patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0), \
                patch.object(ImageSequence, "Iterator", broken):
            with self.assertRaisesRegex(OSError, "late frame"):
                for window in M.pillow_video_windows(opened, side=64, frames_per_window=3, policy=policy):
                    observed.append(window)
        self.assertEqual([len(window) for window in observed], [3, 3])
        self.assertEqual(policy.live, 0)

    def test_custom_normalizer_stays_on_the_caller_even_for_an_eligible_real_source(self):
        policy, calls, owner = Policy(), [], threading.get_ident()
        def custom(frame):
            calls.append((frame.tell(), threading.get_ident()))
            return normalize(frame) + np.float32(7)
        with patch.object(M, "ThreadPoolExecutor", side_effect=AssertionError("custom normalization stays serial")):
            actual = self.collect(policy=policy, normalize=custom)
        expected = self.collect()
        self.assertEqual(calls, [(index, owner) for index in range(9)])
        for left, right in zip(actual, expected):
            for a, b in zip(left, right): self.assertTrue(np.array_equal(a, b + np.float32(7)))
        self.assertEqual(policy.leases, [])

    def test_custom_native_pillow_pixel_method_is_not_moved_to_workers(self):
        from PIL import PngImagePlugin
        original, caller, observed = Image.Image.convert, threading.get_ident(), []
        def custom(image, *args, **kwargs):
            observed.append(threading.get_ident())
            return original(image, *args, **kwargs)
        with patch.object(PngImagePlugin.PngImageFile, "convert", custom), \
                patch.object(M, "ThreadPoolExecutor", side_effect=AssertionError("custom pixel method stays serial")):
            result = self.collect(policy=Policy())
        self.assertEqual([len(window) for window in result], [4, 4, 1])
        self.assertEqual(observed, [caller] * 9)

    def test_method_wrapper_cannot_pass_an_initial_capture_by_preserving_module_and_qualname(self):
        original = Image.Image.resize
        @functools.wraps(original)
        def replacement(self, *args, **kwargs): return original(self, *args, **kwargs)
        self.assertEqual(replacement.__module__, "PIL.Image")
        self.assertEqual(replacement.__qualname__, "Image.resize")
        with patch.object(Image.Image, "resize", replacement):
            self.assertIsNone(M._capture_pillow_methods())
            with patch.object(M, "ThreadPoolExecutor", side_effect=AssertionError("altered provenance is serial")):
                self.collect(policy=Policy())

    def test_native_capture_supports_relative_wheel_and_frozen_code_paths(self):
        function, code = Image.Image.resize, Image.Image.resize.__code__
        try:
            for filename in ("/different/runtime/PIL/Image.py", "PIL/Image.py", "<frozen PIL.Image>"):
                function.__code__ = code.replace(co_filename=filename)
                self.assertIsNotNone(M._capture_pillow_methods())
                self.assertFalse(M._native_pillow_methods())  # Still a hot edit to this running process.
        finally: function.__code__ = code
        self.assertTrue(M._native_pillow_methods())

    def test_between_window_replacement_and_in_place_code_edit_stay_on_the_original_caller(self):
        original = Image.Image.resize
        caller = threading.get_ident()
        @functools.wraps(original)
        def replacement(image, *args, **kwargs):
            builtins._omni_video_resize_test_threads.append(threading.get_ident())
            return original(image, *args, **kwargs)
        def edited(self, size, resample=None, box=None, reducing_gap=None):
            __import__("builtins")._omni_video_resize_test_threads.append(__import__("threading").get_ident())
            return self.copy()
        for in_place in (False, True):
            observed, original_code = [], original.__code__
            with patch.object(builtins, "_omni_video_resize_test_threads", observed, create=True), \
                    Image.open(self.path) as opened, patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0):
                iterator = M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=Policy())
                self.assertEqual(len(next(iterator)), 4)  # Native signature was eligible here.
                try:
                    if in_place: original.__code__ = edited.__code__
                    else: Image.Image.resize = replacement
                    self.assertFalse(M._native_pillow_methods())
                    with patch.object(M, "ThreadPoolExecutor", side_effect=AssertionError("hot-edited pixels must stay serial")):
                        remaining = list(iterator)
                    self.assertEqual([len(window) for window in remaining], [4, 1])
                    self.assertEqual(observed, [caller] * 5)
                finally:
                    original.__code__ = original_code
                    Image.Image.resize = original
                    iterator.close()
            self.assertTrue(M._native_pillow_methods())

    def test_supported_gif_does_not_require_a_separately_optional_webp_plugin(self):
        path = Path(self.directory.name) / "without-webp.gif"; animation(path, kind="GIF")
        expected = self.collect(path)
        with patch.dict(sys.modules, {"PIL.WebPImagePlugin": None}), patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0):
            self.assert_windows(self.collect(path, policy=Policy()), expected)

    def test_selected_one_worker_unknown_cpu_metadata_and_nested_waves_keep_serial(self):
        import torch
        regions = importlib.import_module(PACKAGE + ".parallel_regions")
        expected = self.collect()
        with patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0), \
                patch.object(M, "ThreadPoolExecutor", side_effect=AssertionError("one/unknown worker cannot fan out")):
            for value in (1, 0, None, True):
                with patch.object(torch, "get_num_threads", return_value=value):
                    self.assert_windows(self.collect(policy=Policy()), expected)
            with patch.object(torch, "get_num_threads", side_effect=RuntimeError("unknown selected threads")):
                self.assert_windows(self.collect(policy=Policy()), expected)
            token = regions._ACTIVE.set(True)
            try: self.assert_windows(self.collect(policy=Policy()), expected)
            finally: regions._ACTIVE.reset(token)
        with patch.object(torch, "get_num_threads", return_value=4):
            if hasattr(M.os, "sched_getaffinity"):
                with patch.object(M.os, "sched_getaffinity", return_value={0}): self.assertEqual(M._cpu_workers(), 1)
                with patch.object(M.os, "sched_getaffinity", side_effect=OSError("unknown affinity")): self.assertEqual(M._cpu_workers(), 1)
                with patch.object(M.os, "sched_getaffinity", return_value=None): self.assertEqual(M._cpu_workers(), 1)
            else:
                with patch.object(M.os, "cpu_count", return_value=1): self.assertEqual(M._cpu_workers(), 1)
                with patch.object(M.os, "cpu_count", return_value=None): self.assertEqual(M._cpu_workers(), 1)

    def test_lowered_cpu_limit_stops_new_fanout_and_restored_limit_can_resume(self):
        import torch
        path = Path(self.directory.name) / "longer.png"; animation(path, count=12)
        policy, pools = Policy(), []
        class ObservedPool(M.ThreadPoolExecutor):
            def __init__(pool, *arguments, **keywords):
                super().__init__(*arguments, **keywords)
                pools.append(pool)
        with Image.open(path) as opened, patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0), \
                patch.object(torch, "get_num_threads", return_value=4) as threads, \
                patch.object(M, "ThreadPoolExecutor", ObservedPool):
            iterator = M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=policy)
            self.assertEqual(len(next(iterator)), 4)
            threads.return_value = 1
            self.assertEqual(len(next(iterator)), 4)
            self.assertEqual(pools, [])
            self.assertEqual(policy.leases, [])
            threads.return_value = 4
            self.assertEqual(len(next(iterator)), 4)
            self.assertEqual(len(pools), 1)
            iterator.close()
        self.assertEqual(policy.live, 0)

    def test_geometry_changes_at_existing_window_boundaries_are_not_frozen(self):
        shape, policy = [64, 4], Policy()
        with Image.open(self.path) as opened, patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0):
            iterator = M.pillow_video_windows(opened, side=64, frames_per_window=4,
                policy=policy, geometry=lambda: tuple(shape))
            first = next(iterator)
            shape[:] = [32, 2]
            remaining = list(iterator)
        self.assertEqual(len(first), 4)
        self.assertTrue(all(frame.shape == (64, 64, 3) for frame in first))
        self.assertEqual([len(window) for window in remaining], [2, 2, 1])
        self.assertTrue(all(frame.shape == (32, 32, 3) for window in remaining for frame in window))
        with Image.open(self.path) as opened:
            expected = [normalize(frame, 64 if index < 4 else 32) for index, frame in enumerate(ImageSequence.Iterator(opened))]
        self.assertEqual([value.tobytes() for value in first + [frame for window in remaining for frame in window]],
            [value.tobytes() for value in expected])
        self.assertEqual(policy.live, 0)

    def test_stop_joins_real_workers_before_releasing_their_original_reservation(self):
        policy, started, release = Policy(), threading.Event(), threading.Event()
        class BlockedPool(M.ThreadPoolExecutor):
            def submit(pool, function, *arguments, **keywords):
                def run():
                    started.set()
                    release.wait(timeout=2)
                    return function(*arguments, **keywords)
                return super().submit(run)
        def cancelled():
            if started.is_set():
                self.assertGreater(policy.live, 0)
                release.set()
                raise InterruptedError("synthetic Stop")
        with Image.open(self.path) as opened, patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0), \
                patch.object(M, "ThreadPoolExecutor", BlockedPool), S.parser_cancellation(cancelled):
            iterator = M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=policy)
            self.assertEqual(len(next(iterator)), 4)
            with self.assertRaisesRegex(InterruptedError, "Stop"): next(iterator)
            iterator.close()
        self.assertEqual(policy.live, 0)
        self.assertFalse(any(thread.name.startswith("omni-video-frame") for thread in threading.enumerate()))

    def test_worker_errors_and_genuine_timeout_errors_are_not_hidden_or_polled_forever(self):
        for error in (ValueError("synthetic resize failure"), TimeoutError("synthetic worker timeout")):
            policy = Policy()
            class FailedPool(M.ThreadPoolExecutor):
                def submit(pool, function, *arguments, **keywords):
                    def run(): raise error
                    return super().submit(run)
            with Image.open(self.path) as opened, patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0), \
                    patch.object(M, "ThreadPoolExecutor", FailedPool):
                iterator = M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=policy)
                next(iterator)
                with self.assertRaises(type(error)): next(iterator)
                iterator.close()
            self.assertEqual(policy.live, 0)

    def test_actual_brain_method_is_wired_without_constructing_a_brain_or_changing_window_values(self):
        import torch
        source = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
        cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
            and node.name in {"_iter_video_windows", "_video_window_tensor"}]
        code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods], type_ignores=[])
        ast.fix_missing_locations(code)
        namespace = {"__package__": PACKAGE, "torch": torch, "Path": Path,
            "MediaDecodeError": importlib.import_module(PACKAGE + ".ingestion_contract").MediaDecodeError}
        exec(compile(code, "actual-video-methods-only", "exec"), namespace)
        owner = types.SimpleNamespace(config=types.SimpleNamespace(image_size=64, video_frames=4),
            device="cpu", resource_policy=Policy())
        owner._video_window_tensor = types.MethodType(namespace["_video_window_tensor"], owner)
        expected = self.collect()
        with patch.object(M, "_MIN_FRAME_PREPARATION_NS", 0):
            actual = list(namespace["_iter_video_windows"](owner, str(self.path)))
        self.assertEqual([count for _value, count in actual], [4, 4, 1])
        for (tensor, count), frames in zip(actual, expected):
            reference, expected_count = owner._video_window_tensor(frames)
            self.assertEqual(count, expected_count)
            self.assertTrue(torch.equal(tensor.view(torch.int32), reference.view(torch.int32)))
        self.assertEqual(owner.resource_policy.live, 0)


if __name__ == "__main__": unittest.main()
