"""Exact CPU checkpoint-copy primitives; no brain/model/provider/training."""
from __future__ import annotations

import errno
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from safetensors import SafetensorError
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
PACKAGE = "_bounded_cpu_copy_component"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
M = importlib.import_module(PACKAGE + ".bounded_tensor_io")
N = importlib.import_module(PACKAGE + ".native_core_paging")
R = importlib.import_module(PACKAGE + ".router_state_paging")
acceleration_scope = importlib.import_module(PACKAGE + ".acceleration").acceleration_scope


def raw_bytes(value):
    return value.detach().reshape(-1).view(torch.uint8).numpy().tobytes()


@torch.no_grad()
def original_copy(reader, name, target, *, on_chunk=None, cancelled=None):
    """Independent literal pre-optimization copy loop, including write order."""
    spec = reader.specs[name]
    if target.dtype != spec.dtype or tuple(target.shape) != spec.shape: raise ValueError("shape/dtype")
    if not target.is_contiguous() or target.layout != torch.strided: raise ValueError("contiguous")
    item = target.element_size(); step = max(item, reader.chunk_bytes // item * item)
    flat = target.reshape(-1); scratch = bytearray(min(step, spec.byte_count))
    with reader.path.open("rb") as handle:
        handle.seek(spec.offset)
        for start in range(0, spec.byte_count, step):
            if cancelled is not None and cancelled(): raise InterruptedError("cancelled")
            count = min(step, spec.byte_count - start); view = memoryview(scratch)[:count]
            if handle.readinto(view) != count: raise ValueError("truncated")
            source = torch.frombuffer(view, dtype=spec.dtype)
            flat[start // item:(start + count) // item].copy_(source)
            reader.peak_transfer_bytes = max(reader.peak_transfer_bytes, count)
            from .native_core_paging import release_native_tensor_chunk
            release_native_tensor_chunk(target, start, count)
            from .router_state_paging import release_router_tensor_chunk
            release_router_tensor_chunk(target, start, count)
            if on_chunk is not None: on_chunk(name, start, count)


# Match the real wire-format layer's relative-import context and lazy per-chunk
# lookup cost, rather than unfairly benchmarking cached test-module aliases.
_original_function = original_copy.__wrapped__
_reference_globals = {**_original_function.__globals__, "__package__": PACKAGE,
    "__name__": PACKAGE + ".preoptimization_reference", "__spec__": None}
_reference_function = types.FunctionType(_original_function.__code__, _reference_globals,
    _original_function.__name__, _original_function.__defaults__, _original_function.__closure__)
_reference_function.__kwdefaults__ = dict(_original_function.__kwdefaults__ or {})
original_copy = torch.no_grad()(_reference_function)


class BoundedCpuCopyCases(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="omni-bounded-copy-primitive-")
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "bytes.safetensors"

    def fixture(self, dtype=torch.uint8, byte_count=131088):
        byte_count = byte_count // torch.empty((), dtype=dtype).element_size() * torch.empty((), dtype=dtype).element_size()
        payload = ((torch.arange(byte_count, dtype=torch.int64) * 37) % 256).to(torch.uint8).view(dtype)
        M.atomic_save_tensors_bounded(self.path, {"x": payload}, chunk_bytes=65536)
        return payload, M.BoundedTensorFile(self.path, chunk_bytes=65536)

    def test_every_supported_dtype_keeps_exact_raw_bits_versions_and_chunk_boundaries(self):
        for dtype in M._DTYPE_CODES:
            payload, reader = self.fixture(dtype)
            before = hashlib.sha256(self.path.read_bytes()).hexdigest()
            a, b = torch.empty_like(payload), torch.empty_like(payload)
            initial_a, initial_b = a._version, b._version
            observed_a, observed_b = [], []
            reader.copy_into("x", a, on_chunk=lambda *event: observed_a.append((*event, a._version - initial_a)))
            original_copy(reader, "x", b, on_chunk=lambda *event: observed_b.append((*event, b._version - initial_b)))
            self.assertEqual(raw_bytes(a), raw_bytes(b), dtype)
            if dtype != torch.bool: self.assertEqual(raw_bytes(a), raw_bytes(payload), dtype)
            else: self.assertTrue(set(raw_bytes(a)) <= {0, 1})
            self.assertEqual(observed_a, observed_b, dtype)
            self.assertEqual(a._version - initial_a, math.ceil(payload.numel() * payload.element_size() / 65536))
            self.assertEqual(reader.peak_transfer_bytes, 65536)
            self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), before)

    def test_all_cpu_chunk_sizes_keep_literal_frombuffer_dispatch(self):
        for byte_count, chunk in ((8, 8), (131088, 65536), (2097152, 2097152)):
            payload, reader = self.fixture(byte_count=byte_count)
            reader = M.BoundedTensorFile(reader.path, chunk_bytes=chunk)
            target = torch.empty_like(payload)
            with patch.object(torch, "frombuffer", wraps=torch.frombuffer) as source:
                reader.copy_into("x", target)
            self.assertEqual(source.call_count, math.ceil(byte_count / chunk))
            self.assertEqual(raw_bytes(target), raw_bytes(payload))

    def test_acceleration_off_uses_literal_reads_and_original_chunk_order(self):
        payload, reader = self.fixture(byte_count=7 * 65536 + 19)
        target, reference = torch.empty_like(payload), torch.empty_like(payload)
        actual_trace, original_trace = [], []
        optional = AssertionError("Acceleration Off entered optional checkpoint I/O")
        def unexpected(*_args):
            raise optional
        with acceleration_scope(False), patch.object(M, "_DIRECT_AVAILABLE", True), \
                patch.object(reader, "_direct_source", side_effect=optional):
            reader.copy_into("x", target, on_chunk=lambda *chunk: actual_trace.append(chunk),
                _mapped_read=unexpected)
        original_copy(reader, "x", reference, on_chunk=lambda *chunk: original_trace.append(chunk))
        self.assertEqual(raw_bytes(target), raw_bytes(reference))
        self.assertEqual(actual_trace, original_trace)

    def test_short_read_does_not_touch_even_a_partial_current_destination_chunk(self):
        for function in (M.BoundedTensorFile.copy_into, original_copy):
            payload, reader = self.fixture()
            target = torch.full_like(payload, 91); version = target._version
            path = reader.path
            class ShortReader:
                def __enter__(self):
                    self.original = path.open("rb")
                    return self
                def __exit__(self, *_): self.original.close()
                def fileno(self): return self.original.fileno()
                def seek(self, *_): pass
                def readinto(self, view):
                    view[:16] = bytes([17]) * 16
                    return 16
            reader.path = types.SimpleNamespace(open=lambda _mode: ShortReader())
            with self.assertRaises(ValueError): function(reader, "x", target)
            self.assertTrue(bool(target.eq(91).all()))
            self.assertEqual(target._version, version)

    def test_materialized_and_streamed_reads_reject_same_shape_path_replacement(self):
        payload, reader = self.fixture(byte_count=24)
        replacement = self.path.with_name("other.safetensors")
        M.atomic_save_tensors_bounded(replacement, {"x": torch.full_like(payload, 88)})
        os.replace(replacement, self.path)
        target = torch.full_like(payload, 91)
        before = target._version
        with self.assertRaisesRegex(ValueError, "source changed"):
            reader.copy_into("x", target)
        with self.assertRaisesRegex(ValueError, "source changed"):
            next(reader.chunks("x"))
        self.assertTrue(bool(target.eq(91).all()))
        self.assertEqual(target._version, before)

    @unittest.skipUnless(hasattr(os, "preadv"), "positional vector reads unavailable")
    def test_unsupported_direct_open_uses_buffered_bytes_without_repeated_probes(self):
        payload, reader = self.fixture(byte_count=3 * 4096)
        reader = M.BoundedTensorFile(reader.path, chunk_bytes=4096)
        target = torch.empty_like(payload)
        refusal = OSError(errno.EOPNOTSUPP, "direct opens are unsupported")
        with (patch.object(M, "_DIRECT_AVAILABLE", True),
                patch.object(M, "sys", types.SimpleNamespace(platform="linux")),
                patch.object(os, "O_DIRECT", 1 << 22, create=True),
                patch.object(os, "open", side_effect=refusal) as direct):
            reader.copy_into("x", target)
            streamed = b"".join(raw_bytes(chunk) for chunk in reader.chunks("x"))
        self.assertEqual(direct.call_count, 1)
        self.assertEqual(raw_bytes(target), raw_bytes(payload))
        self.assertEqual(streamed, raw_bytes(payload))

    @unittest.skipUnless(hasattr(os, "preadv"), "positional vector reads unavailable")
    def test_transient_direct_open_failure_is_not_cached_and_stop_is_not_swallowed(self):
        payload, reader = self.fixture(byte_count=3 * 4096)
        reader = M.BoundedTensorFile(reader.path, chunk_bytes=4096)
        target = torch.empty_like(payload)
        stop = InterruptedError("original direct open Stop")
        with (patch.object(M, "_DIRECT_AVAILABLE", True),
                patch.object(M, "sys", types.SimpleNamespace(platform="linux")),
                patch.object(os, "O_DIRECT", 1 << 22, create=True),
                patch.object(os, "open", side_effect=[BlockingIOError(errno.EAGAIN, "retry"), stop]) as direct):
            reader.copy_into("x", target)
            self.assertEqual(raw_bytes(target), raw_bytes(payload))
            with self.assertRaises(InterruptedError) as caught:
                reader.copy_into("x", target)
        self.assertIs(caught.exception, stop)
        self.assertEqual(direct.call_count, 2)

    @unittest.skipUnless(hasattr(os, "preadv"), "positional vector reads unavailable")
    def test_direct_scratch_stop_closes_descriptor_without_publishing_bytes(self):
        import mmap

        payload, reader = self.fixture(byte_count=3 * 4096)
        reader = M.BoundedTensorFile(reader.path, chunk_bytes=4096)
        target = torch.full_like(payload, 91)
        stop = InterruptedError("original direct scratch Stop")
        sources = []

        def held_source(handle, *_):
            source = os.fdopen(os.dup(handle.fileno()), "rb", buffering=0)
            sources.append(source)
            return source

        with (patch.object(M, "_DIRECT_AVAILABLE", True),
                patch.object(reader, "_direct_source", side_effect=held_source),
                patch.object(mmap, "mmap", side_effect=stop)):
            with self.assertRaises(InterruptedError) as caught:
                reader.copy_into("x", target)
        self.assertIs(caught.exception, stop)
        self.assertEqual(len(sources), 1)
        self.assertTrue(sources[0].closed)
        self.assertTrue(bool(target.eq(91).all()))

    @unittest.skipUnless(hasattr(os, "preadv"), "positional vector reads unavailable")
    def test_direct_read_refusal_falls_back_at_same_unpublished_chunk(self):
        step = 4096
        payload, reader = self.fixture(byte_count=3 * step)
        reader = M.BoundedTensorFile(reader.path, chunk_bytes=step)
        target = torch.empty_like(payload)
        offsets, chapters = [], []
        original = os.preadv

        def read(descriptor, buffers, offset):
            offsets.append(offset)
            if len(offsets) == 2:
                raise OSError(errno.EINVAL, "filesystem does not accept direct reads")
            return original(descriptor, buffers, offset)

        # An actual separate descriptor carries the same validated inode.
        # macOS can test the read/fallback logic without claiming Linux O_DIRECT.
        def held_source(handle, _spec, _step):
            return os.fdopen(os.dup(handle.fileno()), "rb", buffering=0)

        with (patch.object(M, "_DIRECT_AVAILABLE", True),
                patch.object(reader, "_direct_source", side_effect=held_source) as direct,
                patch.object(os, "preadv", side_effect=read)):
            reader.copy_into("x", target, on_chunk=lambda name, offset, size: chapters.append((name, offset, size)))
            streamed = b"".join(raw_bytes(chunk) for chunk in reader.chunks("x"))
        offset = reader.specs["x"].offset
        base = offset - offset % step
        self.assertEqual(offsets, [base, base + step])
        self.assertEqual(direct.call_count, 1)
        self.assertEqual(chapters, [("x", n * step, step) for n in range(3)])
        self.assertEqual(raw_bytes(target), raw_bytes(payload))
        self.assertEqual(streamed, raw_bytes(payload))

    def test_windows_direct_reopens_held_file_and_keeps_same_chunk_on_refusal(self):
        import ctypes as c

        step = 4096
        payload, reader = self.fixture(byte_count=3 * step + 8)
        reader = M.BoundedTensorFile(reader.path, chunk_bytes=step)
        target, offsets, chapters = torch.empty_like(payload), [], []
        error_code = 0

        def reopen(original, access, sharing, flags):
            self.assertEqual((access, sharing, flags), (0x80000000, 0x7, 0x20000000))
            reader._require_source(types.SimpleNamespace(fileno=lambda: original))
            return os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))

        def read(descriptor, target_pointer, size, count, overlapped):
            nonlocal error_code
            self.assertIsNone(overlapped)
            offsets.append(os.lseek(descriptor, 0, os.SEEK_CUR))
            self.assertEqual(size, step)
            self.assertEqual(c.cast(target_pointer, c.c_void_p).value % step, 0)
            if len(offsets) == 2:
                error_code = 87  # ERROR_INVALID_PARAMETER: filesystem refusal.
                return False
            data = os.read(descriptor, size)
            c.memmove(target_pointer, data, len(data))
            c.cast(count, c.POINTER(c.c_uint32)).contents.value = len(data)
            return True

        api_ctypes = types.SimpleNamespace(c_void_p=c.c_void_p, c_ubyte=c.c_ubyte,
            byref=c.byref, get_last_error=lambda: error_code)
        crt = types.SimpleNamespace(get_osfhandle=lambda fd: fd, open_osfhandle=lambda handle, _: handle)
        with (patch.object(M, "_DIRECT_AVAILABLE", True),
                patch.object(M, "sys", types.SimpleNamespace(platform="win32")),
                patch.object(os, "O_BINARY", getattr(os, "O_BINARY", 0), create=True),
                patch.object(os, "O_NOINHERIT", getattr(os, "O_NOINHERIT", 0), create=True),
                patch.object(M, "_windows_direct_api", return_value=(api_ctypes, c.c_uint32, crt, reopen, read, os.close))):
            reader.copy_into("x", target, on_chunk=lambda *chunk: chapters.append(chunk))
            streamed = b"".join(raw_bytes(part) for part in reader.chunks("x"))
        base = reader.specs["x"].offset // step * step
        self.assertEqual(offsets, [base, base + step])
        self.assertEqual(chapters, [("x", n * step, step) for n in range(3)] + [("x", 3 * step, 8)])
        self.assertEqual(raw_bytes(target), raw_bytes(payload))
        self.assertEqual(streamed, raw_bytes(payload))

    @unittest.skipUnless(hasattr(os, "preadv"), "positional vector reads unavailable")
    def test_direct_copy_and_stream_keep_original_tail_and_callback_sizes(self):
        step, tail = 4096, 8
        payload, reader = self.fixture(byte_count=2 * step + tail)
        reader = M.BoundedTensorFile(reader.path, chunk_bytes=step)
        target = torch.empty_like(payload)
        offsets, chunks, sources = [], [], []
        original = os.preadv

        def read(descriptor, buffers, offset):
            offsets.append((offset, sum(map(len, buffers))))
            return original(descriptor, buffers, offset)

        def held_source(file, *_):
            source = os.fdopen(os.dup(file.fileno()), "rb", buffering=0)
            sources.append(source)
            return source

        with (patch.object(M, "_DIRECT_AVAILABLE", True),
                patch.object(reader, "_direct_source", side_effect=held_source),
                patch.object(os, "preadv", side_effect=read)):
            reader.copy_into("x", target, on_chunk=lambda _, offset, count: chunks.append((offset, count)))
            streamed = b"".join(raw_bytes(chunk) for chunk in reader.chunks("x"))
        offset = reader.specs["x"].offset
        base = offset - offset % step
        self.assertNotEqual(offset, base)  # The header is not page-aligned.
        self.assertEqual(offsets, [(base, step), (base + step, step)] * 2)
        self.assertEqual(chunks, [(0, step), (step, step), (2 * step, tail)])
        self.assertEqual(raw_bytes(target), raw_bytes(payload))
        self.assertEqual(streamed, raw_bytes(payload))
        self.assertTrue(all(source.closed for source in sources))

    @unittest.skipUnless(hasattr(os, "preadv"), "positional vector reads unavailable")
    def test_large_copy_selects_from_inflight_routes_without_changing_chunks(self):
        step, tail = 4096, 8
        payload, fixture = self.fixture(byte_count=5 * step + tail)
        for samples, expected_direct in (((100, 20, 100), (1, 3, 4)), ((20, 100, 20), (1,))):
            with self.subTest(samples=samples):
                reader = M.BoundedTensorFile(fixture.path, chunk_bytes=step)
                spec = reader.specs["x"]
                base = spec.offset - spec.offset % step
                target = torch.empty_like(payload)
                ticks = [tick for index, duration in enumerate(samples)
                         for tick in (1000 * index, 1000 * index + duration)]
                offsets, chunks = [], []

                def held_source(handle, *_):
                    return os.fdopen(os.dup(handle.fileno()), "rb", buffering=0)

                def read(descriptor, view, offset):
                    offsets.append(offset)
                    return os.preadv(descriptor, [view], offset) == len(view)

                with (patch.object(M, "_DIRECT_AVAILABLE", True),
                        patch.object(reader, "_direct_source", side_effect=held_source),
                        patch.object(M, "_direct_readinto", side_effect=read),
                        patch.object(M, "perf_counter_ns", side_effect=ticks)):
                    reader.copy_into("x", target, on_chunk=lambda _, start, count: chunks.append((start, count)))
                self.assertEqual(offsets, [base + index * step for index in expected_direct])
                self.assertEqual(chunks, [(index * step, step) for index in range(5)] + [(5 * step, tail)])
                self.assertEqual(raw_bytes(target), raw_bytes(payload))

    def test_mapped_candidate_reopens_the_held_file_and_retries_unpublished_faults(self):
        import ctypes

        step, tail = 4096, 8
        payload, fixture = self.fixture(byte_count=7 * step + tail)
        for fail_at in (None, 2):
            with self.subTest(fail_at=fail_at):
                reader = M.BoundedTensorFile(fixture.path, chunk_bytes=step)
                offsets, published = [], []
                target = torch.empty_like(payload)
                original_copy = ctypes.memmove

                def reopen(descriptor, sharing, flags):
                    self.assertEqual((sharing, flags), (0x1, 0))
                    reader._require_source(types.SimpleNamespace(fileno=lambda: descriptor))
                    return os.dup(descriptor)

                def copy(target, source, count):
                    if len(offsets) == fail_at:
                        original_copy(target, source, 1)
                        raise OSError("simulated in-page failure")
                    return original_copy(target, source, count)

                def attempt(handle, view, offset, require):
                    offsets.append(offset)
                    return M._windows_read_mapped_chunk(handle, view, offset, require)

                with (patch.object(M, "_DIRECT_AVAILABLE", False),
                        patch.object(M, "_windows_reopen_fd", side_effect=reopen),
                        patch.object(ctypes, "memmove", side_effect=copy),
                        patch.object(M, "perf_counter_ns", side_effect=[0, 10, 100, 200])):
                    reader.copy_into("x", target, _mapped_read=attempt,
                                     on_chunk=lambda _, start, count: published.append((start, count)))
                indices = (3, 5, 6) if fail_at is None else (3, 5)
                self.assertEqual(offsets, [reader.specs["x"].offset + i * step for i in indices])
                self.assertEqual(published, [(i * step, step) for i in range(7)] + [(7 * step, tail)])
                self.assertEqual(raw_bytes(target), raw_bytes(payload))

    def test_changed_original_file_does_not_publish_the_next_copy_chunk(self):
        payload, reader = self.fixture(byte_count=24)
        reader = M.BoundedTensorFile(reader.path, chunk_bytes=8)
        target = torch.full_like(payload, 91)
        events = []

        def edit(name, start, count):
            events.append((name, start, count))
            if start == 0:
                original = self.path.stat()
                with self.path.open("r+b") as replacement:
                    replacement.seek(reader.specs[name].offset + count)
                    replacement.write(b"\xff" * count)
                # Ensure a distinct revision even on coarse-time filesystems,
                # without changing the inode or extent being checked.
                os.utime(self.path, ns=(original.st_atime_ns, original.st_mtime_ns - 2_000_000_000))
                changed = self.path.stat()
                self.assertEqual((changed.st_dev, changed.st_ino, changed.st_size),
                                 (original.st_dev, original.st_ino, original.st_size))

        with self.assertRaisesRegex(ValueError, "source changed"):
            reader.copy_into("x", target, on_chunk=edit)
        self.assertEqual(events, [("x", 0, 8)])
        self.assertTrue(torch.equal(target[:8], payload[:8]))
        self.assertTrue(bool(target[8:].eq(91).all()))

    @unittest.skipUnless(os.name == "posix", "requires replacing a file while its reader is open")
    def test_native_validation_and_raw_header_cannot_read_different_files(self):
        self.fixture(byte_count=24)
        replacement = self.path.with_name("invalid-offset.safetensors")
        header = json.dumps({"x": {"dtype": "U8", "shape": [24], "data_offsets": [1, 25]}}).encode()
        replacement.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" + b"\x05" * 24)
        original = M.safe_open
        with self.assertRaises(SafetensorError):
            original(str(replacement), framework="pt", device="cpu")

        class BeforeHeader:
            def __init__(self, handle): self.handle = handle
            def __enter__(self):
                self.source = self.handle.__enter__()
                return self
            def __exit__(self, *args): return self.handle.__exit__(*args)
            def keys(self):
                values = self.source.keys()
                os.replace(replacement, self_path)
                return values

        self_path = self.path
        with patch.object(M, "safe_open", side_effect=lambda *a, **k: BeforeHeader(original(*a, **k))):
            with self.assertRaisesRegex(ValueError, "source changed"):
                M.BoundedTensorFile(self.path)

    def test_cancellation_and_callback_errors_publish_only_the_old_successful_prefix(self):
        payload, reader = self.fixture()
        for failure in ("cancel", "callback"):
            results = []
            for function in (M.BoundedTensorFile.copy_into, original_copy):
                target = torch.full_like(payload, 91); initial = target._version; events, checks = [], []
                def cancelled():
                    checks.append(None)
                    return failure == "cancel" and len(checks) > 1
                def callback(*event):
                    events.append(event)
                    if failure == "callback": raise RuntimeError("synthetic callback failure")
                with self.assertRaises(InterruptedError if failure == "cancel" else RuntimeError):
                    function(reader, "x", target, cancelled=cancelled, on_chunk=callback)
                results.append((raw_bytes(target), target._version - initial, events))
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0][1], 1)

    def test_native_router_release_and_callback_order_is_unchanged(self):
        payload, reader = self.fixture()
        results = []
        for function in (M.BoundedTensorFile.copy_into, original_copy):
            target, events = torch.empty_like(payload), []
            with patch.object(N, "release_native_tensor_chunk", side_effect=lambda _target, start, count: events.append(("native", start, count))), \
                    patch.object(R, "release_router_tensor_chunk", side_effect=lambda _target, start, count: events.append(("router", start, count))):
                function(reader, "x", target, on_chunk=lambda _name, start, count: events.append(("callback", start, count)))
            results.append(events)
        self.assertEqual(results[0], results[1])

    def test_dispatch_function_modes_and_replaced_sdk_functions_are_not_elided(self):
        payload, reader = self.fixture()
        class Dispatch(TorchDispatchMode):
            def __init__(self): self.copies = 0
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                if function is torch.ops.aten.copy_.default: self.copies += 1
                return function(*args, **(kwargs or {}))
        class Functions(TorchFunctionMode):
            def __init__(self): self.copies = 0
            def __torch_function__(self, function, types, args=(), kwargs=None):
                if function is torch.Tensor.copy_: self.copies += 1
                return function(*args, **(kwargs or {}))
        for kind in (Dispatch, Functions):
            target = torch.empty_like(payload)
            with kind() as mode: reader.copy_into("x", target)
            self.assertEqual(mode.copies, 3)
            self.assertEqual(raw_bytes(target), raw_bytes(payload))
        original = torch.Tensor.copy_
        calls = []
        def changed(target, *args, **kwargs):
            calls.append(None)
            return original(target, *args, **kwargs)
        with patch.object(torch.Tensor, "copy_", changed): reader.copy_into("x", torch.empty_like(payload))
        self.assertEqual(len(calls), 3)
        with patch.object(torch, "frombuffer", wraps=torch.frombuffer) as source:
            reader.copy_into("x", torch.empty_like(payload))
        self.assertEqual(source.call_count, 3)

    def test_gradient_inference_and_forward_ad_targets_keep_literal_copy_semantics(self):
        payload, reader = self.fixture(torch.float32)
        for function in (M.BoundedTensorFile.copy_into, original_copy):
            target = torch.empty_like(payload, requires_grad=True)
            function(reader, "x", target)
            self.assertTrue(target.requires_grad)
            self.assertIsNone(target.grad_fn)
            self.assertEqual(raw_bytes(target), raw_bytes(payload))
            with torch.inference_mode():
                inference = torch.empty_like(payload)
                function(reader, "x", inference)
                self.assertEqual(raw_bytes(inference), raw_bytes(payload))
        with torch.autograd.forward_ad.dual_level():
            for function in (M.BoundedTensorFile.copy_into, original_copy):
                plain = torch.empty_like(payload)
                function(reader, "x", plain)
                self.assertEqual(raw_bytes(plain), raw_bytes(payload))

    def test_tensor_subclasses_and_instance_pointer_overrides_keep_dispatch(self):
        payload, reader = self.fixture()
        class Subclass(torch.Tensor):
            pass
        target = torch.Tensor._make_subclass(Subclass, torch.empty_like(payload), False)
        reader.copy_into("x", target)
        self.assertEqual(raw_bytes(target), raw_bytes(payload))
        ordinary = torch.empty_like(payload)
        ordinary.data_ptr = lambda: (_ for _ in ()).throw(AssertionError("no raw pointer shortcut"))
        reader.copy_into("x", ordinary)
        self.assertEqual(raw_bytes(ordinary), raw_bytes(payload))

    def test_real_private_pager_maps_pins_and_immutable_source_remain_isolated(self):
        O = importlib.import_module(PACKAGE + ".offload")
        payload, reader = self.fixture()
        checksum = hashlib.sha256(self.path.read_bytes()).hexdigest()
        class StorageOnly(N.NativePackedModuleMixin, torch.nn.Module):
            def __init__(self):
                super().__init__(); self._init_native_paging()
                self.register_buffer("weight", self._native_buffer("weight", tuple(payload.shape), fill=None))
                self._finish_native_paging()
        pager = N.NativeCorePager(Path(self.directory.name) / "private-pages", cpu_hot_bytes=0, chunk_bytes=65536)
        self.addCleanup(pager.close)
        with pager.construction(from_checkpoint=True): owner = StorageOnly()
        reader.copy_into("x", owner.weight)
        pager.finish_load()
        pager.bind_names((("storage", owner),))
        policy = O.ResourcePolicy(Path(self.directory.name))  # No allocation/brain or provider is started.
        pager.shared_resource_policy = policy
        pin = pager.pin_cpu_source(owner, expected_name="storage", expected_policy=policy)
        try:
            pointer, version = owner.weight.data_ptr(), owner.weight._version
            reader.copy_into("x", owner.weight)
            self.assertEqual(owner.weight._version - version, 3)
            self.assertEqual(owner.weight.data_ptr(), pointer)
            self.assertEqual(pager._owners[owner].pins, 1)
            with self.assertRaisesRegex(RuntimeError, "changed"): pin.require()
        finally: pin.close()
        exported = owner.weight.detach()
        owner.weight.fill_(17)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), checksum)
        report = pager.close()
        self.assertFalse(report["mappingForceClosed"])
        self.assertTrue(bool(exported.eq(17).all()))

    def test_callback_can_enter_an_effectful_mode_before_later_chunks(self):
        payload, reader = self.fixture()
        class Observe(TorchDispatchMode):
            def __init__(self): self.copies = 0
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                if function is torch.ops.aten.copy_.default: self.copies += 1
                return function(*args, **(kwargs or {}))
        mode, target, calls = Observe(), torch.empty_like(payload), []
        def callback(*_event):
            calls.append(None)
            if len(calls) == 1: mode.__enter__()
        try: reader.copy_into("x", target, on_chunk=callback)
        finally: mode.__exit__(None, None, None)
        self.assertEqual(mode.copies, 2)
        self.assertEqual(raw_bytes(target), raw_bytes(payload))


if __name__ == "__main__": unittest.main()
