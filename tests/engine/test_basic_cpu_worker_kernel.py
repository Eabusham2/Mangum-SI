"""Temporary native Basic worker/stock pairs; no Torch or brain construction."""
from __future__ import annotations

import ctypes
import importlib
import importlib.util
import itertools
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from . import test_basic_native_kernel as stock


K = importlib.import_module(stock.PACKAGE + ".basic_cpu_worker_kernel")


def builder(name):
    path = stock.ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location("_basic_cpu_worker_test_" + path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Fenv(ctypes.Structure):
    # Apple arm64 fenv.h: the status register comes before the control register.
    _fields_ = [("status", ctypes.c_uint64), ("control", ctypes.c_uint64)]


@unittest.skipUnless(K.cpu_worker_runtime_supported(), "needs Darwin arm64 native worker image")
class BasicCPUWorkerKernelCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        owned = tempfile.TemporaryDirectory(prefix="omni-basic-cpu-worker-contract-")
        cls.addClassCleanup(owned.cleanup)
        cls.directory = Path(owned.name)
        ordinary, workers = cls.directory / "stock", cls.directory / "workers"
        cls.original_path = stock.ROOT / "engine/omni_core/kernels" / K.STOCK_SOURCE
        cls.original_sha = stock.sha(cls.original_path)
        builder("build-basic-native-kernels.py").build(ordinary)
        builder("build-basic-cpu-worker-kernel.py").build(workers)
        cls.ordinary = stock.K.load_basic_native_kernel(ordinary)
        cls.worker_image, cls.workers = K.load_basic_cpu_worker_kernel(workers)
        cls.workers_directory = workers
        process = ctypes.CDLL(None)
        cls.getenv, cls.setenv = process.fegetenv, process.fesetenv
        cls.getenv.argtypes = cls.setenv.argtypes = [ctypes.POINTER(_Fenv)]
        cls.getenv.restype = cls.setenv.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        if stock.sha(cls.original_path) != cls.original_sha:
            raise AssertionError("optional worker component changed the stock ABI3 source")

    def _input(self, samples, width, rows, *, tiny=False):
        count = width * rows
        layout = stock.L.BasicTernarySpec(count)
        if tiny:
            # Change the first rank byte so it cannot trigger the special
            # neutral-byte refusal; the other output rows still multiply
            # the selected subnormal by a positive half gain.
            trits = itertools.chain((0,), itertools.repeat(1, count - 1))
            scales = itertools.repeat(0.5, layout.groups)
            activity = (ctypes.c_uint32 * (samples * width))()
            activity[0] = 1  # Smallest positive F32 subnormal, half rounds to zero.
        else:
            trits = itertools.islice(itertools.cycle((1, 0, -1, 1, -1, 0, -1, 1, 1)), count)
            scales = itertools.islice(itertools.cycle((0.03125, 5.25, 0.5, 1.0)), layout.groups)
            activity = stock.floats([(index % 103 - 57) / 13 for index in range(samples * width)])
        codes = stock.raw(b"".join(stock.C.iter_pack_trits(trits, count)))
        shared = stock.raw(b"".join(stock.C.iter_pack_scales(scales, layout.groups)))
        return (activity, len(activity), codes, len(codes), shared, len(shared), samples, width, rows)

    def _invoke(self, function, args, *more, status=0, control=0):
        before, after = _Fenv(), _Fenv()
        self.assertEqual(self.getenv(ctypes.byref(before)), 0)
        output = (ctypes.c_uint32 * (args[6] * args[8]))()
        work = stock.scratch()
        ctypes.memset(output, 0xAE, ctypes.sizeof(output))
        ctypes.memset(work, 0x5A, ctypes.sizeof(work))
        try:
            code = self.setenv(ctypes.byref(_Fenv(status, control)))
            if code:
                raise AssertionError("cannot set private test floating environment")
            result = function(*args, output, len(output), work, ctypes.sizeof(work), *more)
            code = self.getenv(ctypes.byref(after))
            if code:
                raise AssertionError("cannot read private test floating environment")
        finally:
            self.assertEqual(self.setenv(ctypes.byref(before)), 0)
        return result, bytes(output), bytes(work), after.status, after.control

    def test_prefill_and_single_token_use_exact_stock_cells_and_scratch(self):
        for shape, counts in (((16, 256, 256), (2, 4)), ((17, 257, 256), (2, 4)),
                              ((1, 2048, 521), (2, 4)), ((1, 3000, 549), (2, 4))):
            args = self._input(*shape)
            expected = self._invoke(self.ordinary.omni_basic_radix3_forward_f32, args)
            self.assertEqual(expected[0], 0)
            samples, width, rows = shape
            if samples > 1:
                solo_rows = []
                for sample in range(samples):
                    start = sample * width * ctypes.sizeof(ctypes.c_float)
                    solo = (ctypes.byref(args[0], start), width, *args[2:6], 1, width, rows)
                    result = self._invoke(self.ordinary.omni_basic_radix3_forward_f32, solo)
                    self.assertEqual(result[0], 0, (shape, sample))
                    solo_rows.append(result[1])
                self.assertEqual(expected[1], b"".join(solo_rows), shape)
            for count in counts:
                with self.subTest(shape=shape, count=count):
                    self.assertEqual(self._invoke(self.workers, args, count), expected)

    def test_sticky_status_from_noncaller_partition_is_reproduced(self):
        args = self._input(16, 256, 256, tiny=True)
        # Only the last sample is nonzero; it cannot run on caller part 0.
        args[0][0] = 0
        args[0][15 * 256] = 1
        for initial in (0, 0x10):
            expected = self._invoke(self.ordinary.omni_basic_radix3_forward_f32, args, status=initial)
            self.assertEqual(expected[0], 0)
            self.assertTrue(expected[3] & 0x08, "the control must raise its F32 underflow flag")
            self.assertEqual(self._invoke(self.workers, args, 4, status=initial), expected)

    def test_decline_leaves_output_scratch_and_floating_environment_untouched(self):
        args = self._input(16, 256, 256)
        expected = (K.WORKERS_UNAVAILABLE, bytes([0xAE]) * (4 * 16 * 256),
                    bytes([0x5A]) * stock.K.BASIC_SCRATCH_BYTES, 0x10, 1 << 24)
        self.assertEqual(self._invoke(self.workers, args, 4, status=0x10, control=1 << 24), expected)
        expected = (*expected[:4], 0)
        self.assertEqual(self._invoke(self.workers, args, 3, status=0x10), expected)
        for byte in range(26):
            args[2][byte] = 255
        self.assertNotEqual(self._invoke(self.ordinary.omni_basic_radix3_forward_f32, args)[0], 0)
        self.assertEqual(self._invoke(self.workers, args, 4, status=0x10), expected)

    def test_companion_identity_is_optional_but_not_substitutable(self):
        with tempfile.TemporaryDirectory(prefix="omni-basic-cpu-worker-damaged-") as root:
            root = Path(root)
            self.assertIsNone(K.load_basic_cpu_worker_kernel(root))
            library = root / K.WORKER_LIBRARY
            shutil.copyfile(self.workers_directory / K.WORKER_LIBRARY, library)
            with patch.object(K.ctypes, "CDLL", side_effect=AssertionError("an incomplete pair must not load")):
                with self.assertRaises(FileNotFoundError):
                    K.load_basic_cpu_worker_kernel(root)
            manifest = json.loads((self.workers_directory / K.WORKER_MANIFEST).read_bytes())
            manifest["stockSourceSha256"] = "0" * 64
            (root / K.WORKER_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(K.ctypes, "CDLL", side_effect=AssertionError("an unverified pair must not load")):
                with self.assertRaisesRegex(ValueError, "identity"):
                    K.load_basic_cpu_worker_kernel(root)
