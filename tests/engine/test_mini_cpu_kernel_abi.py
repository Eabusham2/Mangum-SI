"""Direct Mini ABI1 arithmetic checks, without loading the app or a brain."""

import ctypes
import importlib
from pathlib import Path
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "engine/omni_core"
# Import the actual reference modules without running omni_core.__init__.
REFERENCE_PACKAGE = "_omni_mini_cpu_abi_reference"
reference = types.ModuleType(REFERENCE_PACKAGE)
reference.__path__ = [str(CORE)]
sys.modules[REFERENCE_PACKAGE] = reference
mini = importlib.import_module(REFERENCE_PACKAGE + ".mini_littlebit")
PackedMiniProjection = importlib.import_module(REFERENCE_PACKAGE + ".mini_littlebit_ops").PackedMiniProjection


def unit_path(m, n, rank, *, h=1.0, g=1.0, latent=1.0):
    return mini.MiniPath((h,) * m, (g,) * n, (latent,) * rank, (1,) * (m * rank), (1,) * (n * rank))


def projection(m, n, *paths, rank=1):
    layout = mini.MiniLayout(m, n, (rank,) * len(paths))
    return PackedMiniProjection(layout, mini.pack_payload(layout, paths))


class MiniCPUKernelABI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform not in ("darwin", "linux") or platform.machine() not in ("arm64", "aarch64", "x86_64"):
            raise unittest.SkipTest("direct local build fixture requires macOS or Linux on arm64/x86_64")
        compiler = shutil.which("clang++") or shutil.which("g++")
        if compiler is None:
            raise unittest.SkipTest("direct Mini ABI test requires a local C++17 compiler")
        source = CORE / "kernels/mini_littlebit.cpp"
        # A missing source is an explicit failing contract, not a skipped test.
        if not source.is_file():
            raise AssertionError("the Mini CPU ABI1 translation unit is missing")
        owned = tempfile.TemporaryDirectory(prefix="omni-mini-abi-test-")
        cls.addClassCleanup(owned.cleanup)
        lib = Path(owned.name) / ("mini.dylib" if sys.platform == "darwin" else "mini.so")
        subprocess.run([compiler, "-std=c++17", "-O3", "-fPIC", "-fvisibility=hidden", "-fno-fast-math",
                        "-ffp-contract=off", "-shared", str(source), "-o", str(lib)],
                       cwd=owned.name, check=True, timeout=30)
        cls.library = ctypes.CDLL(str(lib))
        cls.abi = cls.library.omni_mini_littlebit_kernel_abi
        cls.abi.argtypes, cls.abi.restype = (), ctypes.c_int
        cls.linear = cls.library.omni_mini_littlebit_linear_f64_v1
        p, u = ctypes.c_void_p, ctypes.c_uint64
        cls.linear.argtypes, cls.linear.restype = (p, u, u, u, u, u, p, u, u, p, u, p, u), ctypes.c_int

    def arguments(self, source, rows):
        m, n, ranks = source.layout.rows, source.layout.cols, source.layout.ranks
        packed = (ctypes.c_ubyte * len(source.payload)).from_buffer_copy(source.payload)
        inputs = (ctypes.c_double * (len(rows) * n))(*(v for row in rows for v in row))
        output_count, scratch_count = len(rows) * m, n + ranks[0]
        output = (ctypes.c_double * (output_count + 2))(*([123.0] * (output_count + 2)))
        scratch = (ctypes.c_double * (scratch_count + 2))(*([-456.0] * (scratch_count + 2)))
        step = ctypes.sizeof(ctypes.c_double)
        args = [packed, len(packed), m, n, ranks[0], ranks[1] if len(ranks) == 2 else 0,
                inputs, len(inputs), len(rows), ctypes.byref(output, step), output_count,
                ctypes.byref(scratch, step), scratch_count]
        return args, (packed, inputs, output, scratch)

    def check_exact(self, source, rows):
        args, (packed, inputs, output, scratch) = self.arguments(source, rows)
        input_bytes = bytes(inputs)
        expected = tuple(v for row in rows for v in source.forward(row))
        self.assertEqual(self.linear(*args), 0)
        self.assertEqual(struct.pack(f"<{len(expected)}d", *output[1:-1]),
                         struct.pack(f"<{len(expected)}d", *expected))
        self.assertEqual((output[0], output[-1], scratch[0], scratch[-1]), (123.0, 123.0, -456.0, -456.0))
        self.assertEqual(bytes(inputs), input_bytes)
        self.assertEqual(bytes(packed), source.payload)
        return tuple(output[1:-1])

    def test_batch_bitwise_matches_reference_for_padded_and_byte_aligned_signs(self):
        self.assertEqual(self.abi(), 1)
        rng = random.Random(431)
        scales = (0.0, -0.0, 2.0 ** -24, -(2.0 ** -24), 2.0 ** -14, 1.0005, -0.625, 1.75, 65504.0, -65504.0)
        for m, n, rank, path_count, batch in ((3, 9, 1, 1, 1), (7, 11, 2, 2, 32), (8, 8, 4, 2, 3), (5, 3, 3, 1, 4)):
            with self.subTest(shape=(m, n), rank=rank, path_count=path_count, batch=batch):
                paths = [mini.MiniPath(*(tuple(rng.choices(scales, k=k)) for k in (m, n, rank)),
                                       *(tuple(rng.choices((-1, 1), k=k)) for k in (m * rank, n * rank)))
                         for _ in range(path_count)]
                rows = tuple(tuple(rng.uniform(-1.0, 1.0) for _ in range(n)) for _ in range(batch))
                self.check_exact(projection(m, n, *paths, rank=rank), rows)

    def test_preserves_ordered_sums_and_does_not_fuse_path_product_and_addition(self):
        huge = float(1 << 53)
        self.assertEqual(self.check_exact(projection(1, 3, unit_path(1, 3, 1)), ((huge, 1.0, -huge),)), (0.0,))

        all_plus = (1, 1, 1)
        path = mini.MiniPath(all_plus, all_plus, all_plus, all_plus * 3, (*all_plus, 1, -1, 1, -1, -1, -1))
        self.assertEqual(self.check_exact(projection(3, 3, path, rank=3), ((huge / 2, huge / 2, 1.0),)), (0.0,) * 3)

        first = mini.MiniPath((-1.0, -1.0), (1.0, 0.0), (1.0,), (1, 1), (1, 1))
        second = mini.MiniPath((1.0 + 2.0 ** -10,) * 2, (0.0, 1.0), (1.0,), (1, 1), (1, 1))
        # A fused second-path multiply+add leaves 2**-62 rather than +0.
        row = (float.fromhex("0x1.0040000000001p0"), float.fromhex("0x1.0000000000001p0"))
        self.assertEqual(self.check_exact(projection(2, 2, first, second), (row,)), (0.0, 0.0))

    def test_binary16_conversion_and_binary64_subnormals(self):
        smallest = float.fromhex("0x0.0000000000001p-1022")
        self.check_exact(projection(1, 1, unit_path(1, 1, 1)), ((-smallest,), (smallest,), (0.0,), (-0.0,)))
        # Exercise all binary16 exponent classes, both signs and representative mantissas.
        # The only summation has one term, so the decoded nonzero value is directly visible.
        for bits in (sign | exponent << 10 | fraction
                     for sign in (0, 0x8000) for exponent in range(31) for fraction in (0, 1, 511, 1023)):
            scale, = struct.unpack("<e", struct.pack("<H", bits))
            path = unit_path(1, 1, 1, h=scale)
            self.check_exact(projection(1, 1, path), ((1.0,),))

    def check_refused_before_write(self, args, buffers):
        originals = tuple(map(bytes, buffers))
        self.assertNotEqual(self.linear(*args), 0)
        self.assertEqual(tuple(map(bytes, buffers)), originals)

    def test_refuses_noncanonical_layouts_and_inexact_extents(self):
        source = projection(3, 5, unit_path(3, 5, 1))
        args, buffers = self.arguments(source, ((1.0,) * 5,))
        cases = [(i, args[i] + delta) for i in (1, 7, 10, 12) for delta in (-1, 1)]
        cases += [(2, 0), (3, 0), (4, 0), (4, 4), (5, 2), (8, 0), (8, 33),
                  (2, (1 << 64) - 1), (3, 1 << 63), (12, (1 << 64) - 1)]
        for index, value in cases:
            with self.subTest(index=index, value=value):
                bad = args.copy()
                bad[index] = value
                self.check_refused_before_write(bad, buffers)

        square = projection(2, 2, unit_path(2, 2, 1), unit_path(2, 2, 1))
        bad, buffers = self.arguments(square, ((1.0, 1.0),))
        bad[4] = bad[5] = 2  # Two equal rank-2 paths exceed capacity 2.
        self.check_refused_before_write(bad, buffers)

    def test_refuses_null_misaligned_overflowing_and_aliased_spans(self):
        source = projection(3, 5, unit_path(3, 5, 1))
        args, buffers = self.arguments(source, ((1.0,) * 5,))
        limit = (1 << (8 * ctypes.sizeof(ctypes.c_void_p))) - 1
        pointers = (0, 6, 9, 11)
        cases = [(i, value) for i in pointers for value in (None, ctypes.c_void_p(limit - 7))]
        cases += [(i, ctypes.byref(buffers[1], 1)) for i in pointers[1:]]
        cases += [(a, args[b]) for i, a in enumerate(pointers) for b in pointers[i + 1:]]
        # Not just an identical pointer: these spans intersect for one double.
        cases += [(11, ctypes.byref(buffers[2], 3 * ctypes.sizeof(ctypes.c_double)))]
        for index, value in cases:
            with self.subTest(index=index, replacement=value):
                bad = args.copy()
                bad[index] = value
                self.check_refused_before_write(bad, buffers)

    def test_refuses_bad_padding_and_nonfinite_scales_or_activations_in_later_paths_or_rows(self):
        m, n = 3, 5
        path = unit_path(m, n, 1)
        source = projection(m, n, path, path)
        args, buffers = self.arguments(source, ((1.0,) * n,) * 2)
        packed, inputs, *_ = buffers
        second = len(packed) // 2
        for offset, code in ((second + 1, 0x7C), (second + 2 * m + 1, 0xFE), (len(packed) - 2, 0x80),
                             (len(packed) - 1, 0x80)):
            with self.subTest(offset=offset):
                original = packed[offset]
                packed[offset] = code
                self.check_refused_before_write(args, buffers)
                packed[offset] = original
        for value in (float("inf"), float("-inf"), float("nan")):
            inputs[-1] = value
            self.check_refused_before_write(args, buffers)

    def test_refuses_nonfinite_products_and_reductions_even_with_finite_inputs(self):
        top = sys.float_info.max
        path = unit_path(2, 2, 1)
        cases = (
            (projection(2, 2, unit_path(2, 2, 1, g=2.0)), (top, 0.0)),
            (projection(2, 2, path), (top, top)),  # column accumulation
            (projection(2, 2, unit_path(2, 2, 1, latent=2.0)), (top, 0.0)),
            (projection(2, 2, unit_path(2, 2, 2), rank=2), (top, 0.0)),  # rank accumulation
            (projection(2, 2, unit_path(2, 2, 1, h=2.0)), (top, 0.0)),
            (projection(2, 2, path, path), (top, 0.0)),  # path accumulation
        )
        for index, (source, row) in enumerate(cases):
            with self.subTest(stage=index):
                args, _ = self.arguments(source, (row,))
                self.assertNotEqual(self.linear(*args), 0)
