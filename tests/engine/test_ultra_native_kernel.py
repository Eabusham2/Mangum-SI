"""Compile/run only the tiny standalone Ultra arithmetic library in temp space.

No Torch, saved brain, model constructor, training data or application process.
This is CPU numerical evidence, not a Metal/device/package verification claim.
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_native_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
K = importlib.import_module(PACKAGE + ".ultra_native_kernel")
C = importlib.import_module(PACKAGE + ".ultra_connections")
R = importlib.import_module(PACKAGE + ".ultra_cortex")


class UltraNativeArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
        if compiler is None or sys.platform == "win32":
            raise unittest.SkipTest("standalone CPU ABI fixture needs a POSIX C++ compiler")
        cls.scratch = tempfile.TemporaryDirectory(prefix="omni-ultra-kernel-test-")
        cls.path = Path(cls.scratch.name) / ("ultra.dylib" if sys.platform == "darwin" else "ultra.so")
        source = ROOT / "engine/omni_core/kernels/ultra_weighted_ternary.cpp"
        try:
            subprocess.run([compiler, "-std=c++17", "-O2", "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(source), "-o", str(cls.path)], check=True, capture_output=True, timeout=30)
            cls.sha256 = hashlib.sha256(cls.path.read_bytes()).hexdigest()
            cls.kernel = K.UltraNativeKernel(cls.path, expected_sha256=cls.sha256)
        except BaseException:
            cls.scratch.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    @staticmethod
    def matrix(rows=4, columns=26):
        count = rows * columns
        return C.UltraConnectionMatrix.from_values(rows, columns,
            ((i % 3) - 1 for i in range(count)),
            ((i % 26) + 1 for i in range(count)),
            (i % 16 for i in range(count)))

    def test_all_strengths_and_signed_byte_forward_match_exact_reference(self):
        matrix = self.matrix()
        values = [[(i * 17 + batch) % 256 - 128 for i in range(26)] for batch in range(3)]
        self.assertEqual(self.kernel.forward(matrix, values, dtype="i8"), matrix.forward(values))

    def test_projection_rows_keep_their_bits_across_cpu_batch_sizes(self):
        width, rows = 257, 5
        matrix = self.matrix(rows, width)
        matrix = matrix.with_parallel_contact(4, 256, sign=1, strength=26)
        matrix = matrix.with_parallel_contact(4, 256, sign=-1, strength=25)
        integer = [[(17 * col + 31 * sample) % 256 - 128 for col in range(width)] for sample in range(8)]
        for dtype, fmt in (("i8", "q"), ("f32", "f"), ("f64", "d")):
            values = integer if dtype == "i8" else [[value * 0.013 * (sample + 1) for value in row]
                for sample, row in enumerate(integer)]
            bits = struct.Struct("<" + fmt * rows)
            serial = [bits.pack(*self.kernel.forward(matrix, [row], dtype=dtype)[0]) for row in values]
            for count in (2, 4, 8):
                with self.subTest(dtype=dtype, count=count):
                    actual = self.kernel.forward(matrix, values[-count:], dtype=dtype)
                    self.assertEqual([bits.pack(*row) for row in actual], serial[-count:])

    def test_float_forward_and_adjoint_match_reference_across_row_padding(self):
        for width in (1, 3, 7, 8, 9, 13, 26, 33):
            matrix = self.matrix(5, width)
            inputs = [[((i * 7) % 19 - 9) / 8 for i in range(width)]]
            gradients = [[i / 8 for i in range(5)]]
            for dtype in ("f32", "f64"):
                with self.subTest(width=width, dtype=dtype):
                    self.assertEqual(self.kernel.forward(matrix, inputs, dtype=dtype), matrix.forward(inputs))
                    self.assertEqual(self.kernel.input_gradient(matrix, gradients, dtype=dtype), matrix.input_gradient(gradients))

    def test_large_signed_zero_f64_batch_preserves_late_nonzero_and_validation_order(self):
        rows, width, batch = 31, 255, 128
        matrix = self.matrix(rows, width)
        native = self.kernel._library.omni_ultra26_forward_f64
        inputs = (ctypes.c_double * (batch * width))(*(-0.0 if i % 2 else 0.0 for i in range(batch * width)))
        output = (ctypes.c_double * (batch * rows))(*([81.] * (batch * rows)))

        def project(signs=matrix.signs, strengths=matrix.strengths, resistance=matrix.resistance):
            return native(inputs, ctypes.c_char_p(signs), ctypes.c_char_p(strengths), ctypes.c_char_p(resistance),
                batch, width, rows, len(signs), len(strengths), len(resistance), output)

        self.assertEqual(project(), 0)
        self.assertEqual(bytes(output), bytes(ctypes.sizeof(output)))  # positive zero, not just ==0
        inputs[-1] = 0.25
        self.assertEqual(project(), 0)
        self.assertEqual(bytes(output)[:(batch - 1) * rows * 8], bytes((batch - 1) * rows * 8))
        self.assertEqual(list(output)[-rows:], [matrix.contact(row, width - 1).weight * .25 for row in range(rows)])

        inputs[-1] = float("nan")
        sentinel = bytes(output)
        self.assertEqual(project(), 4)
        self.assertEqual(bytes(output), sentinel)
        # A bad final packed sign is rejected before even the nonfinite-input
        # check. No relaxed codec or partial zero output on either failure.
        self.assertEqual(project(signs=matrix.signs[:-1] + b"\xff"), 1)
        self.assertEqual(bytes(output), sentinel)

    def test_packaged_and_direct_binding_provenance_stay_stdlib_only(self):
        directory = Path(self.scratch.name) / "packaged"
        (directory / "kernels").mkdir(parents=True)
        shutil.copy2(ROOT / "engine/omni_core/kernels/ultra_weighted_ternary.cpp", directory / "kernels/ultra_weighted_ternary.cpp")
        subprocess.run([sys.executable, str(ROOT / "scripts/build-ultra-native-kernels.py"),
            "--output-directory", str(directory / "native")], check=True, capture_output=True, timeout=60)
        script = """
import hashlib,importlib,pathlib,sys,types
namespace=types.ModuleType('stdlib_ultra_binding_probe')
namespace.__path__=[str(pathlib.Path(sys.argv[1])/'engine/omni_core')]
sys.modules[namespace.__name__]=namespace
kernel=importlib.import_module(namespace.__name__+'.ultra_native_kernel')
binding=importlib.import_module(namespace.__name__+'.basic_kernel_bindings')
proof=importlib.import_module(namespace.__name__+'.exact_prefix_reuse')
assert 'torch' not in sys.modules
packaged=kernel._load_packaged_ultra_kernel(pathlib.Path(sys.argv[2]),required=True)
direct=kernel.UltraNativeKernel(packaged.path,expected_sha256=packaged.sha256)
assert direct.sha256 == packaged.sha256
assert proof.native_pure_helper_codes(vars(kernel)) is not None
assert proof.native_pure_helper_codes(vars(binding)) is not None
original=binding._prototype.__code__
binding._prototype.__code__=(lambda value: None).__code__
try: assert proof.native_pure_helper_codes(vars(binding)) is None
finally: binding._prototype.__code__=original
original=binding._error_check.__defaults__
binding._error_check.__defaults__=(object(),)
try: assert proof.native_pure_helper_codes(vars(binding)) is None
finally: binding._error_check.__defaults__=original
assert proof.native_pure_helper_codes(vars(binding)) is not None
assert 'torch' not in sys.modules
"""
        subprocess.run([sys.executable, "-I", "-c", script, str(ROOT), str(directory)],
            check=True, capture_output=True, timeout=30)

    def test_parallel_contacts_keep_independent_forward_and_gradient_contributions(self):
        matrix = self.matrix(2, 3)
        matrix = matrix.with_parallel_contact(1, 2, sign=1, strength=26)
        matrix = matrix.with_parallel_contact(1, 2, sign=-1, strength=17)
        matrix = matrix.with_parallel_contact(0, 1, sign=1, strength=16)
        identity = matrix.identity()
        self.assertEqual(self.kernel.forward(matrix, [[1, 2, 3]], dtype="i8"), matrix.forward([[1, 2, 3]]))
        self.assertEqual(self.kernel.input_gradient(matrix, [[2, -3]]), matrix.input_gradient([[2, -3]]))
        self.assertEqual(matrix.identity(), identity)
        self.assertEqual(len(matrix.parallel), 3)

    def test_corrupt_final_strength_row_does_not_publish_partial_output(self):
        matrix = self.matrix(2, 1)
        source = (ctypes.c_int8 * 1)(1)
        output = (ctypes.c_int64 * 2)(999, 999)
        corrupt = bytes([0, 31])
        code = self.kernel._library.omni_ultra26_forward_i8(source,
            ctypes.c_char_p(matrix.signs), ctypes.c_char_p(corrupt), ctypes.c_char_p(matrix.resistance),
            1, 1, 2, len(matrix.signs), len(corrupt), len(matrix.resistance), output)
        self.assertEqual(code, 1)
        self.assertEqual(list(output), [999, 999])

    def test_native_loader_rejects_unverified_library(self):
        with self.assertRaisesRegex(ValueError, "integrity"):
            K.UltraNativeKernel(self.path, expected_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "explicit SHA256"):
            K.UltraNativeKernel(self.path, expected_sha256="not-a-checksum")

    def test_invalid_or_overflowing_activity_is_not_returned(self):
        matrix = self.matrix(2, 3)
        for values, dtype in (([[128, 0, 0]], "i8"), ([[True, 0, 0]], "i8"),
                              ([[float("nan"), 0, 0]], "f64"), ([[1e308, 1e308, 1e308]], "f32"),
                              ([[1e308, 1e308, 1e308]], "f64")):
            with self.subTest(dtype=dtype, values=values):
                with self.assertRaises(ValueError):
                    self.kernel.forward(matrix, values, dtype=dtype)

    def test_native_and_reference_executors_keep_ownership_and_reservations(self):
        charges = []
        def reserve(amount, label):
            charges.append([amount, label, False])
            return lambda: charges[-1].__setitem__(2, True)
        executor = K.UltraProjectionExecutor(native=self.kernel, reserve=reserve)
        matrix = self.matrix(2, 3)
        self.assertEqual(executor.forward(matrix, [[1, 2, 3]]), matrix.forward([[1, 2, 3]]))
        self.assertEqual(executor.input_gradient(matrix, [[.5, .75]]), matrix.input_gradient([[.5, .75]]))
        self.assertEqual(executor.status()["backend"], "cpu-native-ultra-abi2")
        self.assertTrue(all(held[2] for held in charges))
        self.assertFalse(K.UltraProjectionExecutor().status()["nativeVerified"])

    def test_actual_cortical_owner_can_execute_its_packed_projections_natively(self):
        native = R.UltraCorticalRegion("native", 3, seed=55,
            projection_executor=K.UltraProjectionExecutor(native=self.kernel))
        reference = R.UltraCorticalRegion("native", 3, seed=55)
        for _ in range(4):
            actual = native.advance([.25, .5, .75], context=[.1, .2, .3])
            expected = reference.advance([.25, .5, .75], context=[.1, .2, .3])
            for a, b in zip(actual.activity, expected.activity):
                self.assertAlmostEqual(a, b, places=7)
            self.assertEqual(native.learn([.5, .4, .3]), reference.learn([.5, .4, .3]))
        self.assertEqual(native.capture(), reference.capture())
        self.assertTrue(native.inventory()["projectionBackend"]["nativeVerified"])


if __name__ == "__main__":
    unittest.main()
