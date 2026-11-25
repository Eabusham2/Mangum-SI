"""NEW stdlib/ctypes TABLE ABI4 controls; no model or neural runtime.

An explicitly selected local build writes only its owned temporary directory.
This tests arithmetic and artifact validation, not a live RCC/Basic factory,
learning wave, installed package, accelerator or public architecture.
"""
import ctypes
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_omni_basic_table_abi_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "engine/omni_core")]
    sys.modules[PACKAGE] = package
L = importlib.import_module(PACKAGE + ".basic_ternary_layout")
C = importlib.import_module(PACKAGE + ".basic_ternary_codec")
K = importlib.import_module(PACKAGE + ".basic_table_kernel")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def raw(data):
    return (ctypes.c_ubyte * len(data)).from_buffer_copy(data)


def floats(values):
    return (ctypes.c_float * len(values))(*values)


def scratch():
    return (ctypes.c_uint64 * (K.BASIC_TABLE_SCRATCH_BYTES // 8))()


def wire(values, scales=None):
    spec = L.BasicTernarySpec(len(values))
    scales = [1.] * spec.groups if scales is None else scales
    scale_data = b"".join(C.iter_pack_scales(scales, spec.groups))
    effective = [struct.unpack_from("<e", scale_data, offset)[0]
        for offset in range(0, len(scale_data), 2)]
    return spec, raw(b"".join(C.iter_pack_trits(values, spec.count))), raw(scale_data), effective


def f32(value):
    return ctypes.c_float(value).value


class BasicNativeTablesKernelCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_paths = [ROOT / "engine/omni_core/kernels" / name for name in
            ("weighted_ternary.cpp", "ultra_weighted_ternary.cpp", "basic_radix3.cpp")]
        cls.old_paths = [path for path in cls.old_paths if path.is_file()]
        native = ROOT / "engine/omni_core/native"
        if native.is_dir():
            cls.old_paths.extend(path for path in native.iterdir() if path.is_file())
        cls.old_hashes = {path: sha(path) for path in cls.old_paths}
        cls.directory = Path(tempfile.mkdtemp(prefix="omni-basic-table-abi4-tests-"))
        cls.retain = True
        cls.addClassCleanup(cls.retire)
        spec = importlib.util.spec_from_file_location("omni_basic_table_component_builder",
            ROOT / "scripts/build-basic-table-native-kernels.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        cls.manifest = builder.build(cls.directory)
        cls.library = K.load_basic_table_kernel(cls.directory)
        if cls.library is None:
            raise AssertionError("actual temporary TABLE artifact did not load")
        cls.retain = False

    @classmethod
    def retire(cls):
        print("BASIC_TABLE_ABI4_ARTIFACT " + json.dumps({"path": str(cls.directory),
            "retained": cls.retain, "neuralRuntime": False, "resourcePolicyQualified": False}), flush=True)
        if not cls.retain:
            shutil.rmtree(cls.directory)

    def tearDown(self):
        result = None if self._outcome is None else self._outcome.result
        if result is None or any(test is self or getattr(test, "test_case", None) is self
                for test, _error in result.failures + result.errors):
            type(self).retain = True

    @classmethod
    def tearDownClass(cls):
        try:
            unchanged = {path: sha(path) for path in cls.old_paths} == cls.old_hashes
        except BaseException:
            cls.retain = True
            raise
        if not unchanged:
            cls.retain = True
            raise AssertionError("TABLE build changed existing ABI3/Ultra source or installed artifacts")

    def test_closed_abi4_artifact_scratch_and_loader_refusals(self):
        self.assertEqual(self.library.omni_basic_radix3_tables_kernel_abi(), 4)
        self.assertEqual(self.manifest["abi"], 4)
        self.assertEqual(self.manifest["scratchBytes"], 2208)
        self.assertEqual(self.manifest["scratchAlignment"], 8)
        self.assertEqual(self.manifest["file"], K.basic_table_library_name())
        self.assertFalse((self.directory / "basic-manifest.json").exists())
        with tempfile.TemporaryDirectory(prefix="omni-basic-table-missing-") as missing, \
                patch.object(K.ctypes, "CDLL", side_effect=AssertionError("missing table must not load")):
            self.assertIsNone(K.load_basic_table_kernel(missing))
        for field, value in (("abi", True), ("abi", 3), ("version", 1.),
                ("scratchBytes", 160), ("scratchAlignment", 4), ("sourceSha256", "0" * 64)):
            with tempfile.TemporaryDirectory(prefix="omni-basic-table-corrupt-") as temporary:
                directory = Path(temporary)
                shutil.copy2(self.directory / self.manifest["file"], directory / self.manifest["file"])
                (directory / "basic-tables-manifest.json").write_text(
                    json.dumps(dict(self.manifest, **{field: value})), encoding="utf-8")
                with patch.object(K.ctypes, "CDLL", side_effect=AssertionError("unverified table must not load")):
                    with self.assertRaises(RuntimeError):
                        K.load_basic_table_kernel(directory)
        # Other contract modules may have already imported Torch in this
        # runner. Test the actual built artifact in a genuinely cold process.
        code = """
import importlib, sys, types
package = types.ModuleType('cold_basic_table')
package.__path__ = [sys.argv[1]]
sys.modules[package.__name__] = package
kernel = importlib.import_module('cold_basic_table.basic_table_kernel')
library = kernel.load_basic_table_kernel(sys.argv[2])
assert library.omni_basic_radix3_tables_kernel_abi() == 4
assert 'torch' not in sys.modules
"""
        process = subprocess.run([sys.executable, "-I", "-S", "-c", code,
            str(ROOT / "engine/omni_core"), str(self.directory)],
            cwd=ROOT, capture_output=True, text=True, timeout=15)
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_row_and_column_gathers_match_groupwise_wire_with_repeats_and_padding(self):
        for rows, columns in ((3, 43), (5, 137), (133, 3)):
            values = [((index * 17 + index // 9) % 3) - 1 for index in range(rows * columns)]
            values[:columns] = [0] * columns
            groups = L.BasicTernarySpec(len(values)).groups
            spec, codes, scales, effective = wire(values, [.25 + (group % 7) * .125 for group in range(groups)])
            for axis, entries, width in ((0, rows, columns), (1, columns, rows)):
                for integer in (ctypes.c_int32, ctypes.c_int64):
                    selected = [entries - 1, 0, entries - 1, min(1, entries - 1)]
                    indices = (integer * len(selected))(*selected)
                    for first, count in ((0, width), (min(1, width), max(0, width - 1)), (width, 0)):
                        output, work = floats([321.] * (len(selected) * count)), scratch()
                        status = self.library.omni_basic_radix3_gather_f32(codes, spec.code_bytes, scales,
                            spec.scale_bytes, rows, columns, indices, len(indices), ctypes.sizeof(integer),
                            axis, 0 if axis == 0 else -1, first, count, output, len(output), work, ctypes.sizeof(work))
                        self.assertEqual(status, 0, (rows, columns, axis, first, count))
                        logical = [index * columns + feature if axis == 0 else feature * columns + index
                            for index in selected for feature in range(first, first + count)]
                        self.assertEqual(list(output), [f32(values[index] * effective[index // 128]) for index in logical])

    def test_scores_norms_nearest_and_activity_adjoint_match_double_reference_across_code_windows(self):
        for dimensions, count, samples in ((1, 1, 1), (7, 73, 2), (3, 259, 2), (133, 5, 1)):
            values = [((index * 37 + index // 7) % 3) - 1 for index in range(dimensions * count)]
            groups = L.BasicTernarySpec(len(values)).groups
            spec, codes, scales, effective = wire(values, [.25 + (group % 9) * .125 for group in range(groups)])
            weights = [value * effective[index // 128] for index, value in enumerate(values)]
            inputs = floats([((index * 11) % 23 - 11) / 8 for index in range(samples * dimensions)])
            gradient = floats([((index * 5) % 13 - 6) / 16 for index in range(samples * count)])
            expected_norms = [sum(weights[feature * count + code] ** 2 for feature in range(dimensions))
                for code in range(count)]
            expected_scores = [f32(2 * sum(float(inputs[sample * dimensions + feature]) * weights[feature * count + code]
                for feature in range(dimensions)) - expected_norms[code]) for sample in range(samples) for code in range(count)]
            for first, take in ((0, count), (min(1, count), max(0, count - 1)), (count, 0)):
                output, norms, work = floats([321.] * (samples * take)), floats([321.] * take), scratch()
                self.assertEqual(self.library.omni_basic_radix3_column_scores_f32(inputs, len(inputs), codes,
                    spec.code_bytes, scales, spec.scale_bytes, samples, dimensions, count, first, take,
                    output, len(output), work, ctypes.sizeof(work)), 0)
                self.assertEqual(list(output), [expected_scores[sample * count + code]
                    for sample in range(samples) for code in range(first, first + take)])
                self.assertEqual(self.library.omni_basic_radix3_column_norms_f32(codes, spec.code_bytes,
                    scales, spec.scale_bytes, dimensions, count, first, take, norms, len(norms), work, ctypes.sizeof(work)), 0)
                self.assertEqual(list(norms), [f32(value) for value in expected_norms[first:first + take]])
            nearest, work = (ctypes.c_int64 * samples)(*([-1] * samples)), scratch()
            self.assertEqual(self.library.omni_basic_radix3_nearest_i64(inputs, len(inputs), codes, spec.code_bytes,
                scales, spec.scale_bytes, samples, dimensions, count, nearest, samples, work, ctypes.sizeof(work)), 0)
            self.assertEqual(list(nearest), [max(range(count), key=lambda code: expected_scores[sample * count + code])
                for sample in range(samples)])
            for first, take in ((0, dimensions), (dimensions - 1, 1), (dimensions, 0)):
                output = floats([321.] * (samples * take))
                self.assertEqual(self.library.omni_basic_radix3_score_input_gradient_f32(gradient, len(gradient),
                    codes, spec.code_bytes, scales, spec.scale_bytes, samples, dimensions, count, first, take,
                    output, len(output), work, ctypes.sizeof(work)), 0)
                self.assertEqual(list(output), [f32(sum(2 * float(gradient[sample * count + code]) * weights[feature * count + code]
                    for code in range(count))) for sample in range(samples) for feature in range(first, first + take)])
        # Strict comparison across separate128-code windows picks the first
        # F32-equal score; there is no random or last-window tie breaking.
        spec, codes, scales, _ = wire([0] * 259)
        inputs, output, work = floats([0.]), (ctypes.c_int64 * 1)(-1), scratch()
        self.assertEqual(self.library.omni_basic_radix3_nearest_i64(inputs, 1, codes, spec.code_bytes, scales,
            spec.scale_bytes, 1, 1, 259, output, 1, work, ctypes.sizeof(work)), 0)
        self.assertEqual(output[0], 0)

    def test_late_rank_padding_scale_index_and_activity_faults_publish_no_output(self):
        spec, good_codes, good_scales, _ = wire([0] * 129, [1., 2.])
        late = L.group_bit_span(spec, 1)
        bad_rank = bytearray(bytes(good_codes))
        bits = int.from_bytes(bad_rank[late.byte_start:late.byte_start + late.byte_count], "little")
        mask = ((1 << late.rank_bits) - 1) << late.bit_shift
        bits = (bits & ~mask) | (3 ** late.trits << late.bit_shift)
        bad_rank[late.byte_start:late.byte_start + late.byte_count] = bits.to_bytes(late.byte_count, "little")
        bad_padding = bytearray(bytes(good_codes)); bad_padding[-1] |= 128
        cases = [(raw(bad_rank), good_scales, 3), (raw(bad_padding), good_scales, 4)]
        for scale_bits in (0, 0x8000, 0xbc00, 0x7c00, 0x7c01):
            cases.append((good_codes, raw(bytes(good_scales[:2]) + scale_bits.to_bytes(2, "little")), 5))
        for codes, scales, expected in cases:
            output, inputs, work = floats([321.] * 129), floats([1.]), scratch()
            self.assertEqual(self.library.omni_basic_radix3_column_scores_f32(inputs, 1, codes, len(codes),
                scales, len(scales), 1, 1, 129, 0, 129, output, 129, work, ctypes.sizeof(work)), expected)
            self.assertEqual(list(output), [321.] * 129)
        for value in (math.inf, -math.inf, math.nan):
            inputs, output, work = floats([value]), floats([321.] * 129), scratch()
            self.assertEqual(self.library.omni_basic_radix3_column_scores_f32(inputs, 1, good_codes, spec.code_bytes,
                good_scales, spec.scale_bytes, 1, 1, 129, 0, 129, output, 129, work, ctypes.sizeof(work)), 8)
            self.assertEqual(list(output), [321.] * 129)
        for integer in (ctypes.c_int32, ctypes.c_int64):
            indices, output, work = (integer * 2)(0, 129), floats([321., 321.]), scratch()
            self.assertEqual(self.library.omni_basic_radix3_gather_f32(good_codes, spec.code_bytes, good_scales,
                spec.scale_bytes, 129, 1, indices, 2, ctypes.sizeof(integer), 0, -1, 0, 1,
                output, 2, work, ctypes.sizeof(work)), 10)
            self.assertEqual(list(output), [321., 321.])

    def test_gather_validates_unselected_groups_and_preserves_terminal_scratch(self):
        previous = [(-1, 1, 0)[i % 3] for i in range(128)]
        tail = [(0, 1, -1)[i % 3] for i in range(13)]
        trits = [0] * 128 + previous + tail
        spec, codes, scales, _ = wire(trits, [0.125, 0.5, 2.0])
        late = L.group_bit_span(spec, 2)
        self.assertEqual(late.trits, len(tail))
        corrupt_rank = bytearray(bytes(codes))
        end = late.byte_start + late.byte_count
        encoded = int.from_bytes(corrupt_rank[late.byte_start:end], "little")
        mask = ((1 << late.rank_bits) - 1) << late.bit_shift
        encoded = (encoded & ~mask) | (3 ** late.trits << late.bit_shift)
        corrupt_rank[late.byte_start:end] = encoded.to_bytes(late.byte_count, "little")
        corrupt_scale = bytes(scales)[:4] + b"\x00\x7c"
        padded = corrupt_rank[:-1] + bytes((corrupt_rank[-1] | 0x80,))

        def group_bytes(remainder, head, scale):
            return struct.pack("=7I128bf", remainder, *([0] * 6),
                *head, *previous[len(tail):], scale)

        rank_failure = group_bytes(1, [-1] * len(tail), 0.5)
        cases = (
            ("valid-empty-gather", codes, scales, (), 0, group_bytes(0, tail, 2.0)),
            ("unselected-rank", raw(corrupt_rank), scales, (0, 2), 3, rank_failure),
            ("unselected-scale", codes, raw(corrupt_scale), (0, 2), 5, group_bytes(0, tail, 0.5)),
            ("rank-first", raw(corrupt_rank), raw(corrupt_scale), (-1,), 3, rank_failure),
            ("padding-first", raw(padded), raw(corrupt_scale), (-1,), 4, None),
        )
        for name, packed, shared, ids, status, terminal in cases:
            with self.subTest(name=name):
                indices = (ctypes.c_int32 * len(ids))(*ids)
                output, work = floats([321.] * max(1, len(ids))), scratch()
                ctypes.memset(work, 0xa5, ctypes.sizeof(work))
                output_before, scratch_before = bytes(output), bytes(work)
                self.assertEqual(self.library.omni_basic_radix3_gather_f32(
                    packed, spec.code_bytes, shared, spec.scale_bytes, len(trits), 1, indices,
                    len(ids), ctypes.sizeof(ctypes.c_int32), 0, -1, 0, 1,
                    output, len(ids), work, ctypes.sizeof(work)), status)
                self.assertEqual(bytes(output), output_before)
                self.assertEqual(bytes(work), scratch_before if terminal is None
                    else terminal + scratch_before[len(terminal):])

    def test_pointer_alias_alignment_extent_and_empty_contracts(self):
        spec, codes, scales, _ = wire([0, 1, -1, 0])
        inputs, output, work = floats([1., 2.]), floats([321., 321.]), scratch()
        # Every normal declared range is backed by real storage; the only
        # invalid address is an overflowing span refused before dereference.
        backing = (ctypes.c_uint64 * (K.BASIC_TABLE_SCRATCH_BYTES // 8))()
        misaligned = (ctypes.c_uint64 * (K.BASIC_TABLE_SCRATCH_BYTES // 8 + 1))()
        for source, packed, target, temporary, size, expected in (
                (inputs, codes, inputs, work, ctypes.sizeof(work), 7),
                (inputs, codes, work, work, ctypes.sizeof(work), 7),
                (inputs, backing, output, backing, ctypes.sizeof(backing), 7),
                (inputs, codes, output, work, ctypes.sizeof(work) - 1, 6),
                (inputs, codes, output, ctypes.byref(misaligned, 1), K.BASIC_TABLE_SCRATCH_BYTES, 6),
                (None, codes, output, work, ctypes.sizeof(work), 7),
                (inputs, ctypes.c_void_p((1 << 64) - 1), output, work, ctypes.sizeof(work), 7)):
            before = [bytes(value) for value in (inputs, codes, scales, output, work, backing, misaligned)]
            status = self.library.omni_basic_radix3_column_scores_f32(source, 2, packed, spec.code_bytes, scales,
                spec.scale_bytes, 1, 2, 2, 0, 2, target, 2, temporary, size)
            self.assertEqual(status, expected)
            self.assertEqual([bytes(value) for value in (inputs, codes, scales, output, work, backing, misaligned)], before)
        self.assertEqual(self.library.omni_basic_radix3_column_scores_f32(inputs, 1, codes, spec.code_bytes,
            scales, spec.scale_bytes, 1, 2, 2, 0, 2, output, 2, work, ctypes.sizeof(work)), 2)
        self.assertEqual(self.library.omni_basic_radix3_column_scores_f32(inputs, 2, codes, spec.code_bytes,
            scales, spec.scale_bytes, 1, 2, 2, -1, 2, output, 2, work, ctypes.sizeof(work)), 1)
        self.assertEqual(self.library.omni_basic_radix3_column_scores_f32(None, 0, codes, spec.code_bytes,
            scales, spec.scale_bytes, 0, 2, 2, 0, 2, None, 0, work, ctypes.sizeof(work)), 0)
        self.assertEqual(self.library.omni_basic_radix3_column_scores_f32(inputs, 2, codes, spec.code_bytes,
            scales, spec.scale_bytes, 0, 1 << 54, 2, 0, 2, output, 2, work, ctypes.sizeof(work)), 1)
        self.assertEqual(list(output), [321., 321.])

    def test_late_f32_result_overflow_keeps_scores_nearest_and_adjoint_unpublished(self):
        spec, codes, scales, _ = wire([0, 0, 0, 1], [65504.])
        maximum = f32(3.4028234663852886e38)
        inputs, output, work = floats([0., maximum]), floats([321., 321.]), scratch()
        self.assertEqual(self.library.omni_basic_radix3_column_scores_f32(inputs, 2, codes, spec.code_bytes,
            scales, spec.scale_bytes, 1, 2, 2, 0, 2, output, 2, work, ctypes.sizeof(work)), 9)
        self.assertEqual(list(output), [321., 321.])
        nearest = (ctypes.c_int64 * 1)(-1)
        self.assertEqual(self.library.omni_basic_radix3_nearest_i64(inputs, 2, codes, spec.code_bytes,
            scales, spec.scale_bytes, 1, 2, 2, nearest, 1, work, ctypes.sizeof(work)), 9)
        self.assertEqual(nearest[0], -1)
        self.assertEqual(self.library.omni_basic_radix3_score_input_gradient_f32(inputs, 2, codes, spec.code_bytes,
            scales, spec.scale_bytes, 1, 2, 2, 0, 2, output, 2, work, ctypes.sizeof(work)), 9)
        self.assertEqual(list(output), [321., 321.])


if __name__ == "__main__":
    unittest.main()
