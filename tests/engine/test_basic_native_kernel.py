"""NEW stdlib/ctypes Basic CPU ABI3 component checks, no neural runtime.

One authorized local C++17 build uses only an owned TemporaryDirectory. There
is no Torch/model/Worker/learning, package/CI build, download or old artifact
replacement. Host C++ execution here is not Basic owner/RCC/device acceptance.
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
PACKAGE = "_omni_basic_native_cpu_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "engine/omni_core")]
    sys.modules[PACKAGE] = package
L = importlib.import_module(PACKAGE + ".basic_ternary_layout")
C = importlib.import_module(PACKAGE + ".basic_ternary_codec")
K = importlib.import_module(PACKAGE + ".basic_native_kernel")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""): digest.update(block)
    return digest.hexdigest()


def raw(data):
    return (ctypes.c_ubyte * len(data)).from_buffer_copy(data)


def floats(values):
    return (ctypes.c_float * len(values))(*values)


def scratch():
    return (ctypes.c_uint32 * (K.BASIC_SCRATCH_BYTES // 4))()


def packed(values, scales):
    spec = L.BasicTernarySpec(len(values))
    return spec, raw(b"".join(C.iter_pack_trits(values, spec.count))), raw(b"".join(C.iter_pack_scales(scales, spec.groups)))


class BasicNativeDefinitionCases(unittest.TestCase):
    def test_cold_kernel_definitions_register_without_loading_torch_or_artifacts(self):
        # A fresh stdlib interpreter must see the app's real definition footer,
        # not already-imported neural modules or a replacement registration.
        program = """
import ctypes, importlib, sys, types
class NoTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('kernel definition import attempted Torch')
def refused(*args, **kwargs):
    raise AssertionError('kernel definition import opened a native library')
ctypes.CDLL = refused
sys.meta_path.insert(0, NoTorch())
package = types.ModuleType('cold_basic')
package.__path__ = [sys.argv[1]]
sys.modules[package.__name__] = package
cases = (('basic_native_kernel', 'require_basic_kernel_success'),
         ('basic_gain_kernel', 'basic_gain_library_name'),
         ('basic_gain_layout', 'gain_leaf'),
         ('basic_table_kernel', 'basic_table_library_name'))
for module_name, name in cases:
    module = importlib.import_module('cold_basic.' + module_name)
    helper = importlib.import_module('cold_basic.exact_prefix_reuse')
    original = getattr(module, name)
    assert helper.canonical_pure_function(original), (module_name, name)
    assert original.__code__ in helper.native_pure_helper_codes(vars(module))
    code = original.__code__
    original.__code__ = code.replace()
    assert not helper.canonical_pure_function(original)
    assert helper.native_pure_helper_codes(vars(module)) is None
    original.__code__ = code
    assert helper.canonical_pure_function(original)
assert 'torch' not in sys.modules
"""
        process = subprocess.run([sys.executable, "-I", "-S", "-c", program, str(ROOT / "engine/omni_core")],
            cwd=ROOT, capture_output=True, text=True, timeout=15)
        self.assertEqual(process.returncode, 0, process.stderr)


class BasicNativeKernelCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_paths = [ROOT / "engine/omni_core/kernels/weighted_ternary.cpp",
            ROOT / "engine/omni_core/kernels/ultra_weighted_ternary.cpp"]
        native = ROOT / "engine/omni_core/native"
        if native.is_dir():
            cls.old_paths.extend(path for path in native.iterdir() if path.is_file())
        cls.old_hashes = {path: sha(path) for path in cls.old_paths}
        cls.temp = tempfile.TemporaryDirectory(prefix="omni-basic-native-abi3-tests-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.directory = Path(cls.temp.name)
        spec = importlib.util.spec_from_file_location("omni_basic_component_builder", ROOT / "scripts/build-basic-native-kernels.py")
        cls.builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.builder)
        cls.manifest = cls.builder.build(cls.directory)
        cls.library = K.load_basic_native_kernel(cls.directory)
        if cls.library is None: raise AssertionError("actual Basic temporary build did not load")

    @classmethod
    def tearDownClass(cls):
        if {path: sha(path) for path in cls.old_paths} != cls.old_hashes:
            raise AssertionError("component build changed an existing native/Ultra source/artifact")

    def invoke(self, values, rows, width, activity, *, transpose=False, scales=None):
        spec = L.BasicTernarySpec(len(values))
        scales = [1.] * spec.groups if scales is None else scales
        spec, codes, scale_bytes = packed(values, scales)
        inputs = floats(activity)
        samples = len(activity) // (rows if transpose else width)
        output = floats([123.] * (samples * (width if transpose else rows)))
        work = scratch()
        function = self.library.omni_basic_radix3_input_gradient_f32 if transpose else self.library.omni_basic_radix3_forward_f32
        code = function(inputs, len(inputs), codes, len(codes), scale_bytes, len(scale_bytes),
            samples, width, rows, output, len(output), work, ctypes.sizeof(work))
        return code, inputs, output

    def test_temporary_build_is_separate_abi3_and_missing_loader_never_builds_or_loads_old_library(self):
        self.assertEqual(self.manifest["abi"], 3)
        self.assertEqual(self.library.omni_basic_radix3_kernel_abi(), 3)
        self.assertEqual(self.manifest["scratchBytes"], 160)
        self.assertEqual(self.manifest["file"], K.basic_library_name())
        self.assertFalse((self.directory / "manifest.json").exists())
        self.assertFalse((self.directory / "ultra-manifest.json").exists())
        with tempfile.TemporaryDirectory(prefix="omni-basic-missing-") as missing, \
                patch.object(K.ctypes, "CDLL", side_effect=AssertionError("missing kernel cannot dynamically load")):
            self.assertIsNone(K.load_basic_native_kernel(missing))
        # Prove that this loader introduces no Torch dependency independently
        # of other components collected by the same unittest process.
        probe = """
import importlib, sys, types
package = types.ModuleType('_isolated_native_basic_loader')
package.__path__ = [sys.argv[1]]
sys.modules[package.__name__] = package
kernel = importlib.import_module(package.__name__ + '.basic_native_kernel')
assert kernel.load_basic_native_kernel(sys.argv[2]).omni_basic_radix3_kernel_abi() == 3
assert 'torch' not in sys.modules
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", probe, str(ROOT / "engine/omni_core"),
            str(self.directory)], check=True, capture_output=True, timeout=30)

    def test_native_validation_matches_exact_empty_scalar_all_partial_widths_and_bit_offsets(self):
        for count in (0, 1, 128, 1024, *range(129, 257)):
            values = [index % 3 - 1 for index in range(count)]
            spec, codes, scale_bytes = packed(values, [1.] * L.BasicTernarySpec(count).groups)
            work = scratch()
            self.assertEqual(self.library.omni_basic_radix3_validate(codes, len(codes), scale_bytes, len(scale_bytes),
                count, work, ctypes.sizeof(work)), 0, count)
            self.assertEqual(bytes(codes), b"".join(C.iter_pack_trits(values, count)))
        for value in (2 ** -24, 2 ** -14, .25, 1., 1.5, 65504.):
            spec, codes, scale_bytes = packed((1,), (value,))
            work = scratch()
            self.assertEqual(self.library.omni_basic_radix3_validate(codes, len(codes), scale_bytes, len(scale_bytes),
                1, work, 160), 0)

    def test_forward_preflight_preserves_literal_validator_status_and_terminal_scratch(self):
        # Zero samples expose only the native preflight. The public validator
        # still performs literal decoding and is the scratch/error oracle.
        count_groups = 10
        direct = self.library.omni_basic_radix3_validate
        forward = self.library.omni_basic_radix3_forward_f32
        for tail in (1, 2, 7, 11, 26, 65, 127, 128):
            trits = [128] * (count_groups - 1) + [tail]
            width = sum(trits)
            bits = [(3 ** size - 1).bit_length() for size in trits]
            for kind, bad in [("valid", 0), ("padding", 0)] + [
                    (kind, index) for kind in ("rank", "scale", "rank_and_scale") for index in range(count_groups)]:
                with self.subTest(tail=tail, kind=kind, group=bad):
                    number, offset = 0, 0
                    encoded_scales = [0x0001, 0x03ff, 0x0400, 0x1234, 0x3402,
                        0x3c00, 0x4000, 0x5fff, 0x7bff, 0x2664]
                    for index, (size, group_bits) in enumerate(zip(trits, bits)):
                        rank = 3 ** size - 1
                        if index == bad and kind.startswith("rank"): rank += 1
                        if index == bad and "scale" in kind: encoded_scales[index] = 0x7e00
                        number |= rank << offset
                        offset += group_bits
                    if kind == "padding":
                        if offset % 8 == 0: continue
                        number |= 1 << offset
                        encoded_scales[0] = 0  # padding still precedes an invalid scale
                    codes = raw(number.to_bytes((offset + 7) // 8, "little"))
                    scales = raw(struct.pack("<" + "H" * count_groups, *encoded_scales))
                    reference, actual = scratch(), scratch()
                    for index in range(len(reference)): reference[index] = actual[index] = 0xDE4790FF ^ (index * 71725)
                    sentinel = floats([13.5, -4.25]); original_output = bytes(sentinel)
                    wanted = direct(codes, len(codes), scales, len(scales), width, reference, ctypes.sizeof(reference))
                    status = forward(None, 0, codes, len(codes), scales, len(scales), 0, width, 1,
                        sentinel, 0, actual, ctypes.sizeof(actual))
                    self.assertEqual(status, wanted)
                    self.assertEqual(bytes(actual), bytes(reference))
                    self.assertEqual(bytes(sentinel), original_output)

    def test_actual_cpu_forward_and_adjoint_match_groupwise_double_reference_across_rows(self):
        for rows, width, samples in ((1, 1, 2), (7, 73, 2), (137, 1, 2), (3, 257, 1), (3, 385, 1)):
            values = [((index * 37 + index // 7) % 3) - 1 for index in range(rows * width)]
            groups = L.BasicTernarySpec(len(values)).groups
            scales = [struct.unpack("<e", struct.pack("<e", .25 + group * .125))[0] for group in range(groups)]
            inputs = [((index * 11) % 23 - 11) / 8 for index in range(samples * width)]
            code, actual_input, output = self.invoke(values, rows, width, inputs, scales=scales)
            self.assertEqual(code, 0)
            expected = [ctypes.c_float(sum(float(actual_input[sample * width + column]) * values[row * width + column]
                * scales[(row * width + column) // 128] for column in range(width))).value
                for sample in range(samples) for row in range(rows)]
            self.assertEqual(list(output), expected, (rows, width, "forward"))
            gradient = [((index * 5) % 13 - 6) / 16 for index in range(samples * rows)]
            code, actual_gradient, output = self.invoke(values, rows, width, gradient, transpose=True, scales=scales)
            self.assertEqual(code, 0)
            expected = [ctypes.c_float(sum(float(actual_gradient[sample * rows + row]) * values[row * width + column]
                * scales[(row * width + column) // 128] for row in range(rows))).value
                for sample in range(samples) for column in range(width)]
            self.assertEqual(list(output), expected, (rows, width, "adjoint"))

    def test_single_token_full_group_decode_keeps_original_trits_rounding_and_error_order(self):
        # The live 1,024→6,144 Basic up projection takes the native octet
        # implementation only on M1. Independently expand the stored ranks
        # with divisions by 3 and keep the original ascending binary64 dot.
        width, rows = 1024, 6144
        base = 3 ** 128
        scales = (2 ** -24, .125, .75, 65504., 2 ** -14, 1.25, 4., 33.)
        activity = floats(([0., -0., 2 ** -149, -(2 ** -149), -.75, .125, 2., -.25] * 128))
        templates, expected = [], []
        for pattern in range(12):
            ranks = (0, base - 1, base // 2,
                *(sum(((pattern * 6553 + position * (part + 2)) % 3) * 3 ** position for position in range(128))
                  for part in range(5)))
            templates.append(sum(rank << (index * 203) for index, rank in enumerate(ranks)).to_bytes(203, "little"))
            total = 0.
            for group, rank in enumerate(ranks):
                for index in range(128):
                    rank, digit = divmod(rank, 3)
                    total += float(activity[group * 128 + index]) * (digit - 1) * scales[group]
                self.assertEqual(rank, 0)
            expected.append(total)
        codes = raw(b"".join(templates) * (rows // len(templates)))
        gains = raw(struct.pack("<8e", *scales) * rows)
        forward = self.library.omni_basic_radix3_forward_f32
        validate = self.library.omni_basic_radix3_validate
        work, reference = scratch(), scratch()
        for value in (work, reference): ctypes.memset(value, 0xa5, 160)
        self.assertEqual(validate(codes, len(codes), gains, len(gains), width * rows, reference, 160), 0)
        output = floats([73.] * rows)
        self.assertEqual(forward(activity, width, codes, len(codes), gains, len(gains),
            1, width, rows, output, rows, work, 160), 0)
        self.assertEqual(bytes(output), bytes(floats(expected * (rows // len(expected)))))
        self.assertEqual(bytes(work), bytes(reference))

        # The 4-sample path shares decoded weights, while B=1 can use the
        # qualified octet decoder. Compare actual bytes across both dispatches
        # (plus a scalar tail), with distinct input in every lane.
        inputs = [list(activity[index:]) + list(activity[:index]) for index in range(5)]
        serial = []
        for sample in inputs:
            one = floats(sample)
            row = floats([73.] * rows)
            self.assertEqual(forward(one, width, codes, len(codes), gains, len(gains),
                1, width, rows, row, rows, work, 160), 0)
            serial.append(bytes(row))
        batch = floats([value for sample in inputs for value in sample])
        for samples in (2, 4, 5):
            combined = floats([73.] * (samples * rows))
            self.assertEqual(forward(batch, samples * width, codes, len(codes), gains, len(gains),
                samples, width, rows, combined, len(combined), work, 160), 0)
            self.assertEqual(bytes(combined), b"".join(serial[:samples]), samples)

        # Invalid rank and scale in the final group must fail before any
        # output value changes. The public validator is the scratch oracle.
        prefix_bits = 7 * 203
        last = int.from_bytes(templates[-1], "little") & ((1 << prefix_bits) - 1)
        broken = raw(bytes(codes)[:-203] + (last | (base << prefix_bits)).to_bytes(203, "little"))
        gains[-1] = gains[-2] = 0
        before = bytes(output)
        for value in (work, reference): ctypes.memset(value, 0xa5, 160)
        self.assertEqual(validate(broken, len(broken), gains, len(gains), width * rows, reference, 160), 3)
        self.assertEqual(forward(activity, width, broken, len(broken), gains, len(gains),
            1, width, rows, output, rows, work, 160), 3)
        self.assertEqual(bytes(output), before)
        self.assertEqual(bytes(work), bytes(reference))

    def test_neutral_and_late_nonzero_keep_exact_output_and_final_scratch_across_batch_sizes(self):
        initial = bytes([0xa5]) * 160
        for rows, width in ((4, 256), (3, 385), (9, 257)):
            total = rows * width
            for nonzero in (None, ((total - 1) // 128) * 128 - 1, total - 1):
                with self.subTest(rows=rows, width=width, nonzero=nonzero):
                    values = [0] * total
                    activity = [-0., 0., 2. ** -149, -(2. ** -149), -.5, .125, -1., 1.] * ((width + 7) // 8)
                    if nonzero is not None: values[nonzero] = 1
                    scales = [[2. ** -24, .5, 3.25, 65504.][index % 4] for index in range(L.BasicTernarySpec(total).groups)]
                    _layout, codes, raw_scales = packed(values, scales)
                    expected_work = scratch()
                    ctypes.memmove(expected_work, initial, len(initial))
                    self.assertEqual(self.library.omni_basic_radix3_validate(codes, len(codes), raw_scales, len(raw_scales),
                        total, expected_work, 160), 0)
                    for samples in (1, 4, 9):
                        with self.subTest(samples=samples):
                            matrix = activity[:width] * samples
                            expected = [0.] * (samples * rows)
                            if nonzero is not None:
                                for sample in range(samples):
                                    entry = -.75 if sample % 2 else .5
                                    matrix[sample * width + nonzero % width] = entry
                                    expected[sample * rows + nonzero // width] = entry * scales[nonzero // 128]
                            inp, out, actual_work = floats(matrix), floats([123.] * len(expected)), scratch()
                            ctypes.memmove(actual_work, initial, len(initial))
                            self.assertEqual(self.library.omni_basic_radix3_forward_f32(inp, len(inp),
                                codes, len(codes), raw_scales, len(raw_scales), samples, width, rows,
                                out, len(out), actual_work, 160), 0)
                            self.assertEqual(bytes(out), bytes(floats(expected)))
                            self.assertEqual(bytes(actual_work), bytes(expected_work))

    def test_neutral_adjoint_only_reuses_validation_scratch_when_every_group_is_neutral(self):
        rows, width = 5, 257
        count = rows * width
        # The final transpose column visits groups 2,4,6,8,10. The validator
        # instead visits group 9 before the short terminal group 10. A mixed
        # stream must retain the literal transpose's untouched trit suffix.
        first, second = 8 * 128 + 19, 9 * 128 + 19
        scales = [.125 * (1 + index % 7) for index in range(L.BasicTernarySpec(count).groups)]
        for mixed in (False, True):
            values = [0] * count
            if mixed: values[first], values[second] = 1, -1
            _layout, codes, raw_scales = packed(values, scales)
            validator = scratch()
            ctypes.memset(validator, 0xa5, 160)
            self.assertEqual(self.library.omni_basic_radix3_validate(codes, len(codes), raw_scales, len(raw_scales),
                count, validator, 160), 0)
            for samples in (2, 4):
                with self.subTest(mixed=mixed, samples=samples):
                    inp = floats(([.25, -.125, 2. ** -149, -0., -.75] * samples))
                    out, work = floats([123.] * (width * samples)), scratch()
                    ctypes.memset(work, 0xa5, 160)
                    self.assertEqual(self.library.omni_basic_radix3_input_gradient_f32(inp, len(inp), codes,
                        len(codes), raw_scales, len(raw_scales), samples, width, rows, out, len(out), work, 160), 0)
                    expected = [0.] * (width * samples)
                    if mixed:
                        for sample in range(samples):
                            for index in (first, second):
                                expected[sample * width + index % width] = (
                                    inp[sample * rows + index // width] * values[index] * scales[index // 128])
                        self.assertEqual(bytes(validator)[28 + 19], 255)
                        self.assertEqual(bytes(work)[28 + 19], 1)
                    else:
                        self.assertEqual(bytes(work), bytes(validator))
                    self.assertEqual(bytes(out), bytes(floats(expected)))

    def test_radix_superdigits_preserve_every_partial_rank_and_bit_offset(self):
        # Independent integer/bit oracle. Eight preceding-group counts cover
        # every 203-bit group alignment; rank0 and powers exercise leading
        # zero chunks as well as both sides of the twenty-trit boundary.
        for tail in range(1, 129):
            power = 3 ** tail
            bits = (power - 1).bit_length()
            ranks = {0, power - 1, power, (1 << bits) - 1}
            for boundary in (5, 10, 15, 19, 20, 21, 39, 40, 60, 80, 100, 120, 127):
                if boundary <= tail:
                    for delta in (-1, 0, 1):
                        value = 3 ** boundary + delta
                        if value < 1 << bits:
                            ranks.add(value)
            for prefix in range(8):
                spec = L.BasicTernarySpec(prefix * 128 + tail)
                scale_bytes = raw(struct.pack("<e", 1.) * spec.groups)
                for rank in sorted(ranks):
                    codes = raw((rank << (prefix * 203)).to_bytes(spec.code_bytes, "little"))
                    work = (ctypes.c_uint32 * 40)(*([0xa5a5a5a5] * 40))
                    actual = self.library.omni_basic_radix3_validate(codes, len(codes), scale_bytes,
                        len(scale_bytes), spec.count, work, ctypes.sizeof(work))
                    self.assertEqual(actual, 0 if rank < power else 3, (tail, prefix, rank))
                    expected = bytes(((rank // (3 ** index)) % 3 - 1) & 255 for index in range(tail))
                    self.assertEqual(ctypes.string_at(ctypes.addressof(work) + 28, tail), expected)
                    self.assertEqual(sum(work[index] << (32 * index) for index in range(7)), rank // power)
                    if rank < power:
                        self.assertEqual(ctypes.c_float.from_buffer(work, 156).value, 1.)
                # Bad rank still precedes a bad scale in the SAME group.
                codes = raw((power << (prefix * 203)).to_bytes(spec.code_bytes, "little"))
                scale_bytes[-2] = scale_bytes[-1] = 0
                work = scratch()
                self.assertEqual(self.library.omni_basic_radix3_validate(codes, len(codes), scale_bytes,
                    len(scale_bytes), spec.count, work, ctypes.sizeof(work)), 3)

    def test_malformed_late_rank_padding_scales_activity_and_extents_preserve_all_outputs(self):
        rows, width = 3, 43
        spec, good_codes, good_scales = packed([0] * (rows * width), [1., 2.])
        bad_rank = bytearray(bytes(good_codes))
        span = L.group_bit_span(spec, 1)
        value = int.from_bytes(bad_rank[span.byte_start:span.byte_start + span.byte_count], "little")
        mask = ((1 << span.rank_bits) - 1) << span.bit_shift
        value = (value & ~mask) | (3 ** span.trits << span.bit_shift)
        bad_rank[span.byte_start:span.byte_start + span.byte_count] = value.to_bytes(span.byte_count, "little")
        bad_pad = bytearray(bytes(good_codes)); bad_pad[-1] |= 128
        cases = [(bytes(bad_rank), bytes(good_scales), 3), (bytes(bad_pad), bytes(good_scales), 4)]
        for bits in (0, 0x8000, 0xbc00, 0x7c00, 0xfc00, 0x7c01):
            cases.append((bytes(good_codes), bytes(good_scales[:2]) + bits.to_bytes(2, "little"), 5))
        cases.extend(((bytes(good_codes)[:-1], bytes(good_scales), 2), (bytes(good_codes), bytes(good_scales) + b"\0", 2)))
        for code_bytes, scale_bytes, expected in cases:
            codes, scales, inputs, output, work = raw(code_bytes), raw(scale_bytes), floats([1.] * width), floats([321.] * rows), scratch()
            actual = self.library.omni_basic_radix3_forward_f32(inputs, len(inputs), codes, len(codes), scales, len(scales),
                1, width, rows, output, len(output), work, 160)
            self.assertEqual(actual, expected); self.assertEqual(list(output), [321.] * rows)
        for last in (math.inf, -math.inf, math.nan):
            inputs, output, work = floats([1.] * (width - 1) + [last]), floats([321.] * rows), scratch()
            code = self.library.omni_basic_radix3_forward_f32(inputs, len(inputs), good_codes, len(good_codes), good_scales, len(good_scales),
                1, width, rows, output, len(output), work, 160)
            self.assertEqual(code, 8); self.assertEqual(list(output), [321.] * rows)

    def test_writable_pointer_alias_alignment_and_address_overflow_refuse_before_any_write(self):
        rows, width = 32, 32
        spec, codes, scales = packed([0] * (rows * width), [1.] * 8)
        input_data, output, work = floats([1.] * width), floats([321.] * rows), scratch()
        # Real allocations cover every declared range; no false small-pointer
        # safety probe relies on the kernel discovering an unmapped allocation.
        code_backing = (ctypes.c_uint32 * ((spec.code_bytes + 3) // 4))()
        ctypes.memmove(code_backing, codes, len(codes))
        scale_backing = (ctypes.c_uint32 * rows)()
        ctypes.memmove(scale_backing, scales, len(scales))
        cases = [
            (input_data, codes, scales, input_data, work, 160),
            (input_data, code_backing, scales, code_backing, work, 160),
            (input_data, codes, scale_backing, scale_backing, work, 160),
            (input_data, code_backing, scales, output, ctypes.c_void_p(ctypes.addressof(code_backing) + 4), 160),
            (input_data, codes, scales, work, work, 160),
            (input_data, ctypes.c_void_p((1 << 64) - 8), scales, output, work, 160),
            (input_data, None, scales, output, work, 160),
            (None, codes, scales, output, work, 160)]
        for inputs, signs, scale_bytes, target, workspace, workspace_bytes in cases:
            before = tuple(bytes(value) for value in (input_data, codes, scales, output, work, code_backing, scale_backing))
            code = self.library.omni_basic_radix3_forward_f32(inputs, width, signs, len(codes), scale_bytes, len(scales),
                1, width, rows, target, rows, workspace, workspace_bytes)
            self.assertEqual(code, 7)
            self.assertEqual(tuple(bytes(value) for value in (input_data, codes, scales, output, work, code_backing, scale_backing)), before)
        misaligned = (ctypes.c_ubyte * 161)()
        self.assertEqual(self.library.omni_basic_radix3_forward_f32(input_data, width, codes, len(codes), scales, len(scales),
            1, width, rows, output, rows, ctypes.byref(misaligned, 1), 160), 6)
        self.assertEqual(list(output), [321.] * rows)

    def test_unsafe_dimensions_wrong_counts_and_small_scratch_need_no_large_allocation(self):
        codes, scales, values, output, work = raw(b"\1"), raw(struct.pack("<e", 1.)), floats([1.]), floats([321.]), scratch()
        for samples, width, rows in ((1, 0, 1), (1, 1, 0), (-1, 1, 1), (1, 1 << 30, 1 << 30),
                (0, 1, L.MAX_SAFE_INTEGER), (L.MAX_SAFE_INTEGER, 4, 1)):
            declared = 0 if samples == 0 else 1
            self.assertEqual(self.library.omni_basic_radix3_forward_f32(values, declared, codes, 1, scales, 2,
                samples, width, rows, output, declared, work, 160), 1)
            self.assertEqual(output[0], 321.)
        self.assertEqual(self.library.omni_basic_radix3_forward_f32(values, 0, codes, 1, scales, 2, 1, 1, 1, output, 1, work, 160), 2)
        self.assertEqual(self.library.omni_basic_radix3_forward_f32(values, 1, codes, 1, scales, 2, 1, 1, 1, output, 0, work, 160), 2)
        self.assertEqual(self.library.omni_basic_radix3_forward_f32(values, 1, codes, 1, scales, 2, 1, 1, 1, output, 1, work, 159), 6)
        self.assertEqual(self.library.omni_basic_radix3_forward_f32(None, 0, codes, 1, scales, 2, 0, 1, 1, None, 0, work, 160), 0)
        self.assertEqual(output[0], 321.)

    def test_later_f32_overflow_preserves_every_output_for_forward_and_adjoint(self):
        maximum = ctypes.c_float(3.4028234663852886e38).value
        code, _, output = self.invoke((0, 1), 2, 1, [maximum], scales=[65504.])
        self.assertEqual(code, 9); self.assertEqual(list(output), [123., 123.])
        code, _, output = self.invoke((0, 1), 1, 2, [maximum], transpose=True, scales=[65504.])
        self.assertEqual(code, 9); self.assertEqual(list(output), [123., 123.])

    def test_large_forward_uses_the_original_order_and_preserves_late_overflow_atomicity(self):
        rows, width, samples = 4, 385, 4
        values = [((index * 37 + index // 7) % 3) - 1 for index in range(rows * width)]
        groups = L.BasicTernarySpec(len(values)).groups
        scales = (2 ** -24, .5, 1., 65504.) * ((groups + 3) // 4)
        # Exact bound and next binary32 number exercise both sides of the
        # shortcut; the independent oracle accumulates one FP64 term at a time.
        for magnitude in (2. ** 90, 2. ** 90 + 2. ** 67):
            pattern = (magnitude, -magnitude, -0., 2. ** -149, -2. ** -149, .75)
            source = [pattern[index % len(pattern)] for index in range(samples * width)]
            status, actual_inputs, actual_outputs = self.invoke(values, rows, width, source, scales=scales[:groups])
            self.assertEqual(status, 0)
            expected = []
            for sample in range(samples):
                for row in range(rows):
                    total = 0.
                    for column in range(width):
                        index = row * width + column
                        total += actual_inputs[sample * width + column] * values[index] * scales[index // 128]
                    expected.append(total)
            self.assertEqual(bytes(actual_outputs), bytes(floats(expected)))

        values = [0] * (rows * width)
        values[-1] = 1
        activity = [0.] * (samples * width)
        activity[-1] = 3.4028234663852886e38
        code, _, output = self.invoke(values, rows, width, activity, scales=[65504.] * groups)
        self.assertEqual(code, 9)
        self.assertEqual(bytes(output), bytes(floats([123.] * (samples * rows))))

    def test_bounded_multi_sample_adjoint_keeps_ascending_rows_and_late_overflow_atomic(self):
        rows, width, samples = 19, 67, 4
        values = [((index * 37 + index // 7) % 3) - 1 for index in range(rows * width)]
        groups = L.BasicTernarySpec(len(values)).groups
        scales = ((2. ** -24, .5, 1., 65504.) * ((groups + 3) // 4))[:groups]
        for magnitude in (2. ** 90, 2. ** 90 + 2. ** 67):
            with self.subTest(magnitude=magnitude):
                pattern = (magnitude, -magnitude, -0., 2. ** -149, -2. ** -149, .75)
                activity = [pattern[index % len(pattern)] for index in range(samples * rows)]
                code, inputs, output = self.invoke(values, rows, width, activity, transpose=True, scales=scales)
                self.assertEqual(code, 0)
                expected = []
                for sample in range(samples):
                    for column in range(width):
                        total = 0.
                        for row in range(rows):
                            index = row * width + column
                            total += inputs[sample * rows + row] * values[index] * scales[index // 128]
                        expected.append(total)
                self.assertEqual(bytes(output), bytes(floats(expected)))

        values = [0] * (rows * width)
        values[-1] = 1
        activity = [0.] * (samples * rows)
        activity[-1] = 3.4028234663852886e38
        code, _, output = self.invoke(values, rows, width, activity, transpose=True, scales=[65504.] * groups)
        self.assertEqual(code, 9)
        self.assertEqual(bytes(output), bytes(floats([123.] * (samples * width))))

    def test_loader_rejects_corrupt_manifest_or_binary_before_dynamic_loading(self):
        for field, value in (("abi", True), ("abi", 2), ("version", 1.), ("sourceSha256", "0" * 64), ("scratchBytes", 128)):
            with tempfile.TemporaryDirectory(prefix="omni-basic-corrupt-") as directory:
                directory = Path(directory)
                shutil.copy2(self.directory / self.manifest["file"], directory / self.manifest["file"])
                manifest = dict(self.manifest, **{field: value})
                (directory / "basic-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with patch.object(K.ctypes, "CDLL", side_effect=AssertionError("unverified artifact must not load")):
                    with self.assertRaises(RuntimeError): K.load_basic_native_kernel(directory)
        with tempfile.TemporaryDirectory(prefix="omni-basic-corrupt-binary-") as directory:
            directory = Path(directory)
            shutil.copy2(self.directory / self.manifest["file"], directory / self.manifest["file"])
            (directory / "basic-manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
            with (directory / self.manifest["file"]).open("ab") as stream: stream.write(b"corrupt")
            with patch.object(K.ctypes, "CDLL", side_effect=AssertionError("unverified artifact must not load")):
                with self.assertRaisesRegex(RuntimeError, "integrity"): K.load_basic_native_kernel(directory)


if __name__ == "__main__": unittest.main()
