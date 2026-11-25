"""Primitive CPU kernel differentials and optional A/B/A microbenchmarks.

No Torch, brain, model, Worker, provider, neural learning or saved instance is
imported. Eight tiny standalone libraries live only in an owned temp directory.
The reference translation units restore the pre-optimization scalar routines;
they are not an alternate inference engine or shipped learned-weight cache.
"""
from __future__ import annotations

import ctypes as C
import json
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "engine/omni_core/kernels"


def replace_between(source, start, end, replacement):
    left = source.index(start)
    right = source.index(end, left)
    return source[:left] + replacement + "\n\n" + source[right:]


def scalar_source(name, source):
    if name == "standard":
        source = replace_between(source, "OMNI_EXPORT int omni_weighted_ternary_forward_i8(",
            "OMNI_EXPORT int omni_weighted_ternary_forward_i8_literal(", r"""
OMNI_EXPORT int omni_weighted_ternary_forward_i8(
    const int8_t* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, int64_t* output) {
    if (samples < 0 || width < 0 || rows < 0 || width > std::numeric_limits<int64_t>::max() / 2048) return 2;
    for (int64_t sample = 0; sample < samples; ++sample) {
        for (int64_t row = 0; row < rows; ++row) {
            int64_t sum = 0;
            for (int64_t column = 0; column < width; ++column) {
                const int weight = weight_at(signs, states, row, column, width);
                if (weight == 32) return 1;
                sum += static_cast<int64_t>(input[sample * width + column]) * weight;
            }
            output[sample * rows + row] = sum;
        }
    }
    return 0;
}
""".strip())
        return replace_between(source, "OMNI_EXPORT int omni_weighted_ternary_input_gradient_f32(",
            "OMNI_EXPORT int omni_weighted_ternary_input_gradient_f32_literal(", r"""
OMNI_EXPORT int omni_weighted_ternary_input_gradient_f32(
    const float* gradient, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, float* output) {
    if (samples < 0 || width < 0 || rows < 0) return 2;
    for (int64_t sample = 0; sample < samples; ++sample) {
        for (int64_t column = 0; column < width; ++column) {
            double sum = 0;
            for (int64_t row = 0; row < rows; ++row) {
                const int weight = weight_at(signs, states, row, column, width);
                if (weight == 32) return 1;
                sum += static_cast<double>(gradient[sample * rows + row]) * weight;
            }
            output[sample * width + column] = static_cast<float>(sum);
        }
    }
    return 0;
}
""".strip())
    if name == "ultra":
        source = single_sample_ultra_source(source)
        source = re.sub(r"        // Every resistance nibble.*?(?=        for \(int64_t column = 0; column < width; \+\+column\))",
            "", source, count=1, flags=re.S)
        source, count = re.subn(r"            int64_t column = 0;\n            for \(; accelerated && width - column >= 8; column \+= 8\) \{.*?\n            \}\n            for \(; column < width; \+\+column\)",
            "            for (int64_t column = 0; column < width; ++column)", source, flags=re.S)
        if count != 2:
            raise AssertionError("reference must restore both exact scalar forward loops")
        return source
    # The literal scalar reference must not inherit the production forward
    # bound/preflight specializations, including their conditional template.
    source = source.replace("#if defined(__APPLE__) && defined(__aarch64__)", "#if 0")
    source = replace_between(source, "static int adjoint_pass(", "static int literal_pass(", r"""
static int adjoint_pass(const float* gradient, const uint8_t* codes, const uint8_t* scales,
                        const Layout& spec, uint64_t samples, uint64_t width, uint64_t rows,
                        float* output, GroupScratch* work, bool emit) {
    for (uint64_t sample = 0; sample < samples; ++sample) {
        for (uint64_t column = 0; column < width; ++column) {
            uint64_t loaded = std::numeric_limits<uint64_t>::max();
            double sum = 0;
            for (uint64_t row = 0; row < rows; ++row) {
                const uint64_t logical = row * width + column, group = logical / kGroup;
                if (loaded != group) {
                    const int code = decode_group(codes, scales, spec, group, work);
                    if (code) return code;
                    loaded = group;
                }
                sum += double(gradient[sample * rows + row]) * double(work->trits[logical % kGroup])
                    * double(work->shared_scale);
            }
            if (!std::isfinite(sum) || std::fabs(sum) > std::numeric_limits<float>::max()) return result;
            if (emit) output[sample * width + column] = static_cast<float>(sum);
        }
    }
    return ok;
}
""".strip())
    return replace_between(source, "template <bool WholeOctets = false>\nstatic int decode_group(",
        "static int decode_group_literal(", r"""
static uint32_t divide_small_reference(GroupScratch* work, uint32_t divisor) {
    uint64_t remainder = 0;
    for (int limb = 6; limb >= 0; --limb) {
        const uint64_t current = (remainder << 32) | work->limbs[limb];
        work->limbs[limb] = static_cast<uint32_t>(current / divisor);
        remainder = current % divisor;
    }
    return static_cast<uint32_t>(remainder);
}
// Retain the caller's template signature, but always take the literal path.
template <bool WholeOctets = false>
static int decode_group(const uint8_t* codes, const uint8_t* scales, const Layout& spec,
                        uint64_t group, GroupScratch* work) {
    constexpr uint32_t powers[6] = {1, 3, 9, 27, 81, 243};
    const uint64_t start = group * kGroup;
    const uint64_t trits = spec.count - start < kGroup ? spec.count - start : kGroup;
    const uint64_t first_bit = group * kFullBits;
    std::memset(work->limbs, 0, sizeof(work->limbs));
    for (uint64_t bit = 0; bit < kBits.values[trits]; ++bit) {
        const uint64_t source = first_bit + bit;
        work->limbs[bit / 32] |= uint32_t((codes[source / 8] >> (source % 8)) & 1u) << (bit % 32);
    }
    for (uint64_t position = 0; position < trits;) {
        const uint32_t take = static_cast<uint32_t>(trits - position < 5 ? trits - position : 5);
        uint32_t digits = divide_small_reference(work, powers[take]);
        for (uint32_t index = 0; index < take; ++index) {
            work->trits[position++] = static_cast<int8_t>(int(digits % 3) - 1);
            digits /= 3;
        }
    }
    for (uint32_t limb : work->limbs) if (limb) return rank;
    const uint16_t encoded = uint16_t(scales[2 * group]) | (uint16_t(scales[2 * group + 1]) << 8);
    if (encoded == 0 || encoded >= 0x7c00) return scale;
    const int exponent = (encoded >> 10) & 31, fraction = encoded & 1023;
    work->shared_scale = exponent == 0 ? std::ldexp(float(fraction), -24)
        : std::ldexp(float(1024 + fraction), exponent - 25);
    return ok;
}
""".strip())


def bytes_array(data):
    return (C.c_uint8 * len(data)).from_buffer_copy(data)


def single_sample_standard_source(source):
    """Keep the prior NEON dot, removing only the four-sample tile."""
    comment = source.index("    // Four independent prompt rows")
    start = source.rfind("#if ", 0, comment)
    end = source.index("    for (; sample < samples;", comment)
    return source[:start] + source[end:]


def single_sample_basic_source(source):
    """Pre-batching Basic forward; retains its exact column operation order."""
    original = r"""
static int forward_pass(const float* input, const uint8_t* codes, const uint8_t* scales,
                        const Layout& spec, uint64_t samples, uint64_t width, uint64_t rows,
                        float* output, GroupScratch* work, bool emit) {
    for (uint64_t sample = 0; sample < samples; ++sample) {
        uint64_t loaded = std::numeric_limits<uint64_t>::max();
        for (uint64_t row = 0; row < rows; ++row) {
            double sum = 0;
            for (uint64_t column = 0; column < width; ++column) {
                const uint64_t logical = row * width + column, group = logical / kGroup;
                if (loaded != group) {
                    const int code = decode_group(codes, scales, spec, group, work);
                    if (code) return code;
                    loaded = group;
                }
                sum += double(input[sample * width + column]) * double(work->trits[logical % kGroup])
                    * double(work->shared_scale);
            }
            if (!std::isfinite(sum) || std::fabs(sum) > std::numeric_limits<float>::max()) return result;
            if (emit) output[sample * rows + row] = static_cast<float>(sum);
        }
    }
    return ok;
}
""".strip()
    return replace_between(source, "static int forward_pass(", "static int adjoint_pass(", original)


def single_sample_ultra_source(source):
    """Prior Ultra NEON/grouped decoder, without only its sample-sharing tile."""
    start = source.index("    // Four independent Ultra prompt samples")
    end = source.index("    for (; sample < samples;", start)
    return source[:start] + source[end:]


def pack_bits(values, bits, padding=0):
    result = bytearray([padding] * ((len(values) * bits + 7) // 8))
    for column, value in enumerate(values):
        offset = column * bits
        for bit in range(bits):
            index, shift = divmod(offset + bit, 8)
            result[index] = (result[index] & ~(1 << shift)) | (((value >> bit) & 1) << shift)
    return bytes(result)


def basic_stream(trits, scales):
    value, bit_offset = 0, 0
    for start in range(0, len(trits), 128):
        group = trits[start:start + 128]
        rank, power = 0, 1
        for sign in group:
            rank += (sign + 1) * power
            power *= 3
        value |= rank << bit_offset
        bit_offset += (power - 1).bit_length()
    return (bytes_array(value.to_bytes((bit_offset + 7) // 8, "little")),
        bytes_array(b"".join(struct.pack("<e", scale) for scale in scales)))


class PackedCpuLosslessCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        if compiler is None or sys.platform == "win32":
            raise unittest.SkipTest("standalone primitive differential needs a POSIX C++17 compiler")
        cls.directory = tempfile.TemporaryDirectory(prefix="omni-lossless-packed-cpu-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.libraries = {}
        cls.compiler = subprocess.check_output([compiler, "--version"], text=True, timeout=10).splitlines()[0]
        cls.flags = {}
        for name, filename in (("basic", "basic_radix3.cpp"), ("standard", "weighted_ternary.cpp"),
                ("ultra", "ultra_weighted_ternary.cpp")):
            current = (KERNELS / filename).read_text()
            variants = [("current", current), ("scalar", scalar_source(name, current))]
            if name != "basic":
                variants.append(("portable", current))
            if name == "standard":
                variants.append(("single-sample", single_sample_standard_source(current)))
            if name == "basic":
                variants.append(("single-sample-forward", single_sample_basic_source(current)))
            if name == "ultra":
                variants.append(("single-sample", single_sample_ultra_source(current)))
            for variant, text in variants:
                source = Path(cls.directory.name) / f"{name}-{variant}.cpp"
                source.write_text(text)
                target = source.with_suffix(".dylib" if sys.platform == "darwin" else ".so")
                flags = ["-O3", "-std=c++17"] + (["-ffp-contract=off"] if name == "basic" else [])
                cls.flags[name] = flags
                subprocess.run([compiler, *flags, *(["-U__ARM_NEON", "-DOMNI_DISABLE_CPU_SIMD=1"] if variant == "portable" else []), "-fPIC",
                    "-dynamiclib" if sys.platform == "darwin" else "-shared", str(source), "-o", str(target)],
                    check=True, capture_output=True, timeout=30)
                cls.libraries[name, variant] = C.CDLL(str(target))

    def standard_case(self, rows, width, samples, *, strength=True, seed=101):
        rng = random.Random(seed)
        signs = [[rng.randrange(3) for _ in range(width)] for _ in range(rows)]
        packed = bytes_array(b"".join(pack_bits(row, 2, 0x55) for row in signs))
        states = bytes_array(bytes(rng.randrange(256) for _ in range(rows * width))) if strength else None
        values = (C.c_int8 * (samples * width))(*(rng.randrange(-128, 128) for _ in range(samples * width)))
        results = []
        for variant in ("current", "scalar", "portable", "single-sample", "literal"):
            out = (C.c_int64 * (samples * rows))()
            library = self.libraries["standard", "current" if variant == "literal" else variant]
            function = (library.omni_weighted_ternary_forward_i8_literal if variant == "literal"
                        else library.omni_weighted_ternary_forward_i8)
            function.argtypes = [C.c_void_p] * 3 + [C.c_int64] * 3 + [C.c_void_p]
            args = values, packed, states, samples, width, rows, out
            self.assertEqual(function(*args), 0)
            results.append((function, args, out))
        self.assertEqual(bytes(results[0][2]), bytes(results[1][2]))
        self.assertEqual(bytes(results[0][2]), bytes(results[2][2]))
        self.assertEqual(bytes(results[0][2]), bytes(results[3][2]))
        self.assertEqual(bytes(results[1][2]), bytes(results[4][2]))
        expected = [sum(values[sample * width + column] * (signs[row][column] - 1)
            * ((states[row * width + column] & 15) + 1 if strength else 1) for column in range(width))
            for sample in range(samples) for row in range(rows)]
        self.assertEqual(list(results[0][2]), expected)
        return results

    def test_standard_simd_all_lane_tails_strengths_and_signed_input_edges(self):
        for width in (*range(1, 33), 63, 64, 65, 257):
            for strength in (True, False):
                self.standard_case(7, width, 3, strength=strength, seed=width)

    @unittest.skipUnless(sys.platform == "darwin" and platform.machine().lower() == "arm64",
                         "the separate wide ABI1 entry is for Apple ARM64")
    def test_standard_wide_abi_keeps_exact_scalar_results_and_bad_lane_prefix(self):
        lib = self.libraries["standard", "current"]
        wide = lib.omni_weighted_ternary_forward_i8_wide
        wide.argtypes = [C.c_void_p] * 3 + [C.c_int64] * 3 + [C.c_void_p]
        wide.restype = C.c_int
        for samples, width in ((1, 128), (1, 4096), (4, 4101), (8, 4096)):
            for strength in (True, False):
                variants = self.standard_case(3, width, samples, strength=strength, seed=width + samples)
                original, arguments, incumbent = variants[0]
                actual = (C.c_int64 * len(incumbent))()
                self.assertEqual(wide(*arguments[:-1], actual), 0)
                self.assertEqual(bytes(actual), bytes(incumbent))
                signs = arguments[1]
                for bad_lane in (0, 7, 8, 15, 16, width - 1):
                    column = (width + 3) // 4 + bad_lane // 4
                    old = signs[column]
                    signs[column] |= 3 << ((bad_lane % 4) * 2)
                    incumbent[:] = [123] * len(incumbent)
                    actual[:] = [123] * len(actual)
                    self.assertEqual(original(*arguments), 1)
                    self.assertEqual(wide(*arguments[:-1], actual), 1)
                    self.assertEqual(bytes(actual), bytes(incumbent))
                    signs[column] = old

    def test_standard_prefill_groups_share_decode_but_keep_independent_exact_outputs(self):
        for samples in (4, 5, 7, 8, 9, 16):
            for width in (1, 7, 8, 9, 15, 16, 17, 63, 65, 257):
                for strength in (True, False):
                    with self.subTest(samples=samples, width=width, strength=strength):
                        self.standard_case(7, width, samples, strength=strength, seed=samples + width)

    def standard_gradient_case(self, rows, width, samples, *, strength=True, exceptional=False):
        rng = random.Random(rows + width + samples)
        codes = [[rng.randrange(3) for _ in range(width)] for _ in range(rows)]
        signs = bytes_array(b"".join(pack_bits(row, 2, 0x55) for row in codes))
        states = bytes_array(bytes(rng.randrange(256) for _ in range(rows * width))) if strength else None
        # Exact float32 patterns: cancellation, signed zero, subnormals and
        # large exponent gaps. No horizontal floating reduction is allowed.
        patterns = (0, 0x80000000, 1, 0x80000001, 0x3f800001, 0xbf800001,
            0x4b800000, 0xcb800000, 0x6e123457, 0xee123457)
        if exceptional:
            patterns += (0x7f800000, 0xff800000, 0x7fc12345, 0xffc54321, 0x7f812345, 0xff812345,
                0x7f7fffff, 0xff7fffff)
        raw = b"".join(struct.pack("<I", patterns[index % len(patterns)] if exceptional else rng.choice(patterns))
            for index in range(samples * rows))
        inputs = (C.c_float * (samples * rows)).from_buffer_copy(raw)
        results = []
        for variant in ("current", "scalar", "portable", "literal"):
            output = (C.c_float * (samples * width))()
            library = self.libraries["standard", "current" if variant == "literal" else variant]
            function = (library.omni_weighted_ternary_input_gradient_f32_literal if variant == "literal"
                        else library.omni_weighted_ternary_input_gradient_f32)
            function.argtypes = [C.c_void_p] * 3 + [C.c_int64] * 3 + [C.c_void_p]
            args = inputs, signs, states, samples, width, rows, output
            self.assertEqual(function(*args), 0)
            results.append((function, args, output))
        self.assertEqual(bytes(results[0][2]), bytes(results[1][2]))
        self.assertEqual(bytes(results[0][2]), bytes(results[2][2]))
        self.assertEqual(bytes(results[1][2]), bytes(results[3][2]))
        return results

    def test_standard_gradient_grouping_keeps_original_float_bits_and_row_order(self):
        for rows in (1, 3, 17, 65):
            for width in (1, 3, 4, 5, 7, 8, 9, 33, 129):
                for strength in (True, False):
                    with self.subTest(rows=rows, width=width, strength=strength):
                        self.standard_gradient_case(rows, width, 3, strength=strength)

    def test_standard_gradient_keeps_nonfinite_payload_and_overflow_bits(self):
        for width in (4, 5, 9, 33):
            for strength in (True, False):
                self.standard_gradient_case(19, width, 2, strength=strength, exceptional=True)

    def test_standalone_fixture_import_does_not_load_a_neural_runtime(self):
        # Test collection may legitimately import Torch for OTHER component
        # suites. Check this module's own import in a clean interpreter instead
        # of mistaking process-global collection order for a neural import.
        probe = ("import runpy,sys; assert 'torch' not in sys.modules; "
            "runpy.run_path(sys.argv[1],run_name='owned_packed_cpu_import_probe'); "
            "assert 'torch' not in sys.modules, 'packed CPU fixture imported Torch'")
        subprocess.run([sys.executable, "-I", "-c", probe, str(Path(__file__).resolve())],
            check=True, capture_output=True, timeout=10)

    def test_x86_sse2_register_path_and_disabled_fallback_in_x64_process(self):
        machine = platform.machine().lower()
        if sys.platform != "darwin" or machine not in {"arm64", "aarch64", "x86_64"}:
            self.skipTest("x64 executable check uses the installed universal Apple toolchain")
        if machine in {"arm64", "aarch64"}:
            probe = subprocess.run(["/usr/bin/arch", "-x86_64", "/usr/bin/true"], capture_output=True, timeout=5)
            if probe.returncode:
                self.skipTest("Rosetta x64 execution is unavailable; native x64 CI covers SSE2")
        source = Path(self.directory.name) / "x64-packed-proof.cpp"
        source.write_text(r'''
#include <cassert>
#include <vector>
#include "weighted_ternary.cpp"
#if !defined(OMNI_DISABLE_CPU_SIMD) && !defined(OMNI_PACKED_X86_SSE2)
#error The x64 proof must actually compile the SSE2 path.
#endif
#if defined(OMNI_DISABLE_CPU_SIMD) && defined(OMNI_PACKED_CPU_SIMD)
#error The disabled proof must actually use portable scalar code.
#endif
int main() {
    uint32_t random = 729;
    auto next = [&]() { random = random * 1664525u + 1013904223u; return random; };
    for (int64_t samples : {1, 3, 4, 5, 8, 9}) for (int64_t width : {1, 7, 8, 9, 15, 16, 17, 63, 65, 257}) {
        constexpr int64_t rows = 7;
        const int64_t stride = (width + 3) / 4;
        std::vector<uint8_t> signs(rows * stride, 0x55), states(rows * width);
        std::vector<int8_t> input(samples * width);
        for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < width; ++c) {
            uint8_t& value = signs[r * stride + c / 4];
            value = (value & ~(3u << (2 * (c % 4)))) | ((next() % 3) << (2 * (c % 4)));
            states[r * width + c] = uint8_t(next());
        }
        for (auto& value : input) value = int8_t(next());
        for (bool weighted : {false, true}) {
            std::vector<int64_t> out(samples * rows);
            assert(omni_weighted_ternary_forward_i8(input.data(), signs.data(), weighted ? states.data() : nullptr,
                samples, width, rows, out.data()) == 0);
            for (int64_t b = 0; b < samples; ++b) for (int64_t r = 0; r < rows; ++r) {
                int64_t sum = 0;
                for (int64_t c = 0; c < width; ++c) {
                    const int sign = int((signs[r * stride + c / 4] >> (2 * (c % 4))) & 3) - 1;
                    sum += int64_t(input[b * width + c]) * sign * (weighted ? (states[r * width + c] & 15) + 1 : 1);
                }
                assert(out[b * rows + r] == sum);
            }
        }
    }
    const int64_t width = 1100001;
    std::vector<int8_t> input(4 * width, -128);
    std::vector<uint8_t> signs((width + 3) / 4, 0xaa), states(width, 255);
    int64_t output[4];
    assert(omni_weighted_ternary_forward_i8(input.data(), signs.data(), states.data(), 4, width, 1, output) == 0);
    for (auto value : output) assert(value == -128 * 16 * width);
    return 0;
}
''')
        compiler = shutil.which("clang++") or shutil.which("c++")
        for disabled in (False, True):
            executable = source.with_name("x64-portable-proof" if disabled else "x64-sse2-proof")
            subprocess.run([compiler, "-arch", "x86_64", "-O3", "-std=c++17", "-I", str(KERNELS),
                *(["-DOMNI_DISABLE_CPU_SIMD=1"] if disabled else []), str(source), "-o", str(executable)],
                check=True, capture_output=True, timeout=30)
            command = ["/usr/bin/arch", "-x86_64", str(executable)] if machine in {"arm64", "aarch64"} else [str(executable)]
            subprocess.run(command, check=True, capture_output=True, timeout=10)

    def test_standard_reserved_codes_are_rejected_in_every_vector_and_tail_lane(self):
        width = 25
        activity = (C.c_int8 * width)(*([127] * width))
        for lane in range(width):
            signs = [2] * width
            signs[lane] = 3
            packed = bytes_array(pack_bits(signs, 2, 0x55))
            for variant in ("current", "scalar", "portable"):
                function = self.libraries["standard", variant].omni_weighted_ternary_forward_i8
                function.argtypes = [C.c_void_p] * 3 + [C.c_int64] * 3 + [C.c_void_p]
                out = (C.c_int64 * 1)(123)
                self.assertEqual(function(activity, packed, None, 1, width, 1, out), 1)
                self.assertEqual(out[0], 123)

    def test_standard_batch_reserved_late_rows_preserve_original_partial_outputs(self):
        samples, width, rows = 8, 17, 4
        activity = (C.c_int8 * (samples * width))(*range(samples * width))
        for corrupt_row in (1, 3):
            for corrupt_column in (0, 7, 8, 16):
                codes = [[2] * width for _ in range(rows)]
                codes[corrupt_row][corrupt_column] = 3
                packed = bytes_array(b"".join(pack_bits(row, 2, 0x55) for row in codes))
                observed = []
                for variant in ("current", "scalar", "portable", "single-sample"):
                    function = self.libraries["standard", variant].omni_weighted_ternary_forward_i8
                    function.argtypes = [C.c_void_p] * 3 + [C.c_int64] * 3 + [C.c_void_p]
                    out = (C.c_int64 * (samples * rows))(*([123] * (samples * rows)))
                    observed.append((function(activity, packed, None, samples, width, rows, out), bytes(out)))
                self.assertEqual(observed, [observed[1]] * len(observed))

    def test_standard_grouped_gradient_invalid_lane_preserves_original_partial_outputs(self):
        samples, width, rows = 2, 9, 3
        gradient = (C.c_float * (samples * rows))(*range(samples * rows))
        for corrupt_column in range(width):
            codes = [[2] * width for _ in range(rows)]
            codes[-1][corrupt_column] = 3
            packed = bytes_array(b"".join(pack_bits(row, 2, 0x55) for row in codes))
            observed = []
            for variant in ("current", "scalar", "portable"):
                function = self.libraries["standard", variant].omni_weighted_ternary_input_gradient_f32
                function.argtypes = [C.c_void_p] * 3 + [C.c_int64] * 3 + [C.c_void_p]
                out = (C.c_float * (samples * width))(*([123.] * (samples * width)))
                observed.append((function(gradient, packed, None, samples, width, rows, out), bytes(out)))
            self.assertEqual(observed, [observed[1]] * len(observed))

    def test_standard_tiled_cabi_overlaps_retain_original_write_order(self):
        # Raw CABI previously accepted overlaps; real tensor callers use
        # disjoint allocations. Do not silently change that uncommon behavior.
        for transpose in (False, True):
            samples, width, rows = 4, 16, 3
            for overlap in ("input", "signs", "states"):
                observed = []
                for variant in ("current", "scalar", "portable"):
                    backing = (C.c_uint64 * 256)()
                    input_type = C.c_float if transpose else C.c_int8
                    input_count = samples * (rows if transpose else width)
                    values = (input_type * input_count)(*([1] * input_count))
                    signs = bytes_array(bytes([0xaa]) * (rows * ((width + 3) // 4)))
                    states = bytes_array(bytes([0x35]) * (rows * width))
                    if overlap == "input": C.memmove(backing, values, C.sizeof(values)); values = C.cast(backing, C.POINTER(input_type))
                    if overlap == "signs": C.memmove(backing, signs, C.sizeof(signs)); signs = C.cast(backing, C.POINTER(C.c_uint8))
                    if overlap == "states": C.memmove(backing, states, C.sizeof(states)); states = C.cast(backing, C.POINTER(C.c_uint8))
                    function = getattr(self.libraries["standard", variant], "omni_weighted_ternary_input_gradient_f32"
                        if transpose else "omni_weighted_ternary_forward_i8")
                    function.argtypes = [C.c_void_p] * 3 + [C.c_int64] * 3 + [C.c_void_p]
                    observed.append((function(values, signs, states, samples, width, rows, backing), bytes(backing)))
                with self.subTest(transpose=transpose, overlap=overlap):
                    self.assertEqual(observed, [observed[1]] * len(observed))

    def test_standard_empty_and_invalid_dimensions_keep_the_existing_contract(self):
        for samples, width, rows, expected in ((1, 0, 1, 0), (0, 8, 1, 0), (1, 8, 0, 0),
                (-1, 1, 1, 2), (1, -1, 1, 2), (1, 1, -1, 2), (0, (2**63 - 1) // 2048 + 1, 1, 2)):
            for variant in ("current", "scalar", "portable"):
                function = self.libraries["standard", variant].omni_weighted_ternary_forward_i8
                function.argtypes = [C.c_void_p] * 3 + [C.c_int64] * 3 + [C.c_void_p]
                out = (C.c_int64 * 1)(123)
                self.assertEqual(function(None, None, None, samples, width, rows, out), expected)
                self.assertEqual(out[0], 0 if samples == 1 and width == 0 and rows == 1 else 123)

    def test_standard_signed64_accumulation_exceeds_signed32_exactly(self):
        width = 1_100_000
        activity = (C.c_int8 * width)(*([-128] * width))
        packed = bytes_array(bytes([0xAA]) * ((width + 3) // 4))
        states = bytes_array(bytes([255]) * width)
        for variant in ("current", "scalar", "portable"):
            function = self.libraries["standard", variant].omni_weighted_ternary_forward_i8
            function.argtypes = [C.c_void_p] * 3 + [C.c_int64] * 3 + [C.c_void_p]
            out = (C.c_int64 * 1)()
            self.assertEqual(function(activity, packed, states, 1, width, 1, out), 0)
            self.assertEqual(out[0], -128 * 16 * width)

    def basic_case(self, rows, width, samples, *, seed=103, transpose=False):
        rng = random.Random(seed)
        count = rows * width
        signs = [rng.randrange(-1, 2) for _ in range(count)]
        # Cover subnormals and very different scales while avoiding overflow.
        scales = [rng.choice((2**-24, 2**-14, .125, 1., 3.5, 65504.)) for _ in range((count + 127) // 128)]
        codes, scale_bytes = basic_stream(signs, scales)
        length = samples * (rows if transpose else width)
        values = (C.c_float * length)(*(rng.choice((-1., 1.)) * 2. ** rng.randrange(-70, 70) for _ in range(length)))
        results = []
        for variant in ("current", "scalar", "single-sample-forward", "literal"):
            output_count = samples * (width if transpose else rows)
            out = (C.c_float * output_count)()
            scratch = (C.c_uint32 * 40)()
            library = self.libraries["basic", "current" if variant == "literal" else variant]
            name = "omni_basic_radix3_input_gradient_f32" if transpose else "omni_basic_radix3_forward_f32"
            function = getattr(library, name + ("_literal" if variant == "literal" else ""))
            function.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64,
                C.c_int64, C.c_int64, C.c_int64, C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64]
            args = values, length, codes, len(codes), scale_bytes, len(scale_bytes), samples, width, rows, out, output_count, scratch, 160
            self.assertEqual(function(*args), 0)
            results.append((function, args, out))
        self.assertEqual(bytes(results[0][2]), bytes(results[1][2]), (rows, width, samples, transpose))
        self.assertEqual(bytes(results[0][2]), bytes(results[2][2]), (rows, width, samples, transpose))
        self.assertEqual(bytes(results[1][2]), bytes(results[3][2]), (rows, width, samples, transpose))
        return results

    def test_basic_prefill_sample_tiles_keep_exact_float_order_group_cuts_and_tails(self):
        for samples in (4, 5, 7, 8, 9):
            for width in (1, 7, 8, 31, 127, 128, 129, 257):
                with self.subTest(samples=samples, width=width):
                    self.basic_case(9, width, samples, seed=samples + width)

    def test_basic_prefill_late_sample_overflow_never_publishes_partial_outputs(self):
        samples, rows, width = 4, 2, 8
        signs = [0] * (rows * width); signs[-1] = 1
        codes, scales = basic_stream(signs, [65504.])
        values = (C.c_float * (samples * width))()
        values[-1] = 3.4028234663852886e38
        for variant in ("current", "scalar", "single-sample-forward"):
            function = self.libraries["basic", variant].omni_basic_radix3_forward_f32
            function.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64,
                C.c_int64, C.c_int64, C.c_int64, C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64]
            scratch = (C.c_uint32 * 40)()
            out = (C.c_float * (samples * rows))(*([123.] * (samples * rows)))
            self.assertEqual(function(values, samples * width, codes, len(codes), scales, len(scales),
                samples, width, rows, out, samples * rows, scratch, 160), 9)
            self.assertEqual(list(out), [123.] * (samples * rows))

    def test_basic_limb_lookup_matches_original_bits_for_every_tail_and_offset(self):
        for width in (*range(1, 129), 129, 255, 256, 257):
            self.basic_case(9, width, 2, seed=width)
        for width in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 33, 129, 257):
            self.basic_case(17, width, 2, seed=width, transpose=True)

    def test_basic_tiled_adjoint_late_overflow_leaves_every_output_untouched(self):
        rows, width = 2, 8
        signs = [0] * (rows * width)
        signs[-1] = 1
        codes, scales = basic_stream(signs, [65504.])
        values = (C.c_float * rows)(0, 3.4028234663852886e38)
        for variant in ("current", "scalar"):
            function = self.libraries["basic", variant].omni_basic_radix3_input_gradient_f32
            function.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64,
                C.c_int64, C.c_int64, C.c_int64, C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64]
            scratch = (C.c_uint32 * 40)()
            out = (C.c_float * width)(*([123.] * width))
            self.assertEqual(function(values, rows, codes, len(codes), scales, len(scales),
                1, width, rows, out, width, scratch, 160), 9)
            self.assertEqual(list(out), [123.] * width)

    def ultra_case(self, rows, width, samples, *, seed=107, dtype="i8"):
        rng = random.Random(seed)
        signs = bytes_array(b"".join(pack_bits([rng.randrange(3) for _ in range(width)], 2, 0x55) for _ in range(rows)))
        strengths = bytes_array(b"".join(pack_bits([rng.randrange(26) for _ in range(width)], 5) for _ in range(rows)))
        resistance = bytes_array(b"".join(pack_bits([rng.randrange(16) for _ in range(width)], 4) for _ in range(rows)))
        in_type, out_type = {"i8": (C.c_int8, C.c_int64), "f32": (C.c_float, C.c_float), "f64": (C.c_double, C.c_double)}[dtype]
        source = [rng.randrange(-128, 128) for _ in range(samples * width)] if dtype == "i8" else [
            rng.choice((-1., 1.)) * 2. ** rng.randrange(-70, 70) for _ in range(samples * width)]
        values = (in_type * len(source))(*source)
        results = []
        for variant in ("current", "scalar", "portable", "single-sample", "literal"):
            out = (out_type * (samples * rows))()
            library = self.libraries["ultra", "current" if variant == "literal" else variant]
            function = getattr(library, "omni_ultra26_forward_" + dtype + ("_literal" if variant == "literal" else ""))
            function.argtypes = [C.c_void_p] * 4 + [C.c_int64] * 6 + [C.c_void_p]
            args = values, signs, strengths, resistance, samples, width, rows, len(signs), len(strengths), len(resistance), out
            self.assertEqual(function(*args), 0)
            results.append((function, args, out))
        self.assertEqual(bytes(results[0][2]), bytes(results[1][2]), (rows, width, dtype))
        self.assertEqual(bytes(results[0][2]), bytes(results[2][2]), (rows, width, dtype, "portable"))
        self.assertEqual(bytes(results[0][2]), bytes(results[3][2]), (rows, width, dtype, "single-sample"))
        self.assertEqual(bytes(results[1][2]), bytes(results[4][2]), (rows, width, dtype, "literal"))
        return results

    def test_ultra_grouped_decode_matches_scalar_bits_with_all_tails_and_float_cancellation(self):
        for width in (*range(1, 34), 127, 128, 129, 257):
            for dtype in ("i8", "f32", "f64"):
                self.ultra_case(7, width, 3, seed=width, dtype=dtype)

    def test_ultra_four_sample_decode_reuse_matches_prior_vector_and_scalar_paths(self):
        for samples in (4, 5, 7, 8, 9):
            for width in (1, 7, 8, 9, 17, 31, 32, 33, 63, 64, 65, 257, 4097):
                self.ultra_case(3, width, samples, seed=width * 17 + samples)

    def test_ultra_batched_invalid_late_streams_leave_every_output_byte_untouched(self):
        width, rows = 17, 3
        for samples in (4, 7, 8):
            values = (C.c_int8 * (samples * width))(*([-128] * (samples * width)))
            signs = b"".join(pack_bits([2] * width, 2, 0x55) for _ in range(rows))
            gains = b"".join(pack_bits([25] * width, 5) for _ in range(rows))
            resistance = b"".join(pack_bits([0] * width, 4) for _ in range(rows))
            for stream in ("signs", "strengths", "resistance"):
                s, g, r = bytearray(signs), bytearray(gains), bytearray(resistance)
                if stream == "signs": s[-1] = (s[-1] & 252) | 3
                elif stream == "strengths":
                    g[-((width * 5 + 7) // 8):] = pack_bits([25] * (width - 1) + [26], 5)
                else: r[-1] |= 16
                packed, strengths, resistant = map(bytes_array, (s, g, r))
                for variant in ("current", "scalar", "portable", "single-sample"):
                    function = self.libraries["ultra", variant].omni_ultra26_forward_i8
                    function.argtypes = [C.c_void_p] * 4 + [C.c_int64] * 6 + [C.c_void_p]
                    output = (C.c_int64 * (samples * rows))(*([0x12345678] * (samples * rows)))
                    self.assertEqual(function(values, packed, strengths, resistant, samples, width, rows,
                        len(packed), len(strengths), len(resistant), output), 1, (samples, stream, variant))
                    self.assertEqual(list(output), [0x12345678] * (samples * rows))

    def test_ultra_batched_aliases_retain_the_original_sample_major_buffer_effects(self):
        samples, width, rows = 5, 17, 3
        original = {
            "input": bytes((i * 29 + 7) % 256 for i in range(samples * width)),
            "signs": b"".join(pack_bits([(i + row) % 3 for i in range(width)], 2, 0x55) for row in range(rows)),
            "strengths": b"".join(pack_bits([(i * 3 + row) % 26 for i in range(width)], 5) for row in range(rows)),
            "resistance": b"".join(pack_bits([i % 16 for i in range(width)], 4) for _ in range(rows)),
        }
        for alias in original:
            results = []
            for variant in ("current", "scalar", "portable", "single-sample"):
                backing = (C.c_uint64 * 32)()
                C.memmove(backing, original[alias], len(original[alias]))
                streams = {name: bytes_array(data) for name, data in original.items()}
                streams[alias] = backing
                function = self.libraries["ultra", variant].omni_ultra26_forward_i8
                function.argtypes = [C.c_void_p] * 4 + [C.c_int64] * 6 + [C.c_void_p]
                status = function(streams["input"], streams["signs"], streams["strengths"], streams["resistance"],
                    samples, width, rows, len(original["signs"]), len(original["strengths"]), len(original["resistance"]), backing)
                self.assertEqual(status, 0, (alias, variant))
                results.append(bytes(backing))
            self.assertTrue(all(value == results[0] for value in results), alias)

    def test_ultra_zero_geometry_and_required_pointers_keep_the_previous_contract(self):
        for variant in ("current", "scalar", "portable", "single-sample"):
            function = self.libraries["ultra", variant].omni_ultra26_forward_i8
            function.argtypes = [C.c_void_p] * 4 + [C.c_int64] * 6 + [C.c_void_p]
            self.assertEqual(function(None, None, None, None, 0, 0, 0, 0, 0, 0, None), 0)
            # No row exists, so the unchanged invocation must not dereference
            # even a non-null minimal activity placeholder.
            one = (C.c_int8 * 1)(42)
            self.assertEqual(function(one, None, None, None, 5, 9, 0, 0, 0, 0, None), 0)
            output = (C.c_int64 * 15)(*([123] * 15))
            self.assertEqual(function(None, None, None, None, 5, 0, 3, 0, 0, 0, output), 0)
            self.assertEqual(list(output), [0] * 15)
            signs = bytes_array(b"".join(pack_bits([0] * 9, 2, 0x55) for _ in range(3)))
            gains = bytes_array(b"".join(pack_bits([0] * 9, 5) for _ in range(3)))
            resistance = bytes_array(b"".join(pack_bits([0] * 9, 4) for _ in range(3)))
            self.assertEqual(function(None, signs, gains, resistance, 0, 9, 3,
                len(signs), len(gains), len(resistance), None), 0)
            self.assertEqual(function(None, signs, gains, resistance, 5, 9, 3,
                len(signs), len(gains), len(resistance), output), 3)

    def test_ultra_all_strength_codes_and_padding_are_validated_before_output(self):
        width, rows = 17, 2
        values = (C.c_int8 * width)(*([-128] * width))
        sign_rows = [[2] * width for _ in range(rows)]
        resistance_bytes = b"".join(pack_bits([0] * width, 4) for _ in range(rows))
        for lane in range(width):
            for code in range(32):
                strengths = [[0] * width for _ in range(rows)]
                strengths[-1][lane] = code
                signs = bytes_array(b"".join(pack_bits(row, 2, 0x55) for row in sign_rows))
                gains = bytes_array(b"".join(pack_bits(row, 5) for row in strengths))
                resistance = bytes_array(resistance_bytes)
                for variant in ("current", "scalar", "portable"):
                    function = self.libraries["ultra", variant].omni_ultra26_forward_i8
                    function.argtypes = [C.c_void_p] * 4 + [C.c_int64] * 6 + [C.c_void_p]
                    out = (C.c_int64 * rows)(999, 999)
                    status = function(values, signs, gains, resistance, 1, width, rows,
                        len(signs), len(gains), len(resistance), out)
                    self.assertEqual(status, 0 if code < 26 else 1, (lane, code, variant))
                    self.assertEqual(list(out), [-128 * width, -128 * (width + code)] if code < 26 else [999, 999])
        for stream, mask in (("sign", 4), ("strength", 32), ("resistance", 16)):
            signs = bytearray(b"".join(pack_bits(row, 2, 0x55) for row in sign_rows))
            gains = bytearray(b"".join(pack_bits([0] * width, 5) for _ in range(rows)))
            resistance = bytearray(resistance_bytes)
            {"sign": signs, "strength": gains, "resistance": resistance}[stream][-1] ^= mask
            signs, gains, resistance = map(bytes_array, (signs, gains, resistance))
            for variant in ("current", "scalar", "portable"):
                function = self.libraries["ultra", variant].omni_ultra26_forward_i8
                function.argtypes = [C.c_void_p] * 4 + [C.c_int64] * 6 + [C.c_void_p]
                out = (C.c_int64 * rows)(999, 999)
                self.assertEqual(function(values, signs, gains, resistance, 1, width, rows,
                    len(signs), len(gains), len(resistance), out), 1, (stream, variant))
                self.assertEqual(list(out), [999, 999])

    def test_ultra_vector_signed64_accumulation_exceeds_signed32_with_odd_tail(self):
        width = 1_100_001
        values = (C.c_int8 * width)()
        C.memset(values, 128, width)
        signs = bytes_array(bytes([0xAA]) * (width // 4) + pack_bits([2] * (width % 4), 2, 0x55))
        strengths = bytes_array(pack_bits([25] * 8, 5) * (width // 8) + pack_bits([25] * (width % 8), 5))
        resistance = bytes_array(bytes((width + 1) // 2))
        for variant in ("current", "scalar", "portable"):
            function = self.libraries["ultra", variant].omni_ultra26_forward_i8
            function.argtypes = [C.c_void_p] * 4 + [C.c_int64] * 6 + [C.c_void_p]
            out = (C.c_int64 * 1)()
            self.assertEqual(function(values, signs, strengths, resistance, 1, width, 1,
                len(signs), len(strengths), len(resistance), out), 0)
            self.assertEqual(out[0], -128 * 26 * width)

    def benchmark(self):
        report = []
        for name, results in (("standard-i8-128x4096", self.standard_case(128, 4096, 1)),
                ("standard-prefill-i8-8x128x4096", self.standard_case(128, 4096, 8)),
                ("basic-f32-32x1024", self.basic_case(32, 1024, 1)),
                ("basic-adjoint-f32-32x129", self.basic_case(32, 129, 1, transpose=True)),
                ("ultra-i8-128x4096", self.ultra_case(128, 4096, 1)),
                ("ultra-prefill-i8-8x128x4096", self.ultra_case(128, 4096, 8)),
                ("ultra-f32-128x4096", self.ultra_case(128, 4096, 1, dtype="f32"))):
            current, scalar = results[:2]
            for function, args, _ in results:
                self.assertEqual(function(*args), 0)
            measurements = {"before": [], "current": [], "after": []}
            for _ in range(5):
                for phase, entry in (("before", scalar), ("current", current), ("after", scalar)):
                    function, args, _ = entry
                    started = time.perf_counter_ns()
                    for repeat in range(3):
                        self.assertEqual(function(*args), 0)
                    measurements[phase].append((time.perf_counter_ns() - started) / 3)
            before, elapsed, after = (statistics.median(measurements[key]) for key in ("before", "current", "after"))
            self.assertEqual(bytes(current[2]), bytes(scalar[2]))
            report.append({"primitive": name, "referenceBeforeUs": round(before / 1000, 2),
                "currentUs": round(elapsed / 1000, 2), "referenceAfterUs": round(after / 1000, 2),
                "pairedSpeedup": round(statistics.mean((before, after)) / elapsed, 3), "exactBytes": True})
        print("LOSSLESS_PACKED_CPU " + json.dumps({"platform": platform.platform(), "machine": platform.machine(),
            "compiler": self.compiler, "familyCompilerFlags": self.flags,
            "scope": "standalone arithmetic primitives only; no whole-brain throughput claim", "results": report}), flush=True)


if __name__ == "__main__":
    benchmark = "--benchmark" in sys.argv
    if benchmark:
        sys.argv.remove("--benchmark")
        PackedCpuLosslessCases.setUpClass()
        try:
            PackedCpuLosslessCases().benchmark()
        finally:
            PackedCpuLosslessCases.doClassCleanups()
    else:
        unittest.main()
