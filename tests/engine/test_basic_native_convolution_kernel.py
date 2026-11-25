"""DRAFT stdlib/ctypes direct CONVOLUTION ABI6 arithmetic controls.

Opt-in ONLY after peer review. One explicit build uses its owned empty temp
directory, never installed artifacts. These controls cannot qualify a Basic
factory/view/source issuer, resource policy, backward wave or whole brain.
"""
import ctypes
import hashlib
import importlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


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


def f32(value):
    return ctypes.c_float(value).value


def flat(coordinate, shape):
    result = 0
    for item, size in zip(coordinate, shape):
        result = result * size + item
    return result


def coordinates(shape):
    return itertools.product(*(range(size) for size in shape))


def edges(geometry):
    """Small independent reference edge enumeration, no im2col/model."""
    d = geometry.declaration
    kernel_count, incoming, outgoing = math.prod(d.kernel_size), d.in_channels // d.groups, d.out_channels // d.groups
    input_positions, output_positions = math.prod(geometry.input_shape), math.prod(geometry.output_shape)
    for batch in range(geometry.batch):
        for group in range(d.groups):
            for local_output in range(outgoing):
                output_channel = group * outgoing + local_output
                for local_input in range(incoming):
                    input_channel = group * incoming + local_input
                    for kernel_index, kernel in enumerate(coordinates(d.kernel_size)):
                        logical = ((output_channel * kernel_count + kernel_index) * incoming + local_input if d.transposed
                            else output_channel * incoming * kernel_count + local_input * kernel_count + kernel_index)
                        source_shape = geometry.input_shape if d.transposed else geometry.output_shape
                        target_shape = geometry.output_shape if d.transposed else geometry.input_shape
                        for source in coordinates(source_shape):
                            target = tuple(position * step - pad + offset * rate for position, step, pad, offset, rate
                                in zip(source, d.stride, d.padding, kernel, d.dilation))
                            if any(item < 0 or item >= size for item, size in zip(target, target_shape)):
                                continue
                            input_position = flat(source if d.transposed else target, geometry.input_shape)
                            output_position = flat(target if d.transposed else source, geometry.output_shape)
                            yield (logical, (batch * d.in_channels + input_channel) * input_positions + input_position,
                                (batch * d.out_channels + output_channel) * output_positions + output_position)


def reference(geometry, levels, scales, inputs, downstream):
    output, dx, derivative = [0.] * geometry.output_elements, [0.] * geometry.input_elements, [0.] * len(levels)
    for logical, source, target in edges(geometry):
        weight = levels[logical] * scales[logical // 128]
        output[target] += float(inputs[source]) * weight
        dx[source] += float(downstream[target]) * weight
        derivative[logical] += float(inputs[source]) * float(downstream[target])
    return tuple([f32(value) for value in values] for values in (output, dx, derivative))


@unittest.skipUnless(os.environ.get("OMNI_BASIC_CONV_ABI6_REVIEWED") == "1", "draft ABI6 sources await peer review")
class BasicNativeConvolutionKernelCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        name = "_omni_basic_convolution_abi_contract"
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / "engine/omni_core")]
        sys.modules[name] = package
        cls.L = importlib.import_module(name + ".basic_convolution_layout")
        cls.C = importlib.import_module(name + ".basic_ternary_codec")
        cls.T = importlib.import_module(name + ".basic_ternary_layout")
        cls.K = importlib.import_module(name + ".basic_convolution_kernel")
        cls.old_paths = [ROOT / "engine/omni_core/kernels" / value for value in
            ("weighted_ternary.cpp", "ultra_weighted_ternary.cpp", "basic_radix3.cpp", "basic_tables.cpp", "basic_gains.cpp")]
        cls.old_paths = [path for path in cls.old_paths if path.is_file()]
        installed = ROOT / "engine/omni_core/native"
        if installed.is_dir():
            cls.old_paths.extend(path for path in installed.iterdir() if path.is_file())
        cls.old_hashes = {path: sha(path) for path in cls.old_paths}
        cls.directory = Path(tempfile.mkdtemp(prefix="omni-basic-convolution-abi6-tests-"))
        cls.retain = True
        cls.addClassCleanup(cls.retire)
        spec = importlib.util.spec_from_file_location("omni_basic_convolution_temp_builder",
            ROOT / "scripts/build-basic-convolution-native-kernels.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        cls.builder = builder
        cls.manifest = builder.build(cls.directory)
        cls.library = cls.K.load_basic_convolution_kernel(cls.directory)
        if cls.library is None:
            raise AssertionError("actual temporary ABI6 artifact did not load")
        cls.retain = False

    @classmethod
    def retire(cls):
        print("BASIC_CONVOLUTION_ABI6_ARTIFACT " + json.dumps({"path": str(cls.directory), "retained": cls.retain,
            "arithmeticOnly": True, "neuralRuntime": False, "resourcePolicyQualified": False}), flush=True)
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
            raise AssertionError("ABI6 build changed older ABI source or installed artifacts")

    def geometry(self, dimensions=1, transposed=False, batch=2, **fields):
        cases = {1: dict(in_channels=14, out_channels=14, kernel_size=3, stride=2, padding=1, dilation=2,
                groups=2, output_padding=1 if transposed else 0),
            2: dict(in_channels=6, out_channels=10, kernel_size=(2, 3), stride=(2, 1), padding=(1, 1),
                dilation=(1, 2), groups=2, output_padding=(1, 0) if transposed else 0),
            3: dict(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 2, 1), padding=1,
                dilation=(1, 1, 2), groups=3, output_padding=(0, 1, 0) if transposed else 0)}
        options = cases[dimensions]
        shape = fields.pop("input_shape", {1: (7,), 2: (3, 4), 3: (3, 3, 4)}[dimensions])
        options.update(fields)
        declaration = self.L.BasicConvolutionDeclaration("media.conv", dimensions, transposed, **options)
        return self.L.BasicConvolutionGeometry(declaration, batch, shape)

    def words(self, geometry):
        return (ctypes.c_int64 * self.K.BASIC_CONVOLUTION_GEOMETRY_WORDS)(*geometry.words())

    def scratch(self):
        return (ctypes.c_uint32 * (self.K.BASIC_CONVOLUTION_SCRATCH_BYTES // 4))()

    def wire(self, geometry, levels=None, shared=None):
        spec = geometry.declaration.weight_layout.weights
        levels = [((index * 17 + index // 11) % 3) - 1 for index in range(spec.count)] if levels is None else levels
        shared = [.25 + (group % 7) * .125 for group in range(spec.groups)] if shared is None else shared
        encoded = b"".join(self.C.iter_pack_scales(shared, spec.groups))
        scales = [struct.unpack_from("<e", encoded, index * 2)[0] for index in range(spec.groups)]
        return spec, levels, raw(b"".join(self.C.iter_pack_trits(levels, spec.count))), raw(encoded), scales

    def project(self, geometry, activity, codes, scales, *, adjoint=False, literal=False):
        words, work = self.words(geometry), self.scratch()
        output = floats([321.] * (geometry.input_elements if adjoint else geometry.output_elements))
        function = (self.library.omni_basic_radix3_convolution_input_gradient_f32 if adjoint
            else self.library.omni_basic_radix3_convolution_forward_f32_literal if literal
            else self.library.omni_basic_radix3_convolution_forward_f32)
        status = function(words, len(words), activity, len(activity), codes, len(codes), scales, len(scales),
            output, len(output), work, ctypes.sizeof(work))
        self.assertEqual(status, 0)
        return list(output)

    def test_all_six_grouped_families_forward_dx_and_flat128_derivatives(self):
        for dimensions in (1, 2, 3):
            for transposed in (False, True):
                with self.subTest(dimensions=dimensions, transposed=transposed):
                    geometry = self.geometry(dimensions, transposed)
                    spec, levels, codes, scales, effective = self.wire(geometry)
                    self.assertGreater(spec.count, 128)
                    inputs = floats([((index * 11) % 19 - 9) / 16 for index in range(geometry.input_elements)])
                    downstream = floats([((index * 5) % 13 - 6) / 8 for index in range(geometry.output_elements)])
                    expected, expected_dx, expected_derivatives = reference(geometry, levels, effective, inputs, downstream)
                    before = bytes(inputs), bytes(downstream), bytes(codes), bytes(scales)
                    self.assertEqual(self.project(geometry, inputs, codes, scales), expected)
                    self.assertEqual(self.project(geometry, downstream, codes, scales, adjoint=True), expected_dx)
                    words = self.words(geometry)
                    for group in range(spec.groups):
                        span = self.T.group_bit_span(spec, group)
                        output = floats([321.] * span.trits)
                        status = self.library.omni_basic_radix3_convolution_derivative_group_f32(words, len(words),
                            inputs, len(inputs), downstream, len(downstream), group, output, len(output))
                        self.assertEqual(status, 0)
                        self.assertEqual(list(output), expected_derivatives[span.logical_start:span.logical_start + span.trits])
                    self.assertEqual((bytes(inputs), bytes(downstream), bytes(codes), bytes(scales)), before)

    def test_depthwise_multiplier_and_empty_batch(self):
        for transposed in (False, True):
            geometry = self.geometry(transposed=transposed, in_channels=3, out_channels=6, groups=3,
                kernel_size=3, stride=2, dilation=1, padding=1, output_padding=1 if transposed else 0)
            spec, levels, codes, scales, effective = self.wire(geometry)
            inputs, downstream = floats([1.] * geometry.input_elements), floats([.5] * geometry.output_elements)
            expected, dx, _derivative = reference(geometry, levels, effective, inputs, downstream)
            self.assertEqual(self.project(geometry, inputs, codes, scales), expected)
            self.assertEqual(self.project(geometry, downstream, codes, scales, adjoint=True), dx)
            empty = self.L.BasicConvolutionGeometry(geometry.declaration, 0, geometry.input_shape)
            words, output, work = self.words(empty), floats([321.] * min(128, spec.count)), self.scratch()
            for function in (self.library.omni_basic_radix3_convolution_forward_f32,
                    self.library.omni_basic_radix3_convolution_input_gradient_f32):
                self.assertEqual(function(words, len(words), None, 0, codes, len(codes), scales, len(scales),
                    None, 0, work, ctypes.sizeof(work)), 0)
            self.assertEqual(self.library.omni_basic_radix3_convolution_derivative_group_f32(words, len(words),
                None, 0, None, 0, 0, output, len(output)), 0)
            self.assertEqual(list(output), [0.] * len(output))

    def test_vision_forward_large_finite_values_stay_exact_and_overflow_is_atomic(self):
        # Even axes exercise both optimized routes on Apple arm64.
        geometry = self.geometry(2, batch=1, in_channels=3, out_channels=5, input_shape=(10, 12),
            groups=1, kernel_size=3, stride=2, dilation=1, padding=1)
        spec, levels, codes, scales, effective = self.wire(geometry)
        self.assertGreater(spec.count, 128)
        bound = 2.0 ** 96
        just_above = struct.unpack("<f", struct.pack("<I", 0x6f800001))[0]
        words = self.words(geometry)
        for last, literal in itertools.product((bound, just_above), (False, True)):
            with self.subTest(last=last, literal=literal):
                inputs = floats([[-0., 2.0 ** -149, -bound, 1., -3.0 / 16][i % 5]
                    for i in range(geometry.input_elements - 1)] + [last])
                before = bytes(inputs), bytes(codes), bytes(scales)
                expected, _, _ = reference(geometry, levels, effective, inputs, [0.] * geometry.output_elements)
                self.assertEqual(bytes(floats(self.project(geometry, inputs, codes, scales, literal=literal))), bytes(floats(expected)))
                self.assertEqual((bytes(inputs), bytes(codes), bytes(scales)), before)

        _, _, codes, scales, _ = self.wire(geometry, [1] * spec.count, [65504.] * spec.groups)
        f32_max = struct.unpack("<f", struct.pack("<I", 0x7f7fffff))[0]
        routes = (self.library.omni_basic_radix3_convolution_forward_f32,
            self.library.omni_basic_radix3_convolution_forward_f32_literal)
        for (tail, status), invoke in itertools.product(((f32_max, 9), (float("nan"), 8)), routes):
            with self.subTest(status=status, route=invoke.__name__):
                # The final input pixel reaches only the final spatial
                # position; earlier finite outputs must still not be written.
                inputs = floats([1.] * (geometry.input_elements - 1) + [tail])
                output = floats([-0.] * geometry.output_elements)
                work, before = self.scratch(), bytes(output)
                self.assertEqual(invoke(words, len(words), inputs, len(inputs),
                    codes, len(codes), scales, len(scales), output, len(output),
                    work, ctypes.sizeof(work)), status)
                self.assertEqual(bytes(output), before)

    def test_late_rank_scale_padding_and_nonfinite_activity_do_not_publish_output(self):
        geometry = self.geometry(in_channels=1, out_channels=129, groups=1, kernel_size=1, dilation=1, stride=1, padding=0)
        spec, _levels, good_codes, good_scales, _effective = self.wire(geometry, [0] * 129, [1., 2.])
        span = self.T.group_bit_span(spec, 1)
        bad_rank = bytearray(bytes(good_codes))
        rank = int.from_bytes(bad_rank[span.byte_start:span.byte_start + span.byte_count], "little")
        mask = ((1 << span.rank_bits) - 1) << span.bit_shift
        rank = (rank & ~mask) | ((3 ** span.trits) << span.bit_shift)
        bad_rank[span.byte_start:span.byte_start + span.byte_count] = rank.to_bytes(span.byte_count, "little")
        bad_padding = bytearray(bytes(good_codes))
        bad_padding[-1] |= 128
        cases = [(raw(bad_rank), good_scales, 3), (raw(bad_padding), good_scales, 4)]
        for bits in (0, 0x8000, 0xbc00, 0x7c00, 0x7c01):
            cases.append((good_codes, raw(bytes(good_scales[:2]) + bits.to_bytes(2, "little")), 5))
        words, work = self.words(geometry), self.scratch()
        for adjoint in (False, True):
            function = (self.library.omni_basic_radix3_convolution_input_gradient_f32 if adjoint
                else self.library.omni_basic_radix3_convolution_forward_f32)
            incoming = geometry.output_elements if adjoint else geometry.input_elements
            outgoing = geometry.input_elements if adjoint else geometry.output_elements
            activity = floats([1.] * incoming)
            for codes, scales, status in cases:
                output = floats([321.] * outgoing)
                self.assertEqual(function(words, len(words), activity, len(activity), codes, len(codes), scales,
                    len(scales), output, len(output), work, ctypes.sizeof(work)), status)
                self.assertEqual(list(output), [321.] * outgoing)
            for bad in (math.inf, -math.inf, math.nan):
                activity[-1] = bad
                output = floats([321.] * outgoing)
                self.assertEqual(function(words, len(words), activity, len(activity), good_codes, len(good_codes), good_scales,
                    len(good_scales), output, len(output), work, ctypes.sizeof(work)), 8)
                self.assertEqual(list(output), [321.] * outgoing)

    def test_extent_geometry_pointer_alias_and_alignment_refuse_before_any_write(self):
        geometry = self.geometry(batch=1, in_channels=1, out_channels=1, groups=1, kernel_size=1, dilation=1,
            stride=1, padding=0, input_shape=(2,))
        _spec, _levels, codes, scales, _effective = self.wire(geometry)
        words, inputs, output, work = self.words(geometry), floats([1., 2.]), floats([321., 321.]), self.scratch()
        function = self.library.omni_basic_radix3_convolution_forward_f32
        misaligned = (ctypes.c_uint32 * 41)()
        cases = ((inputs, codes, output, work, 159, 6), (inputs, codes, output, ctypes.byref(misaligned, 1), 160, 6),
            (inputs, codes, inputs, work, 160, 7), (inputs, codes, work, work, 160, 7),
            (inputs, codes, words, work, 160, 7), (inputs, codes, output, words, 160, 7),
            (inputs, work, output, work, 160, 7), (None, codes, output, work, 160, 7),
            (inputs, ctypes.c_void_p((1 << 64) - 1), output, work, 160, 7))
        for source, packed, target, temporary, size, status in cases:
            before = tuple(bytes(value) for value in (words, inputs, output, work, misaligned, codes, scales))
            self.assertEqual(function(words, len(words), source, 2, packed, len(codes), scales, len(scales),
                target, 2, temporary, size), status)
            self.assertEqual(tuple(bytes(value) for value in (words, inputs, output, work, misaligned, codes, scales)), before)
        self.assertEqual(function(words, len(words) - 1, inputs, 2, codes, len(codes), scales, len(scales),
            output, 2, work, 160), 2)
        self.assertEqual(function(words, len(words), inputs, 1, codes, len(codes), scales, len(scales),
            output, 2, work, 160), 2)
        for index, value in ((0, 2), (1, 4), (2, 2), (6, 2), (9, 2), (22, 1), (7, 1 << 54)):
            changed = self.words(geometry)
            changed[index] = value
            self.assertEqual(function(changed, len(changed), inputs, 2, codes, len(codes), scales, len(scales),
                output, 2, work, 160), 1)
            self.assertEqual(list(output), [321., 321.])

    def test_late_f32_overflow_primal_adjoint_and_derivative_keep_every_output_unpublished(self):
        maximum = f32(3.4028234663852886e38)
        for adjoint in (False, True):
            geometry = self.geometry(batch=1, in_channels=2 if adjoint else 1, out_channels=1 if adjoint else 2,
                groups=1, kernel_size=1, stride=1, padding=0, dilation=1, input_shape=(1,))
            _spec, _levels, codes, scales, _effective = self.wire(geometry, [0, 1], [65504.])
            words, activity, output, work = self.words(geometry), floats([maximum]), floats([321., 321.]), self.scratch()
            function = (self.library.omni_basic_radix3_convolution_input_gradient_f32 if adjoint
                else self.library.omni_basic_radix3_convolution_forward_f32)
            self.assertEqual(function(words, len(words), activity, 1, codes, len(codes), scales, len(scales),
                output, 2, work, 160), 9)
            self.assertEqual(list(output), [321., 321.])
        geometry = self.geometry(batch=1, in_channels=2, out_channels=1, groups=1, kernel_size=1,
            stride=1, padding=0, dilation=1, input_shape=(1,))
        words, inputs, downstream, output = self.words(geometry), floats([0., maximum]), floats([maximum]), floats([321., 321.])
        function = self.library.omni_basic_radix3_convolution_derivative_group_f32
        self.assertEqual(function(words, len(words), inputs, 2, downstream, 1, 0, output, 2), 9)
        self.assertEqual(list(output), [321., 321.])
        downstream[0] = math.nan
        self.assertEqual(function(words, len(words), inputs, 2, downstream, 1, 0, output, 2), 8)
        self.assertEqual(list(output), [321., 321.])
        downstream[0] = 1.
        self.assertEqual(function(words, len(words), inputs, 2, downstream, 1, 1, output, 2), 1)
        self.assertEqual(function(words, len(words), inputs, 2, downstream, 1, 0, output, 1), 2)
        before = bytes(inputs)
        self.assertEqual(function(words, len(words), inputs, 2, downstream, 1, 0, inputs, 2), 7)
        self.assertEqual(bytes(inputs), before)

    def test_derivative_cutoffs_keep_signed_zero_and_late_overflow_atomic(self):
        minimum = 2. ** -149
        maximum = f32(3.4028234663852886e38)
        routes = (self.library.omni_basic_radix3_convolution_derivative_group_f32,
            self.library.omni_basic_radix3_convolution_derivative_group_f32_literal)
        for (channels, rows, positions), function in itertools.product(((31, 1, 8), (32, 1, 7), (32, 1, 8), (16, 8, 8)), routes):
            with self.subTest(channels=channels, rows=rows, positions=positions, route=function.__name__):
                geometry = self.geometry(batch=1, in_channels=channels, out_channels=rows,
                    groups=1, kernel_size=1, stride=1, padding=0, dilation=1, input_shape=(positions,))
                words = self.words(geometry)
                inputs = floats([(-minimum if i % 2 else minimum) for i in range(channels) for _ in range(positions)])
                downstream = floats([1. / 16.] * geometry.output_elements)
                output = floats([321.] * (channels * rows))
                args = (words, len(words), inputs, len(inputs), downstream, len(downstream), 0, output, len(output))
                self.assertEqual(function(*args), 0)
                self.assertEqual(bytes(output), bytes(floats([(-0. if i % 2 else 0.)
                    for _ in range(rows) for i in range(channels)])))
                # The final derivative overflows. Earlier signed-zero
                # conversions must not become caller-visible writes.
                inputs[-1] = downstream[-1] = maximum
                for i in range(len(output)):
                    output[i] = 321.
                before = bytes(output)
                self.assertEqual(function(*args), 9)
                self.assertEqual(bytes(output), before)

    def test_closed_loader_and_temp_only_builder_refusals(self):
        self.assertEqual(self.library.omni_basic_radix3_convolution_kernel_abi(), 6)
        self.assertEqual((self.manifest["abi"], self.manifest["scratchBytes"], self.manifest["geometryWords"]), (6, 160, 25))
        self.assertFalse((self.directory / "basic-manifest.json").exists())
        for destination in (ROOT, self.directory):
            with self.assertRaises(ValueError):
                self.builder.build(destination)
        with tempfile.TemporaryDirectory(prefix="omni-basic-convolution-missing-") as missing, \
                patch.object(self.K.ctypes, "CDLL", side_effect=AssertionError("missing ABI6 must not load")):
            self.assertIsNone(self.K.load_basic_convolution_kernel(missing))
        for field, value in (("abi", True), ("abi", 3), ("version", 1.), ("geometryWords", 24),
                ("geometryVersion", True), ("scratchBytes", 2208), ("sourceSha256", "0" * 64)):
            with tempfile.TemporaryDirectory(prefix="omni-basic-convolution-corrupt-") as temporary:
                destination = Path(temporary)
                shutil.copy2(self.directory / self.manifest["file"], destination / self.manifest["file"])
                (destination / "basic-convolution-manifest.json").write_text(
                    json.dumps(dict(self.manifest, **{field: value})), encoding="utf-8")
                with patch.object(self.K.ctypes, "CDLL", side_effect=AssertionError("unverified ABI6 must not load")):
                    with self.assertRaises(RuntimeError):
                        self.K.load_basic_convolution_kernel(destination)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
