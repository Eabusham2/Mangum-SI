"""NEW stdlib-only plain Basic format checks, never neural/runtime acceptance.

No Torch, models, Worker, resource probing, training, compiler or kernel build.
The private import namespace avoids executing omni_core's application imports.
"""
from array import array
import ast
from dataclasses import FrozenInstanceError
from fractions import Fraction
import importlib
import itertools
from pathlib import Path
import struct
import sys
import types
import unittest


PACKAGE = "_omni_basic_ternary_data_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
before = set(sys.modules)
L = importlib.import_module(PACKAGE + ".basic_ternary_layout")
C = importlib.import_module(PACKAGE + ".basic_ternary_codec")
new_imports = set(sys.modules) - before


def codes(values, *, chunks=7):
    return b"".join(C.iter_pack_trits(iter(values), len(values), chunk_bytes=chunks))


def scales(spec, values=None):
    return b"".join(C.iter_pack_scales(iter([1.] * spec.groups if values is None else values), spec.groups, chunk_bytes=3))


class BasicTernaryCodecCases(unittest.TestCase):
    def test_definition_time_layout_metadata_stays_stdlib_only_and_rejects_changed_code(self):
        proof = importlib.import_module(PACKAGE + ".exact_prefix_reuse")
        self.assertTrue(proof.canonical_pure_function(L.group_bit_span))
        self.assertIsNotNone(proof.native_pure_helper_codes(vars(L)))
        self.assertFalse(any(name == "torch" or name.startswith("torch.")
            or name == PACKAGE + ".model" for name in sys.modules))
        original = L.group_bit_span.__code__
        try:
            L.group_bit_span.__code__ = original.replace()
            self.assertFalse(proof.canonical_pure_function(L.group_bit_span))
            self.assertIsNone(proof.native_pure_helper_codes(vars(L)))
        finally: L.group_bit_span.__code__ = original
        self.assertTrue(proof.canonical_pure_function(L.group_bit_span))

    def test_definition_time_codec_metadata_stays_stdlib_only_and_rejects_changed_code(self):
        proof = importlib.import_module(PACKAGE + ".exact_prefix_reuse")
        self.assertTrue(proof.canonical_pure_function(C._valid_scale_bits))
        self.assertIsNotNone(proof.native_pure_helper_codes(vars(C)))
        self.assertFalse(any(name == "torch" or name.startswith("torch.")
            or name == PACKAGE + ".model" for name in sys.modules))
        original = C._valid_scale_bits.__code__
        try:
            C._valid_scale_bits.__code__ = original.replace()
            self.assertFalse(proof.canonical_pure_function(C._valid_scale_bits))
            self.assertIsNone(proof.native_pure_helper_codes(vars(C)))
        finally: C._valid_scale_bits.__code__ = original
        self.assertTrue(proof.canonical_pure_function(C._valid_scale_bits))

    def test_actual_router_zero_birth_expressions_use_values_then_exact_count(self):
        # Execute ONLY the two actual codec-call expressions, never the
        # router module/imports, owner constructor, Source or neural runtime.
        path=Path(__file__).resolve().parents[2]/"engine"/"omni_core"/"basic_router_batch.py"
        tree=ast.parse(path.read_text())
        birth=next(node for node in tree.body if isinstance(node,ast.ClassDef)and node.name=="BasicRouterBlockBirth")
        fill=next(node for node in birth.body if isinstance(node,ast.FunctionDef)and node.name=="fill")
        calls={node.func.id:node for node in ast.walk(fill)if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name)and node.func.id in {"iter_pack_trits","iter_pack_shared_scale"}}
        self.assertEqual(set(calls),{"iter_pack_trits","iter_pack_shared_scale"})
        for layout in(L.BasicOwnerLayout(3,5,False),L.BasicOwnerLayout(64,64,False)):
            spec=layout.weights
            scope={"iter_pack_trits":C.iter_pack_trits,"iter_pack_shared_scale":C.iter_pack_shared_scale,
                "repeat":itertools.repeat,"spec":spec,"__builtins__":{}}
            packed={name:b"".join(eval(compile(ast.Expression(call),str(path),"eval"),scope))for name,call in calls.items()}
            codes_,scales_=packed["iter_pack_trits"],packed["iter_pack_shared_scale"]
            self.assertEqual((len(codes_),len(scales_)),(spec.code_bytes,spec.scale_bytes))
            C.validate_plain_streams(spec,codes_,scales_)
            self.assertEqual(list(C.iter_unpack_trits(spec,codes_)),[0]*spec.count)
            self.assertEqual(scales_,struct.pack("<e",1.)*spec.groups)
        self.assertFalse(any(name=="torch"or name.startswith("torch.")or name=="omni_core"for name in sys.modules))

    def test_shared_scale_keeps_original_bits_chunks_and_refusals(self):
        for value in (2**-24, 2**-14, .1234130859375, 1, 65504):
            for groups, chunk in ((0, 1), (1, 2), (127, 128), (128, 2), (129, 5), (129, 128), (32771, 65536)):
                with self.subTest(value=value, groups=groups, chunk=chunk):
                    reference = list(C.iter_pack_scales(itertools.repeat(value, groups), groups, chunk_bytes=chunk))
                    self.assertEqual(list(C.iter_pack_shared_scale(value, groups, chunk_bytes=chunk)), reference)
        for value in (True, -0.0, 2**-40, 65520, 1 << 1025, float("inf"), float("nan")):
            with self.assertRaises(L.BasicTernaryError) as original:
                next(C.iter_pack_scales(itertools.repeat(value, 128), 128))
            with self.assertRaises(L.BasicTernaryError) as actual:
                next(C.iter_pack_shared_scale(value, 128))
            self.assertEqual(str(actual.exception), str(original.exception))
            self.assertIs(type(actual.exception.__cause__), type(original.exception.__cause__))

    def test_shared_scale_restores_literal_suffix_if_observed_after_first_chunk(self):
        value, groups, chunk = .1234130859375, 130, 128
        expected = list(C.iter_pack_scales(itertools.repeat(value, groups), groups, chunk_bytes=chunk))
        stream = C.iter_pack_shared_scale(value, groups, chunk_bytes=chunk)
        chunks = [next(stream)]
        observed = []
        prior = sys.getprofile()
        def record(frame, event, _value):
            if event == "call" and frame.f_code is C._valid_scale_bits.__code__:
                observed.append(frame.f_locals["value"])
        try:
            sys.setprofile(record)
            chunks.extend(stream)
        finally:
            sys.setprofile(prior)
        self.assertEqual(chunks, expected)
        self.assertEqual(observed, [int.from_bytes(struct.pack("<e", value), "little")] * 66)

    def test_exact_information_and_encoded_rates_include_scales_and_final_alignment(self):
        self.assertEqual((3 ** 128 - 1).bit_length(), 203)
        one, eight = L.BasicTernarySpec(128), L.BasicTernarySpec(1024)
        self.assertEqual((one.code_bits, one.code_bytes, one.scale_bytes, one.payload_bytes), (203, 26, 2, 28))
        self.assertEqual((eight.code_bits, eight.code_bytes, eight.scale_bytes, eight.payload_bytes), (1624, 203, 16, 219))
        self.assertEqual(Fraction(eight.payload_bytes * 8, eight.count), Fraction(219, 128))
        self.assertEqual(Fraction(one.payload_bytes * 8, one.count), Fraction(7, 4))
        self.assertNotEqual(eight.payload_bytes, 8 * one.payload_bytes)  # No group byte padding.
        self.assertEqual(L.BasicTernarySpec(129).payload_bytes, 26 + 4)

    def test_scalar_empty_and_absent_bias_are_explicit_data_semantics(self):
        empty, scalar = L.BasicTernarySpec(0), L.BasicTernarySpec(1)
        self.assertEqual((empty.code_bits, empty.groups, empty.payload_bytes), (0, 0, 0))
        self.assertEqual(list(C.iter_pack_trits((), 0)), [])
        self.assertEqual(list(C.iter_pack_scales((), 0)), [])
        C.validate_plain_streams(empty, b"", b"")
        self.assertEqual(list(C.iter_unpack_trits(empty, b"")), [])
        self.assertEqual(C.decode_into(empty, b"", bytearray()), 0)
        with self.assertRaises(L.BasicTernaryError): L.group_bit_span(empty, 0)
        self.assertEqual((scalar.code_bits, scalar.payload_bytes), (2, 3))
        self.assertIsNone(L.basic_owner_layout(1, 1).bias_stream)
        biased = L.basic_owner_layout(1, 1, bias=True)
        self.assertEqual((biased.logical_parameters, biased.payload_bytes), (2, 6))
        for rows, columns in ((0, 1), (1, 0), (-1, 4)):
            with self.assertRaises(L.BasicTernaryError): L.basic_owner_layout(rows, columns)

    def test_closed_versioned_records_refuse_old_formats_strength_and_boolean_metadata(self):
        spec = L.BasicTernarySpec(257)
        self.assertEqual(L.BasicTernarySpec.from_record(spec.record()), spec)
        with self.assertRaises(FrozenInstanceError): spec.count = 4
        for record in ({**spec.record(), "version": True}, {**spec.record(), "format": "omni-ultra-connections"},
                {**spec.record(), "strengths": b""}, {**spec.record(), "resistance": b""}, {**spec.record(), "count": False}):
            with self.assertRaises(L.BasicTernaryError): L.BasicTernarySpec.from_record(record)
        self.assertFalse(any(name == "torch" or name.startswith("torch.") or name.startswith(PACKAGE + ".model") for name in new_imports))

    def test_huge_shape_arithmetic_never_allocates_the_declared_matrix(self):
        large = L.basic_owner_layout(1 << 20, 1 << 20)
        self.assertEqual(large.weights.count, 1 << 40)
        span = L.group_bit_span(large.weights, large.weights.groups - 1)
        self.assertLessEqual(span.byte_count, 27)
        self.assertLess(span.byte_start, large.weights.code_bytes)
        for arguments in ((1 << 30, 1 << 30), (L.MAX_SAFE_INTEGER, 1), (True, 4), (4., 4)):
            with self.assertRaises(L.BasicTernaryError): L.basic_owner_layout(*arguments)
        with self.assertRaises(L.BasicTernaryError): L.basic_owner_layout(2, 2, bias=1)
        with self.assertRaises(L.BasicTernaryError): list(C.iter_pack_trits((), 1 << 40))

    def test_small_alphabets_and_full_group_extremes_roundtrip_losslessly(self):
        for count in range(1, 7):
            spec = L.BasicTernarySpec(count)
            for values in itertools.product((-1, 0, 1), repeat=count):
                packed = codes(values)
                C.validate_plain_streams(spec, packed, scales(spec))
                self.assertEqual(tuple(C.iter_unpack_trits(spec, packed)), values)
        spec = L.BasicTernarySpec(128)
        for level in (-1, 0, 1):
            packed = codes([level] * 128)
            self.assertEqual(int.from_bytes(packed, "little"), (level + 1) * (3 ** 128 - 1) // 2)
            self.assertEqual(list(C.iter_unpack_trits(spec, packed)), [level] * 128)

    def test_streaming_partial_groups_have_bounded_chunks_and_canonical_padding(self):
        count = 1025
        values = [index % 3 - 1 for index in range(count)]
        spec = L.BasicTernarySpec(count)
        chunks = list(C.iter_pack_trits(iter(values), count, chunk_bytes=5))
        self.assertTrue(all(0 < len(chunk) <= 5 for chunk in chunks))
        packed = b"".join(chunks)
        self.assertEqual(len(packed), spec.code_bytes)
        self.assertEqual(packed[-1] >> (spec.code_bits % 8), 0)
        C.validate_plain_streams(spec, packed, scales(spec))
        self.assertEqual(list(C.iter_unpack_trits(spec, packed)), values)
        tiny_chunks = list(C.iter_pack_trits(iter(values), count, chunk_bytes=1))
        self.assertTrue(all(len(chunk) == 1 for chunk in tiny_chunks))
        self.assertEqual(b"".join(tiny_chunks), packed)

    def test_cross_row_reads_decode_only_into_exact_caller_owned_buffers(self):
        layout = L.basic_owner_layout(7, 73, bias=True)
        values = [((index * 17) % 3) - 1 for index in range(layout.weights.count)]
        packed = codes(values)
        C.validate_plain_streams(layout.weights, packed, scales(layout.weights))
        for row in range(layout.rows):
            output = array("b", [0]) * layout.columns
            count = C.decode_rows_into(layout, packed, output, row_start=row)
            self.assertEqual(count, layout.columns)
            self.assertEqual(list(output), values[row * 73:(row + 1) * 73])
        output = bytearray(2 * 73)
        C.decode_rows_into(layout, packed, output, row_start=2, row_count=2)
        self.assertEqual(list(memoryview(output).cast("b")), values[146:292])
        self.assertEqual(list(C.iter_unpack_trits(layout.weights, packed, start=125, count=9)), values[125:134])
        for kwargs in ({"row_start": 7}, {"row_start": -1}, {"row_count": True}, {"row_count": 8}):
            with self.assertRaises(L.BasicTernaryError): C.decode_rows_into(layout, packed, bytearray(73), **kwargs)
        with self.assertRaises(L.BasicTernaryError): C.decode_into(layout.weights, packed, bytes(4), count=4)
        with self.assertRaises(L.BasicTernaryError): C.decode_into(layout.weights, packed, bytearray(3), count=4)

    def test_all_eight_bit_offsets_and_partial_tail_preserve_adjacent_group_bits(self):
        spec = L.BasicTernarySpec(8 * 128 + 7)
        original = [index % 3 - 1 for index in range(spec.count)]
        initial = codes(original)
        self.assertEqual({L.group_bit_span(spec, group).bit_shift for group in range(8)}, set(range(8)))
        packed, expected = bytearray(initial), list(original)
        for group in range(spec.groups):
            span = L.group_bit_span(spec, group)
            before = bytes(packed)
            values = [1 if group % 2 else -1] * span.trits
            window = memoryview(packed)[span.byte_start:span.byte_start + span.byte_count]
            changed = C.replace_group_window(spec, group, window, values)
            old_bits, new_bits = int.from_bytes(window, "little"), int.from_bytes(changed, "little")
            changed_mask = ((1 << span.rank_bits) - 1) << span.bit_shift
            self.assertEqual((old_bits ^ new_bits) & ~changed_mask, 0)
            packed[span.byte_start:span.byte_start + span.byte_count] = changed
            self.assertEqual(packed[:span.byte_start], before[:span.byte_start])
            self.assertEqual(packed[span.byte_start + span.byte_count:], before[span.byte_start + span.byte_count:])
            expected[span.logical_start:span.logical_start + span.trits] = values
            C.validate_plain_streams(spec, packed, scales(spec))
            self.assertEqual(list(C.iter_unpack_trits(spec, packed)), expected)

    def test_corrupt_full_and_partial_ranks_are_refused_even_when_binary_width_fits(self):
        for count in (1, 2, 7, 127, 128):
            spec = L.BasicTernarySpec(count)
            invalid = (3 ** count).to_bytes(spec.code_bytes, "little")
            self.assertLess(3 ** count, 1 << spec.code_bits)
            with self.assertRaisesRegex(L.BasicTernaryError, "rank"):
                C.validate_plain_streams(spec, invalid, scales(spec))
            with self.assertRaisesRegex(L.BasicTernaryError, "rank"):
                list(C.iter_unpack_trits(spec, invalid))

    def test_nonzero_final_padding_and_wrong_stream_extents_are_never_normalized(self):
        spec = L.BasicTernarySpec(129)
        packed, scale_bytes = codes([0] * spec.count), scales(spec)
        bad = packed[:-1] + bytes((packed[-1] | 128,))
        with self.assertRaisesRegex(L.BasicTernaryError, "padding"): C.validate_plain_streams(spec, bad, scale_bytes)
        for payload in (packed[:-1], packed + b"\0"):
            with self.assertRaisesRegex(L.BasicTernaryError, "extent"): C.validate_plain_streams(spec, payload, scale_bytes)
        for payload in (scale_bytes[:-1], scale_bytes + b"\0"):
            with self.assertRaisesRegex(L.BasicTernaryError, "extent"): C.validate_plain_streams(spec, packed, payload)

    def test_scales_are_exact_positive_finite_binary16_not_per_contact_states(self):
        spec = L.BasicTernarySpec(8 * 128)
        values = (2 ** -24, 2 ** -14, .25, 1., 1.5, 3., 32., 65504.)
        packed = b"".join(C.iter_pack_scales(iter(values), spec.groups, chunk_bytes=1))
        self.assertEqual(packed, b"".join(struct.pack("<e", value) for value in values))
        C.validate_plain_streams(spec, codes([0] * spec.count), packed)
        one = L.BasicTernarySpec(1)
        for bits in (0, 0x8000, 0xbc00, 0x7c00, 0xfc00, 0x7c01, 0x7fff):
            with self.assertRaisesRegex(L.BasicTernaryError, "scale"):
                C.validate_plain_streams(one, b"\1", bits.to_bytes(2, "little"))
        for value in (0, -1, True, float("nan"), float("inf"), 1e-100, 1e100, 10 ** 1000):
            with self.assertRaises(L.BasicTernaryError): list(C.iter_pack_scales((value,), 1))

    def test_iterators_exact_counts_windows_and_byte_buffer_types_are_strict(self):
        for values, count in (((0,), 0), ((), 1), ((0, 1), 1), ((True,), 1), ((0.,), 1), ((2,), 1)):
            with self.assertRaises(L.BasicTernaryError): list(C.iter_pack_trits(values, count))
        for values, count in (((1.,), 0), ((), 1), ((1., 2.), 1)):
            with self.assertRaises(L.BasicTernaryError): list(C.iter_pack_scales(values, count))
        spec = L.BasicTernarySpec(5)
        packed = codes([-1, 0, 1, 0, -1])
        for kwargs in ({"start": -1}, {"start": True}, {"start": 6}, {"start": 4, "count": 2}, {"count": False}):
            with self.assertRaises(L.BasicTernaryError): list(C.iter_unpack_trits(spec, packed, **kwargs))
        with self.assertRaises(L.BasicTernaryError): list(C.iter_unpack_trits(spec, memoryview(bytearray(4))[::2]))
        with self.assertRaises(L.BasicTernaryError): list(C.iter_unpack_trits(spec, array("I", [1])))
        for size in (0, -1, True, 65537):
            with self.assertRaises(L.BasicTernaryError): list(C.iter_pack_trits((0,), 1, chunk_bytes=size))

    def test_window_replacement_checks_original_rank_extent_and_new_count(self):
        spec = L.BasicTernarySpec(129)
        packed = codes([0] * spec.count)
        span = L.group_bit_span(spec, 1)
        window = packed[span.byte_start:span.byte_start + span.byte_count]
        for value in (window + b"\0", b""):
            with self.assertRaisesRegex(L.BasicTernaryError, "extent"):
                C.replace_group_window(spec, 1, value, (0,))
        for values in ((), (0, 1), (False,)):
            with self.assertRaises(L.BasicTernaryError): C.replace_group_window(spec, 1, window, values)
        bad = window[:-1] + bytes((window[-1] | 128,))
        with self.assertRaisesRegex(L.BasicTernaryError, "padding"):
            C.replace_group_window(spec, 1, bad, (0,))
        with self.assertRaises(L.BasicTernaryError): C.replace_group_window(spec, 2, window, (0,))

    def test_source_output_view_alias_and_unsafe_scale_bytes_refuse_before_effects(self):
        spec = L.BasicTernarySpec(1024)
        values = [index % 3 - 1 for index in range(spec.count)]
        packed = codes(values)
        backing = bytearray([0xa5]) * spec.count
        backing[:len(packed)] = packed
        original = bytes(backing)
        for source, output in (
                (memoryview(backing)[:spec.code_bytes], backing),
                (memoryview(backing)[:spec.code_bytes], memoryview(backing)),
                (memoryview(backing)[:spec.code_bytes].toreadonly(), memoryview(memoryview(backing)).cast("b"))):
            with self.assertRaisesRegex(L.BasicTernaryError, "aliases.*source.*disjoint"):
                C.decode_into(spec, source, output)
            self.assertEqual(bytes(backing), original)
            self.assertEqual(bytes(source), packed)
        disjoint = array("b", [0]) * spec.count
        C.decode_into(spec, memoryview(backing)[:spec.code_bytes], disjoint)
        self.assertEqual(list(disjoint), values)
        self.assertEqual(bytes(backing), original)

        class NotIterated:
            def __iter__(self):
                raise AssertionError("unsafe scale byte count must refuse BEFORE input iteration")
        with self.assertRaisesRegex(L.BasicTernaryError, "scale byte count"):
            next(C.iter_pack_scales(NotIterated(), L.MAX_SAFE_INTEGER // L.SCALE_BYTES + 1))


if __name__ == "__main__":
    unittest.main()
