"""Exact Ultra26 byte/arithmetic fixtures; stdlib only, no brains or training."""

from __future__ import annotations

import copy
import importlib
from itertools import repeat
from pathlib import Path
import random
import struct
import sys
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_owned_ultra_connection_codec"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "engine/omni_core")]
    sys.modules[PACKAGE] = package
C = importlib.import_module(PACKAGE + ".ultra_connections")


def manual_stream(rows, columns, values, bits, padding=0):
    """Independent whole-row integer oracle, never used by codec computation."""
    stride = (columns * bits + 7) // 8
    result = bytearray()
    for row in range(rows):
        code = int.from_bytes(bytes([padding]) * stride, "little")
        for column in range(columns):
            shift = column * bits
            code = (code & ~(((1 << bits) - 1) << shift)) | (values[row * columns + column] << shift)
        result.extend(code.to_bytes(stride, "little"))
    return bytes(result)


def matrix(rows=3, columns=11):
    count = rows * columns
    signs = [(index % 3) - 1 for index in range(count)]
    strengths = [(index % 26) + 1 for index in range(count)]
    resistance = [index % 16 for index in range(count)]
    return C.UltraConnectionMatrix.from_values(rows, columns, signs, strengths, resistance)


class UltraConnectionEncodingCases(unittest.TestCase):
    def test_native_sources_keep_ultra_abi_separate_from_ordinary_entrypoints(self):
        # Source/ABI contract only. This does not claim a compiled or executed
        # native backend; numerical execution here uses the stdlib reference.
        kernels = ROOT / "engine/omni_core/kernels"
        source = (kernels / "ultra_weighted_ternary.cpp").read_text()
        metal = (kernels / "ultra_weighted_ternary.metal").read_text()
        self.assertIn("omni_ultra_packed_kernel_abi() { return 2; }", source)
        self.assertNotIn("omni_packed_kernel_abi()", source)
        for name in ("omni_ultra26_validate", "omni_ultra26_forward_i8", "omni_ultra26_forward_f32",
                     "omni_ultra26_forward_f64", "omni_ultra26_input_gradient_f32", "omni_ultra26_input_gradient_f64"):
            self.assertIn(name, source)
        for name in ("ultra26_forward_i8", "ultra26_forward_f32", "ultra26_input_gradient_f32"):
            self.assertIn("kernel void " + name, metal)
        self.assertIn("omni_packed_kernel_abi() { return 1; }", (kernels / "weighted_ternary.cpp").read_text())

    def test_all_26_strength_levels_round_trip_with_all_signs_and_resistances(self):
        for sign in (-1, 0, 1):
            value = C.UltraConnectionMatrix.from_values(16, 26,
                [sign] * (16 * 26), list(range(1, 27)) * 16,
                (level for level in range(16) for _column in range(26)))
            for row in range(16):
                for column in range(26):
                    contact = value.contact(row, column)
                    self.assertEqual((contact.sign, contact.strength, contact.resistance), (sign, column + 1, row))
            self.assertEqual(value.decode_tile(0, 1, 0, 26)[0], tuple(sign * level for level in range(1, 27)))

    def test_packing_matches_independent_oracle_across_each_byte_and_row_boundary(self):
        for columns in range(1, 50):
            value = matrix(4, columns)
            count = 4 * columns
            self.assertEqual(value.signs, manual_stream(4, columns,
                [index % 3 for index in range(count)], 2, 0x55))
            self.assertEqual(value.strengths, manual_stream(4, columns,
                [index % 26 for index in range(count)], 5))
            self.assertEqual(value.resistance, manual_stream(4, columns,
                [index % 16 for index in range(count)], 4))
            self.assertEqual(value.row_strides, tuple((columns * bits + 7) // 8 for bits in (2, 5, 4)))

    def test_existing_1_through_16_magnitudes_are_exact_not_rescaled(self):
        old_magnitudes = list(range(1, 17))
        value = C.UltraConnectionMatrix.from_values(2, 16, [-1] * 16 + [1] * 16, old_magnitudes * 2)
        self.assertEqual(value.decode_tile(0, 2, 0, 16),
            (tuple(-level for level in old_magnitudes), tuple(old_magnitudes)))

    def test_exact_storage_accounting_excludes_python_metadata_allowance(self):
        value = matrix(3, 11).with_parallel_contact(0, 2, sign=1, strength=26)
        accounting = value.accounting()
        self.assertEqual(accounting["learnedContactBits"], 34 * 11)
        expected = 3 * (3 + 7 + 6) + 24 + 1 + 1 + 1
        self.assertEqual(value.packed_authoritative_bytes, expected)
        self.assertEqual(accounting["rowPaddingBits"], (expected - 24) * 8 - 34 * 11)
        self.assertEqual(accounting["parallelEndpointBytes"], 24)
        self.assertGreater(accounting["metadataAllowanceBytes"], 0)
        self.assertNotEqual(value.packed_authoritative_bytes, expected + value.metadata_allowance_bytes)

    def test_reserved_strength_codes_26_through_31_rejected_at_byte_crossings(self):
        for code in range(26, 32):
            for column in range(8):
                value = matrix(2, 8)
                codes = [(index % 26) for index in range(16)]
                codes[8 + column] = code
                corrupt = value.snapshot()
                corrupt["strengths"] = manual_stream(2, 8, codes, 5)
                with self.assertRaisesRegex(C.UltraConnectionError, "strength.*reserved"):
                    C.UltraConnectionMatrix.from_snapshot(corrupt)

    def test_reserved_sign_3_rejected_in_each_lane(self):
        for row in range(2):
            for column in range(7):
                value = matrix(2, 7)
                codes = [index % 3 for index in range(14)]
                codes[row * 7 + column] = 3
                with self.assertRaisesRegex(C.UltraConnectionError, "sign.*reserved"):
                    C.UltraConnectionMatrix(2, 7, manual_stream(2, 7, codes, 2, 0x55),
                        value.strengths, value.resistance)

    def test_noncanonical_padding_rejected_for_each_stream_and_row(self):
        for columns in (1, 2, 3, 5, 7, 9):
            value = matrix(2, columns)
            for name, bits in (("signs", 2), ("strengths", 5), ("resistance", 4)):
                used = columns * bits % 8
                if not used:
                    continue
                stride = (columns * bits + 7) // 8
                for row in range(2):
                    snapshot = value.snapshot()
                    corrupt = bytearray(snapshot[name])
                    corrupt[(row + 1) * stride - 1] ^= 1 << used
                    snapshot[name] = bytes(corrupt)
                    with self.assertRaisesRegex(C.UltraConnectionError, "padding"):
                        C.UltraConnectionMatrix.from_snapshot(snapshot)

    def test_exact_byte_lengths_and_immutable_bytes_required(self):
        value = matrix()
        for name in ("signs", "strengths", "resistance"):
            for bad in (getattr(value, name) + b"\x00", getattr(value, name)[:-1], bytearray(getattr(value, name))):
                snapshot = value.snapshot()
                snapshot[name] = bad
                with self.assertRaises(C.UltraConnectionError):
                    C.UltraConnectionMatrix.from_snapshot(snapshot)

    def test_rejects_bad_dimensions_values_and_flattened_lengths(self):
        for rows, columns in ((True, 1), (-1, 2), (1, False), (1.0, 2), (1, 1 << 63)):
            with self.assertRaises(C.UltraConnectionError):
                C.UltraConnectionMatrix.from_values(rows, columns, [])
        for signs, strength, resistance in (([2], [1], [0]), ([True], [1], [0]),
                ([1], [0], [0]), ([1], [27], [0]), ([1], [True], [0]),
                ([1], [1], [-1]), ([1], [1], [16]), ([1], [1], [1.0])):
            with self.assertRaises(C.UltraConnectionError):
                C.UltraConnectionMatrix.from_values(1, 1, signs, strength, resistance)
        for signs, strengths, resistance in (([], None, None), ([0, 0], None, None),
                ([0], [], None), ([0], [1, 1], None), ([0], None, []), ([0], None, [0, 0])):
            with self.assertRaises(C.UltraConnectionError):
                C.UltraConnectionMatrix.from_values(1, 1, signs, strengths, resistance)

    def test_empty_dimensions_remain_unambiguous(self):
        for rows, columns in ((0, 0), (0, 5), (4, 0)):
            value = C.UltraConnectionMatrix.from_values(rows, columns, [])
            self.assertEqual(value.packed_authoritative_bytes, 0)
            self.assertEqual(C.UltraConnectionMatrix.from_snapshot(value.snapshot()), value)
            self.assertEqual(value.forward([[1] * columns]), [[0] * rows])
            self.assertEqual(value.input_gradient([[1] * rows]), [[0] * columns])
            with self.assertRaises(C.UltraConnectionError):
                value.with_parallel_contact(0, 0, sign=1)

    def test_snapshot_is_versioned_strict_and_does_not_copy_authority(self):
        value = matrix().with_parallel_contact(1, 1, sign=-1, strength=26, resistance=15)
        snapshot = value.snapshot()
        self.assertIs(snapshot["signs"], value.signs)
        self.assertEqual(C.UltraConnectionMatrix.from_snapshot(snapshot), value)
        self.assertEqual(C.UltraConnectionMatrix.from_snapshot(snapshot).identity(), value.identity())
        for key, bad in (("format", "ordinary"), ("version", 1), ("version", True),
                ("shape", [3]), ("shape", [True, 11]), ("strengthCodebook", tuple(range(26))),
                ("strengthCodebook", [float(level) for level in range(1, 27)])):
            modified = dict(snapshot, **{key: bad})
            with self.assertRaises(C.UltraConnectionError):
                C.UltraConnectionMatrix.from_snapshot(modified)
        for modified in (dict(snapshot, unknown=True), {key: item for key, item in snapshot.items() if key != "signs"}):
            with self.assertRaises(C.UltraConnectionError):
                C.UltraConnectionMatrix.from_snapshot(modified)

    def test_identity_binds_geometry_values_and_retired_identity_boundary(self):
        value = matrix()
        self.assertNotEqual(value.identity(), value.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=26)]).identity())
        appended_removed = value.with_parallel_contact(0, 0, sign=1).without_parallel_contact(0)
        self.assertNotEqual(value.identity(), appended_removed.identity())
        self.assertEqual(value.forward([[1] * value.columns]), appended_removed.forward([[1] * value.columns]))


class UltraConnectionArithmeticCases(unittest.TestCase):
    def test_integer_forward_and_transpose_match_dense_oracle_for_multiple_tiles(self):
        generator = random.Random(1701)
        rows, columns = 19, 37
        signs = [generator.choice((-1, 0, 1)) for _ in range(rows * columns)]
        strengths = [generator.randint(1, 26) for _ in signs]
        value = C.UltraConnectionMatrix.from_values(rows, columns, signs, strengths)
        dense = [[signs[row * columns + column] * strengths[row * columns + column]
            for column in range(columns)] for row in range(rows)]
        inputs = [[generator.randint(-128, 127) for _ in range(columns)] for _ in range(5)]
        gradients = [[generator.randint(-100, 100) for _ in range(rows)] for _ in range(5)]
        expected = [[sum(input_row[column] * dense[row][column] for column in range(columns))
            for row in range(rows)] for input_row in inputs]
        expected_transpose = [[sum(gradient[row] * dense[row][column] for row in range(rows))
            for column in range(columns)] for gradient in gradients]
        for tile_rows, tile_columns in ((1, 1), (3, 7), (32, 256), (19, 37)):
            self.assertEqual(value.forward(inputs, tile_rows=tile_rows, tile_columns=tile_columns), expected)
            self.assertEqual(value.transpose(gradients, tile_rows=tile_rows, tile_columns=tile_columns), expected_transpose)

    def test_float_forward_and_adjoint_identity_without_quantizing_activity(self):
        value = matrix(5, 13).with_parallel_contact(0, 4, sign=1, strength=26)
        inputs = [[(column - 4.5) / 13 for column in range(13)]]
        gradients = [[(row - 2.5) / 7 for row in range(5)]]
        forward = value.forward(inputs, tile_rows=2, tile_columns=3)[0]
        backward = value.input_gradient(gradients, tile_rows=2, tile_columns=3)[0]
        self.assertAlmostEqual(sum(a * b for a, b in zip(forward, gradients[0])),
            sum(a * b for a, b in zip(inputs[0], backward)), places=11)
        self.assertTrue(any(not result.is_integer() for result in forward))

    def test_integer_reference_does_not_silently_round_large_integer_inputs(self):
        value = C.UltraConnectionMatrix.from_values(1, 1, [1], [26])
        self.assertEqual(value.forward([[2 ** 65 + 1]]), [[(2 ** 65 + 1) * 26]])
        self.assertIsInstance(value.forward([[2 ** 65 + 1]])[0][0], int)

    def test_tiles_are_bounded_and_streamed(self):
        value = matrix(19, 37)
        visited = 0
        for _row, _column, tile in value.iter_weight_tiles(tile_rows=3, tile_columns=7):
            self.assertLessEqual(len(tile), 3)
            self.assertTrue(all(len(row) <= 7 for row in tile))
            visited += sum(len(row) for row in tile)
        self.assertEqual(visited, 19 * 37)
        with self.assertRaisesRegex(C.UltraConnectionError, "bounded"):
            list(value.iter_weight_tiles(tile_rows=257, tile_columns=256))
        for geometry in ((-1, 1, 0, 1), (0, 20, 0, 1), (0, 1, 38, 0), (0, True, 0, 1)):
            with self.assertRaises(C.UltraConnectionError):
                value.decode_tile(*geometry)

    def test_vector_width_and_nonfinite_activity_rejected(self):
        value = matrix(1, 1)
        for inputs in ([[1, 2]], [[]], [[float("nan")]], [[float("inf")]], [[True]], [[1j]], ["a"]):
            with self.assertRaises(C.UltraConnectionError):
                value.forward(inputs)
            with self.assertRaises(C.UltraConnectionError):
                value.input_gradient(inputs)

    def test_infinite_malformed_input_stops_after_one_excess_element(self):
        value = matrix(1, 1)
        consumed = []
        def endless():
            for item in repeat(1):
                consumed.append(item)
                yield item
        with self.assertRaisesRegex(C.UltraConnectionError, "width"):
            value.forward([endless()])
        self.assertEqual(consumed, [1, 1])

    def test_empty_column_geometry_does_not_walk_giant_empty_row_count(self):
        value = C.UltraConnectionMatrix.from_values(1 << 40, 0, [])
        self.assertEqual(value.packed_authoritative_bytes, 0)
        with self.assertRaisesRegex(C.UltraConnectionError, "bounded"):
            value.decode_tile(0, C.MAX_TILE_CONTACTS + 1, 0, 0)

    def test_streaming_samples_and_cancelled_tile_do_not_change_authority(self):
        value = matrix()
        identity = value.identity()
        samples = value.iter_forward(([index] * 11 for index in range(3)))
        self.assertEqual(next(samples), [0, 0, 0])
        self.assertEqual(len(list(samples)), 2)
        with self.assertRaises(InterruptedError):
            value.forward([[1] * 11], tile_columns=3, cancelled=lambda: True)
        with self.assertRaises(InterruptedError):
            value.input_gradient([[1] * 3], cancelled=lambda: True)
        self.assertEqual(value.identity(), identity)


class UltraParallelAndLearningCases(unittest.TestCase):
    def test_batch_append_matches_independent_appends_without_coalescing(self):
        value = matrix().with_parallel_contact(0, 0, sign=1).without_parallel_contact(0)
        contacts = tuple(C.UltraContact(index % 3, index % 11, index % 3 - 1,
            index % 26 + 1, index % 16) for index in range(37))
        expected = value
        for contact in contacts:
            expected = expected.with_parallel_contact(contact.row, contact.column,
                sign=contact.sign, strength=contact.strength, resistance=contact.resistance)
        result = value.with_parallel_contacts(iter(contacts))
        self.assertEqual(result.identity(), expected.identity())
        self.assertEqual([c.contact_id for c in result.parallel.iter_contacts()], list(range(1, 38)))
        self.assertIs(value.with_parallel_contacts(()), value)

    def test_batch_append_rejects_late_bad_records_and_exhausted_identity(self):
        value = matrix()
        identity = value.identity()
        for bad in (C.UltraContact(0, 0, 1, 27), C.UltraContact(0, 0, 1, contact_id=1),
                (0, 0, 1, 1, 0), C.UltraContact(0, 0, True), C.UltraContact(3, 0, 1)):
            with self.assertRaises(C.UltraConnectionError):
                value.with_parallel_contacts((C.UltraContact(0, 0, 1), bad))
            self.assertEqual(value.identity(), identity)
        almost = C.UltraConnectionMatrix(value.rows, value.columns, value.signs, value.strengths,
            value.resistance, C.UltraParallelContacts(next_id=(1 << 64) - 1))
        last = almost.with_parallel_contacts((C.UltraContact(0, 0, 1),))
        self.assertEqual(last.parallel.next_id, 1 << 64)
        with self.assertRaises(C.UltraConnectionError):
            almost.with_parallel_contacts((C.UltraContact(0, 0, 1), C.UltraContact(0, 0, 1)))
        self.assertIs(last.with_parallel_contacts(()), last)

    def test_batch_append_failed_generator_and_limit_publish_nothing(self):
        value = matrix()
        def broken():
            yield C.UltraContact(0, 0, 1)
            raise OSError("fixture interrupted append plan")
        with self.assertRaises(OSError): value.with_parallel_contacts(broken())
        with patch.object(C, "MAX_LOCAL_UPDATES", 1):
            with self.assertRaisesRegex(C.UltraConnectionError, "bounded"):
                value.with_parallel_contacts([C.UltraContact(0, 0, 1)] * 2)
        self.assertEqual(len(value.parallel), 0)

    def test_independent_parallel_contacts_are_not_coalesced_or_reused(self):
        value = C.UltraConnectionMatrix.from_values(1, 2, [1, 0], [26, 1])
        value = value.with_parallel_contact(0, 0, sign=1, strength=26)
        value = value.with_parallel_contact(0, 0, sign=-1, strength=3)
        value = value.with_parallel_contact(0, 1, sign=-1, strength=7)
        self.assertEqual([contact.contact_id for contact in value.parallel.iter_contacts()], [0, 1, 2])
        self.assertEqual(value.forward([[1, 2]]), [[35]])
        self.assertEqual(value.input_gradient([[2]]), [[98, -14]])
        value = value.without_parallel_contact(1).with_parallel_contact(0, 0, sign=1, strength=2)
        self.assertEqual([contact.contact_id for contact in value.parallel.iter_contacts()], [0, 2, 3])
        self.assertEqual(value.parallel.next_id, 4)
        restored = C.UltraConnectionMatrix.from_snapshot(value.snapshot())
        self.assertEqual(list(restored.parallel.iter_contacts()), list(value.parallel.iter_contacts()))
        self.assertEqual(restored.forward([[1, 2]]), [[40]])

    def test_parallel_metadata_and_corruption_rejected(self):
        value = matrix().with_parallel_contact(1, 2, sign=-1, strength=26)
        for bad in (b"\x00", struct.pack("<QQQ", 0, 99, 2), struct.pack("<QQQ", 1, 1, 2)):
            snapshot = copy.deepcopy(value.snapshot())
            snapshot["parallel"]["endpoints"] = bad
            with self.assertRaises(C.UltraConnectionError):
                C.UltraConnectionMatrix.from_snapshot(snapshot)
        for field, bad in (("nextId", False), ("nextId", -1), ("signs", b"\x57"),
                ("strengths", b"\x1a"), ("resistance", b"\x10")):
            snapshot = copy.deepcopy(value.snapshot())
            snapshot["parallel"][field] = bad
            with self.assertRaises(C.UltraConnectionError):
                C.UltraConnectionMatrix.from_snapshot(snapshot)
        snapshot = copy.deepcopy(value.snapshot())
        snapshot["parallel"]["extra"] = 0
        with self.assertRaises(C.UltraConnectionError):
            C.UltraConnectionMatrix.from_snapshot(snapshot)

    def test_duplicate_and_reversed_contact_ids_rejected(self):
        value = matrix().with_parallel_contact(1, 2, sign=-1).with_parallel_contact(1, 2, sign=1)
        for ids in ((0, 0), (1, 0), (0, 2)):
            snapshot = copy.deepcopy(value.snapshot())
            snapshot["parallel"]["endpoints"] = b"".join(struct.pack("<QQQ", identity, 1, 2) for identity in ids)
            with self.assertRaises(C.UltraConnectionError):
                C.UltraConnectionMatrix.from_snapshot(snapshot)

    def test_update_changes_only_requested_contacts_and_bit_lanes(self):
        value = matrix().with_parallel_contact(0, 0, sign=1, strength=4)
        value = value.with_parallel_contact(0, 0, sign=-1, strength=5)
        changed = value.apply_local_updates([C.UltraConnectionUpdate(1, 1, sign=1, strength=26, resistance=15),
            C.UltraConnectionUpdate(0, 0, strength=26, contact_id=1)])
        self.assertEqual(changed.contact(1, 1), C.UltraContact(1, 1, 1, 26, 15))
        self.assertEqual(changed.parallel.contact(0), value.parallel.contact(0))
        self.assertEqual(changed.parallel.contact(1).strength, 26)
        for row in range(3):
            for column in range(11):
                if (row, column) != (1, 1):
                    self.assertEqual(changed.contact(row, column), value.contact(row, column))
        self.assertEqual(changed.parallel.endpoints, value.parallel.endpoints)

    def test_late_invalid_update_is_atomic_and_duplicate_targets_rejected(self):
        value = matrix().with_parallel_contact(0, 0, sign=1)
        identity = value.identity()
        for invalid in (C.UltraConnectionUpdate(0, 1, strength=27),
                C.UltraConnectionUpdate(0, 1, strength=2, contact_id=0),
                C.UltraConnectionUpdate(0, 0, strength=2, contact_id=99),
                C.UltraConnectionUpdate(0, 0), C.UltraConnectionUpdate(99, 0, strength=2),
                C.UltraConnectionUpdate(0, 0, strength=True)):
            with self.assertRaises(C.UltraConnectionError):
                value.apply_local_updates([C.UltraConnectionUpdate(1, 1, strength=26), invalid])
            self.assertEqual(value.identity(), identity)
        with self.assertRaisesRegex(C.UltraConnectionError, "duplicate"):
            value.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=26), C.UltraConnectionUpdate(0, 0, sign=1)])
        self.assertIs(value.apply_local_updates([]), value)

    def test_eligibility_applies_delayed_credit_to_one_independent_contact(self):
        value = C.UltraConnectionMatrix.from_values(1, 2, [1, -1], [2, 5], [2, 0])
        value = value.with_parallel_contact(0, 0, sign=-1, strength=3, resistance=1)
        changed = value.apply_eligibility([C.UltraEligibility(0, 0, 9),
            C.UltraEligibility(0, 0, 6, contact_id=0)], outcome=1)
        self.assertEqual(changed.contact(0, 0).weight, 5)
        self.assertEqual(changed.contact(0, 1), value.contact(0, 1))
        self.assertEqual(changed.parallel.contact(0).weight, 0)
        self.assertEqual(changed.parallel.contact(0).resistance, 1)
        changed = changed.apply_eligibility([C.UltraEligibility(0, 0, 8, contact_id=0)], outcome=1)
        self.assertEqual(changed.parallel.contact(0).weight, 4)
        self.assertEqual(value.parallel.contact(0).weight, -3)

    def test_eligibility_respects_resistance_zero_rate_and_saturation(self):
        value = C.UltraConnectionMatrix.from_values(1, 2, [1, -1], [25, 25], [15, 15])
        eligibility = [C.UltraEligibility(0, 0, 15), C.UltraEligibility(0, 1, -15)]
        self.assertIs(value.apply_eligibility(eligibility, outcome=1), value)
        self.assertIs(value.apply_eligibility(eligibility, outcome=100, learning_rate=0), value)
        changed = value.apply_eligibility(eligibility, outcome=100)
        self.assertEqual(changed.decode_tile(0, 1, 0, 2), ((26, -26),))
        self.assertEqual(changed.contact(0, 0).resistance, 15)

    def test_eligibility_rejects_invalid_or_ambiguous_credit_atomically(self):
        value = matrix().with_parallel_contact(0, 0, sign=1)
        identity = value.identity()
        for entry in (C.UltraEligibility(0, 0, float("nan")), C.UltraEligibility(0, 0, float("inf")),
                C.UltraEligibility(0, 1, 2, contact_id=0), C.UltraEligibility(99, 0, 2)):
            with self.assertRaises(C.UltraConnectionError):
                value.apply_eligibility([C.UltraEligibility(1, 1, 100), entry], outcome=1)
            self.assertEqual(value.identity(), identity)
        with self.assertRaisesRegex(C.UltraConnectionError, "duplicate"):
            value.apply_eligibility([C.UltraEligibility(0, 0, 10), C.UltraEligibility(0, 0, 11)], outcome=1)
        for options in ({"outcome": float("inf")}, {"outcome": 1, "learning_rate": -1}):
            with self.assertRaises(C.UltraConnectionError):
                value.apply_eligibility([], **options)

    def test_update_limit_fails_before_authority_changes(self):
        value = matrix(1, 1)
        previous_limit = C.MAX_LOCAL_UPDATES
        C.MAX_LOCAL_UPDATES = 1
        try:
            with self.assertRaisesRegex(C.UltraConnectionError, "bounded"):
                value.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=2), C.UltraConnectionUpdate(0, 0, strength=3)])
        finally:
            C.MAX_LOCAL_UPDATES = previous_limit
        self.assertEqual(value.contact(0, 0).strength, 1)


if __name__ == "__main__":
    unittest.main()
