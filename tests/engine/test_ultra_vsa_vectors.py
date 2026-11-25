"""Tiny actual Ultra VSA rows; no brain creation or training corpus."""
import importlib
from pathlib import Path
import struct
import sys
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_vsa_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
V = importlib.import_module(PACKAGE + ".ultra_vsa_vectors")
C = importlib.import_module(PACKAGE + ".ultra_connections")
R = importlib.import_module(PACKAGE + ".ultra_vsa_row")
ACCELERATION = importlib.import_module(PACKAGE + ".acceleration")
N = importlib.import_module(PACKAGE + ".packed_vsa_vectors")
W = importlib.import_module(PACKAGE + ".weighted_substrate_state")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Cases(unittest.TestCase):
    def test_large_row_decode_retains_exact_payload_and_final_endpoint_refusal(self):
        width, count = 33, 256
        matrix = C.UltraConnectionMatrix.from_values(1, width, [1] * width)
        matrix = matrix.with_parallel_contacts(
            C.UltraContact(0, i % width, i % 3 - 1, i % 26 + 1, i % 16)
            for i in range(count)
        )
        payload = R.matrix_payload(matrix)
        C._slice_runtime.initialize_at_worker_startup()
        with ACCELERATION.acceleration_scope(False), patch.object(R, "_row_scope_set", side_effect=AssertionError(
                "optional endpoint-validation receipt while Off")), patch.object(R, "_score_underlying_reads_are_literal",
                side_effect=AssertionError("optional grouped VSA scoring while Off")):
            literal = R.row_matrix(payload, width)
            original_levels = list(R.iter_weighted_levels(payload, width, _paged_score=R._score_key))
        decoded = R.row_matrix(payload, width)
        self.assertEqual(decoded.snapshot(), literal.snapshot())
        self.assertEqual(R.matrix_payload(decoded), payload)
        self.assertEqual(list(R.iter_weighted_levels(payload, width, _paged_score=R._score_key)), original_levels)

        endpoint_start = R.HEADER_BYTES + len(matrix.signs) + len(matrix.strengths) + len(matrix.resistance)
        outside = bytearray(payload)
        struct.pack_into("<Q", outside, endpoint_start + (count - 1) * 24 + 16, width)
        for mode in (True, False):
            with ACCELERATION.acceleration_scope(mode), self.assertRaisesRegex(C.UltraConnectionError, r"column must be an integer in 0\.\.32"):
                R.row_matrix(bytes(outside), width)

        stop = InterruptedError("custom contact iterator")
        with patch.object(C.UltraParallelContacts, "iter_contacts", side_effect=stop):
            with self.assertRaises(InterruptedError) as caught:
                R.row_matrix(payload, width)
        self.assertIs(caught.exception, stop)

    def test_all26_levels_and_independent_contacts_are_actual_codec_authority(self):
        v = V.UltraPackedTernaryVectors(26)
        matrix = C.UltraConnectionMatrix.from_values(1, 26, [1] * 26, range(1, 27), [15] * 26)
        matrix = matrix.with_parallel_contacts([C.UltraContact(0, 25, 1, 26, 3), C.UltraContact(0, 25, -1, 25, 4)])
        v.set_matrix("row", matrix, updates=15)
        self.assertEqual(v.weighted_levels("row").tolist(), list(range(1, 26)) + [27])
        decoded = R.row_matrix(v.row_payload("row"), 26)
        self.assertEqual(decoded.snapshot(), matrix.snapshot())
        self.assertEqual([entry.contact_id for entry in decoded.parallel.iter_contacts()], [0, 1])
        accounting = v.parameter_accounting()
        self.assertEqual(accounting["learnedBytes"] + accounting["structuralBytes"], accounting["allocatedStateBytes"])
        self.assertEqual(accounting["strengthLevels"], 26)
        self.assertEqual(accounting["repeatedContacts"], 2)
        v.close()

    def test_new_row_signs_and_assembly_view_have_one_authority(self):
        v = V.UltraPackedTernaryVectors(5, seed=71)
        v["a"] = torch.tensor([-1., 0, 1, 0, -1])
        view = N.PackedTernaryVectorView(v); view.link("a")
        self.assertEqual(v.levels("a").tolist(), [-1, 0, 1, 0, -1])
        self.assertTrue(torch.equal(view["a"], v["a"]))
        self.assertEqual(v.update_count("a"), 0)
        with self.assertRaises(ValueError): v.connection_state("a")
        v.close()

    def test_native_and_ultra_formats_reject_each_other(self):
        old, new = N.PackedTernaryVectors(3), V.UltraPackedTernaryVectors(3)
        old["a"] = torch.ones(3); new["a"] = torch.ones(3)
        with self.assertRaises(ValueError): V.UltraPackedTernaryVectors.from_state(*old.export_state())
        with self.assertRaises(ValueError): N.PackedTernaryVectors.from_state(*new.export_state())
        with self.assertRaises(ValueError): R.row_matrix(old.row_payload("a"), 3)
        new.close()

    def test_shard_restore_preserves_bytes_counters_and_next_identity(self):
        v = V.UltraPackedTernaryVectors(7, seed=-23)
        matrix = C.UltraConnectionMatrix.from_values(1, 7, [1] * 7, [26] * 7)
        matrix = matrix.with_parallel_contacts([C.UltraContact(0, 2, -1, 25)])
        matrix = matrix.without_parallel_contact(0)
        v.set_matrix("x", matrix, updates=7)
        metadata, tensors = v.export_state(prefix="v.")
        loaded = V.UltraPackedTernaryVectors.from_state(metadata, tensors, prefix="v.")
        self.assertEqual(v.row_payload("x"), loaded.row_payload("x"))
        self.assertEqual(loaded.update_count("x"), 7)
        self.assertEqual(loaded.matrix("x").parallel.next_id, 1)
        v.close(); loaded.close()

    def test_seeded_adaptation_resumes_and_leaves_global_rng_unchanged(self):
        v = V.UltraPackedTernaryVectors(5, seed=9); v["x"] = torch.ones(5)
        metadata, tensors = v.export_state(); restored = V.UltraPackedTernaryVectors.from_state(metadata, tensors)
        rng = torch.random.get_rng_state().clone()
        for _ in range(20):
            a = v.adapt("x", torch.tensor([4., 1, -2, 0, 1]), 0.4)
            b = restored.adapt("x", torch.tensor([4., 1, -2, 0, 1]), 0.4)
            self.assertTrue(torch.equal(a, b)); self.assertEqual(v.row_payload("x"), restored.row_payload("x"))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        v.close(); restored.close()

    def test_strict_padding_reserved_strength_and_checksum(self):
        matrix = C.UltraConnectionMatrix.from_values(1, 3, [1] * 3, [26] * 3)
        payload = bytearray(R.matrix_payload(matrix)); payload[R.HEADER_BYTES + len(matrix.signs)] |= 31
        with self.assertRaises(ValueError): R.row_matrix(bytes(payload), 3)
        v = V.UltraPackedTernaryVectors(3); v["a"] = torch.ones(3)
        metadata, tensors = v.export_state(); tensors["payload_bytes"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "checksum"): V.UltraPackedTernaryVectors.from_state(metadata, tensors)
        v.close()

    def test_explicit_graph_companions_exhaust26_and_keep_default_native_bytes(self):
        values = list(range(1, 27))
        raw = W.pack_strengths(values, strength_levels=26)
        self.assertEqual(len(raw), (26 * 5 + 7) // 8)
        self.assertEqual([W.strength_at(raw, i, strength_levels=26) for i in range(26)], values)
        self.assertEqual(W.pack_strengths(range(1, 17)), bytes(range(0x10, 256, 0x22)))
        record = {"effective_weight": -1, "connection_strength": 26}
        with self.assertRaises(ValueError): W.synapse_contribution(record)
        self.assertEqual(W.synapse_contribution(record, strength_levels=26), -26)
        with self.assertRaises(ValueError): W.validate_strengths(b"\x1f", 1, strength_levels=26)

    def test_resource_refusal_and_reentry_preserve_prior_row(self):
        held, serial, probe, deny = {}, [0], [None], [False]
        def reserve(size, purpose):
            if probe[0]: probe[0]()
            if deny[0] and "authoritative" in purpose: raise RuntimeError("refused")
            serial[0] += 1; held[serial[0]] = size; return serial[0]
        def release(token): del held[token]
        v = V.UltraPackedTernaryVectors(3, resources=T.ResourceHooks(reserve, release)); v["x"] = torch.ones(3)
        old = v.row_payload("x"); deny[0] = True
        with self.assertRaisesRegex(RuntimeError, "refused"): v["x"] = -torch.ones(3)
        self.assertEqual(v.row_payload("x"), old)
        deny[0] = False; probe[0] = lambda: v.__setitem__("b", torch.ones(3))
        with self.assertRaisesRegex(RuntimeError, "reentered"): v["x"] = -torch.ones(3)
        probe[0] = None; v.close(); self.assertEqual(held, {})


if __name__ == "__main__": unittest.main()
