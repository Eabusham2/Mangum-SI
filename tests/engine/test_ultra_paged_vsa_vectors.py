"""Real temporary SQLite fixtures for the explicit Ultra vector profile."""
import importlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_paged_vsa_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
P = importlib.import_module(PACKAGE + ".ultra_paged_vsa_vectors")
R = importlib.import_module(PACKAGE + ".ultra_vsa_vectors")
N = importlib.import_module(PACKAGE + ".paged_packed_vectors")
C = importlib.import_module(PACKAGE + ".ultra_connections")


class Cases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-vsa-inert-")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "vectors.sqlite3"
    def store(self, **options): return P.UltraPagedVsaVectors(self.path, 7, seed=17, **options)

    def test_actual_rows_reopen_with_same_bytes_and_exact_companions(self):
        p, r = self.store(), R.UltraPackedTernaryVectors(7, seed=17)
        matrix = C.UltraConnectionMatrix.from_values(1, 7, [1] * 7, [20, 21, 22, 23, 24, 25, 26])
        matrix = matrix.with_parallel_contacts([C.UltraContact(0, 6, 1, 26, 15), C.UltraContact(0, 6, -1, 25, 1)])
        r.set_matrix("a", matrix, updates=9)
        p.import_state(*r.export_state())
        reopened = self.store()
        self.assertEqual(p.row_payload("a"), r.row_payload("a"))
        self.assertEqual(reopened.row_payload("a"), p.row_payload("a"))
        self.assertEqual(reopened.update_count("a"), 9)
        self.assertEqual(reopened.weighted_levels("a").tolist(), [20, 21, 22, 23, 24, 25, 27])
        self.assertEqual(reopened.parameter_accounting(), r.parameter_accounting())
        self.assertEqual(reopened.status()["strengthLevels"], 26)
        r.close()

    def test_cross_profile_open_is_rejected_without_changing_rows(self):
        p = self.store(); p["a"] = torch.ones(7); raw = p.row_payload("a")
        with self.assertRaisesRegex(ValueError, "incompatible"): N.PagedPackedVectors(self.path, 7)
        self.assertEqual(self.store().row_payload("a"), raw)
        native_path = Path(self.temp.name) / "native.sqlite3"
        n = N.PagedPackedVectors(native_path, 7); n["old"] = torch.ones(7)
        with self.assertRaisesRegex(ValueError, "incompatible"): P.UltraPagedVsaVectors(native_path, 7)
        self.assertIn("old", N.PagedPackedVectors(native_path, 7))

    def test_mapping_batch_and_resume_match_resident_deterministically(self):
        p, r = self.store(), R.UltraPackedTernaryVectors(7, seed=17)
        with p.batch() as batch:
            batch.set("a", torch.ones(7)); batch.set("b", -torch.ones(7))
        r["a"] = torch.ones(7); r["b"] = -torch.ones(7)
        for _ in range(10):
            target = torch.tensor([5., 3, 2, -2, -4, 0, 1])
            with p.batch() as batch: batch.adapt("a", target, .4)
            r.adapt("a", target, .4)
        self.assertEqual(p.row_payload("a"), r.row_payload("a"))
        meta, tensors = p.export_state(); restored = R.UltraPackedTernaryVectors.from_state(meta, tensors)
        self.assertEqual(restored.row_payload("a"), r.row_payload("a"))
        self.assertEqual(p.update_count("a"), r.update_count("a"))
        r.close(); restored.close()

    def test_batch_refusal_rolls_back_rows_counters_and_order(self):
        p = self.store(); p["a"] = torch.ones(7); before = p.row_payload("a"), p.current_snapshot()
        with self.assertRaises(N.PagedVectorResourcePause):
            with p.batch(max_rows=1) as batch:
                batch.set("a", -torch.ones(7)); batch.set("b", torch.ones(7))
        self.assertEqual((p.row_payload("a"), p.current_snapshot()), before)
        self.assertNotIn("b", p)

    def test_malformed_row_digest_or_trigger_fails_closed(self):
        p = self.store(); p["a"] = torch.ones(7)
        with sqlite3.connect(self.path) as connection:
            connection.execute("UPDATE paged_vector_rows SET row_sha256='bad' WHERE vector_id='a'")
        with self.assertRaisesRegex(ValueError, "checksum"): p["a"]
        with sqlite3.connect(self.path) as connection:
            connection.execute("DROP TRIGGER ultra_vector_count_insert")
        with self.assertRaisesRegex(ValueError, "trigger"): self.store()


if __name__ == "__main__": unittest.main()
