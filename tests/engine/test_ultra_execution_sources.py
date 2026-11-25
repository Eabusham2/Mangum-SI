"""CPU closed-protocol source guards; tiny real pages/SQLite, no model ctor."""
import importlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

import torch

from .test_ultra_device_resources import PACKAGE

U = importlib.import_module(PACKAGE + ".ultra_execution_sources")
G = importlib.import_module(PACKAGE + ".generation_cursor")
M = importlib.import_module(PACKAGE + ".model")
P = importlib.import_module(PACKAGE + ".working_attention_paging")
E = importlib.import_module(PACKAGE + ".execution_state_codec")


class SourceCases(unittest.TestCase):
    def cursor(self):
        private = torch.Generator(device="cpu"); private.manual_seed(3)
        return G.NativeGenerationCursor(torch.tensor([[1, 4]]), 1, None, None, [0.], private.get_state(),
            None, 2, 2, 4, {"context_capacity": 8, "max_new_tokens": None}, {})

    def test_explicit_cache_closure_includes_real_tensor_bytes_and_forbids_hidden_fields(self):
        cursor = self.cursor()
        values = [torch.full((1, 2), float(index)) for index in range(8)]
        cursor.cache = M._DecoderInferenceCache(2, ("native",),
            [M._WorkspaceInferenceChunk(*values[:3])], [M._AttentionInferenceCache(*values[3:5])],
            values[5], values[6], values[7])
        leaves = tuple(U.tensor_leaves(cursor))
        self.assertTrue({id(value) for value in values} <= {id(value) for _path, value in leaves})
        before = U.fingerprint(cursor)
        values[2].numpy()[0, 0] += 1
        self.assertNotEqual(U.fingerprint(cursor), before)
        cursor.hidden_model = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "unknown or missing"):
            tuple(U.tensor_leaves(cursor))

    def test_cold_retained_cache_bytes_are_verified_not_only_page_ids(self):
        with tempfile.TemporaryDirectory(prefix="ultra-closed-cold-source-") as directory:
            pager = P.WorkingAttentionPager(Path(directory), resident_budget_bytes=0,
                scratch_budget_bytes=1024 * 1024, device_tile_budget_bytes=4096, page_tokens=2)
            sequence = pager.sequence(torch.arange(8, dtype=torch.float32).reshape(1, 4, 2))
            try:
                self.assertEqual(U.fingerprint(sequence), U.fingerprint(sequence))
                page = pager._pages[sequence.pages[0]]
                self.assertIsNone(page.tensor)
                with page.path.open("r+b") as handle:
                    byte = handle.read(1); handle.seek(0); handle.write(bytes([byte[0] ^ 1]))
                with self.assertRaisesRegex(ValueError, "cold activity page changed"):
                    U.fingerprint(sequence)
            finally: sequence.close(); pager.close()

    def test_typed_recall_payload_mutation_is_detected_at_same_count_and_position(self):
        with tempfile.TemporaryDirectory(prefix="ultra-closed-recall-source-") as directory:
            path = Path(directory) / "recall.sqlite3"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE recalled(position INTEGER PRIMARY KEY,assembly_id TEXT NOT NULL UNIQUE,payload BLOB NOT NULL)")
            connection.executemany("INSERT INTO recalled VALUES(?,?,?)", ((0, "a", b'{"value":1}'), (1, "b", b'{"value":2}')))
            connection.commit()
            recalled = E.SuspendedRecallView(path, 2)
            try:
                before = U.fingerprint(recalled)
                connection.execute("UPDATE recalled SET payload=? WHERE position=1", (b'{"value":3}',)); connection.commit()
                self.assertNotEqual(U.fingerprint(recalled), before)
            finally: recalled.close(); connection.close()

    def test_closed_tree_refuses_cycles_without_a_response_length_node_limit(self):
        cursor = self.cursor()
        self.assertEqual(len(U.fingerprint(cursor)), 64)
        cursor.metadata["cycle"] = cursor.metadata
        with self.assertRaisesRegex(ValueError, "cyclic"): U.fingerprint(cursor)


if __name__ == "__main__": unittest.main()
