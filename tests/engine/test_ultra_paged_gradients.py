"""Actual tiny CPU derivative tensors and disk/pressure fixtures, never a brain."""
from __future__ import annotations
import gc
import importlib
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_gradient_contract"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
G = importlib.import_module(PACKAGE + ".ultra_paged_gradients")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Ledger:
    def __init__(self): self.held, self.serial, self.deny, self.fail_release, self.probe, self.fail_token = {}, 0, None, None, None, None
    def reserve(self, size, purpose):
        if self.probe: self.probe(purpose)
        if self.deny and self.deny in purpose: self.deny = None; raise RuntimeError("fixture RAM refusal")
        token = self.serial; self.serial += 1; self.held[token] = (size, purpose); return token
    def release(self, token):
        if token not in self.held: raise AssertionError("double release")
        if token == self.fail_token:
            self.fail_token = None; raise RuntimeError("exact fixture pin-release refusal")
        if self.fail_release and self.fail_release in self.held[token][1]:
            self.fail_release = None; raise RuntimeError("fixture failure-atomic release refusal")
        del self.held[token]
    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


class GradientCases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-derivative-inert-"); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve(); self.ledger = Ledger()
        self.pool = P.UltraPagePool(self.root / "pages", "brain:fixture", page_bytes=64, cache_bytes=128,
            resources=self.ledger.hooks(), batch_pages=8)
        self.grids = []; self.addCleanup(self.cleanup)
    def cleanup(self):
        gc.collect(); self.pool.retry_cleanup()
        for grid in self.grids: grid.close()
        self.pool.close(); self.assertEqual(self.ledger.held, {})
    def grid(self, rows=4, columns=19):
        grid = G.UltraPagedGradientGrid(self.pool, rows, columns); self.grids.append(grid); return grid

    def test_huge_zero_initialization_stays_sparse_and_tiny_cpu_reads_are_actual_tensors(self):
        grid = self.grid(10 ** 6, 10 ** 6)
        self.assertEqual(grid.stored_pages, 0); self.assertEqual(self.pool.disk_bytes, 0)
        tile = grid.read_tile(999999, 1, 999999, 1)
        self.assertIsInstance(tile, torch.Tensor); self.assertEqual(tile.dtype, torch.float64)
        self.assertEqual(tile.device.type, "cpu"); self.assertEqual(tile.tolist(), [[0.0]])
        self.assertFalse(grid.inventory()["floatMasterWeights"])

    def test_ordered_repeated_overlapping_tiles_match_resident_float64_bitwise(self):
        grid, reference = self.grid(), torch.zeros((4, 19), dtype=torch.float64)
        tiles = [(0, 0, torch.arange(38, dtype=torch.float32).reshape(2, 19) / 7),
                 (1, 3, torch.full((3, 13), 0.1, dtype=torch.float64)),
                 (0, 0, torch.full((4, 19), -1e-5, dtype=torch.float64))]
        for row, col, values in tiles: reference[row:row + values.shape[0], col:col + values.shape[1]].add_(values.double())
        grid.add_tiles(iter(tiles))
        actual = grid.read_tile(0, 4, 0, 19)
        self.assertTrue(torch.equal(actual, reference))
        chunks = list(grid.iter_tiles(tile_rows=2, tile_columns=7))
        self.assertEqual([(row, col) for row, col, _values in chunks], [(0, 0), (0, 7), (0, 14), (2, 0), (2, 7), (2, 14)])
        for row, col, tile in chunks: self.assertTrue(torch.equal(tile, reference[row:row + tile.shape[0], col:col + tile.shape[1]]))

    def test_private_generator_failure_after_disk_eviction_preserves_accumulated_grid(self):
        grid = self.grid(); grid.add_tile(0, 0, [[3.0]])
        before, disk = grid.read_values(0, 4, 0, 19), self.pool.disk_bytes
        def broken():
            yield 0, 0, torch.ones((4, 19))
            raise RuntimeError("fixture failed producer")
        with self.assertRaisesRegex(RuntimeError, "failed producer"): grid.add_tiles(broken())
        self.assertEqual(grid.read_values(0, 4, 0, 19), before)
        self.assertEqual(self.pool.disk_bytes, disk)

    def test_nonfinite_input_overflow_and_bad_geometry_do_not_publish_partial_sums(self):
        grid = self.grid(); grid.add_tile(0, 0, [[1.0]])
        before = grid.read_values(0, 4, 0, 19)
        bad = [(0, 0, [[math.nan]]), (0, 0, [[math.inf]]), (-1, 0, [[1.0]]),
               (4, 0, [[1.0]]), (0, 18, [[1.0, 2.0]]), (0, 0, torch.ones((2, 2), dtype=torch.int64))]
        for tile in bad:
            with self.subTest(tile=tile), self.assertRaises(ValueError): grid.add_tiles(((0, 0, [[2.0]]), tile))
            self.assertEqual(grid.read_values(0, 4, 0, 19), before)
        overflow = self.grid(1, 1); overflow.add_tile(0, 0, [[1.7e308]])
        with self.assertRaises(G.UltraGradientError): overflow.add_tile(0, 0, [[1.7e308]])
        self.assertEqual(overflow.read_values(0, 1, 0, 1), ((1.7e308,),))

    def test_declared_bounded_iterable_tiles_validate_exact_dimensions(self):
        grid = self.grid(2, 3)
        grid.add_tile(0, 0, (iter(row) for row in ((1, 2, 3), (4, 5, 6))), rows=2, columns=3)
        self.assertEqual(grid.read_values(0, 2, 0, 3), ((1., 2., 3.), (4., 5., 6.)))
        for values in ([[1]], [[1, 2, 3], [4]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]):
            with self.assertRaises(G.UltraGradientError): grid.add_tile(0, 0, values, rows=2, columns=3)
        with self.assertRaises(G.UltraGradientError): grid.add_tile(0, 0, torch.ones((2, 3)), rows=1, columns=1)

    def test_grid_addition_and_old_pinned_generation_survive_clear_and_source_close(self):
        first, second = self.grid(3, 9), self.grid(3, 9)
        first.add_tile(0, 0, torch.full((3, 9), 0.3, dtype=torch.float64))
        second.add_tile(0, 0, torch.full((3, 9), 0.7, dtype=torch.float64))
        reader = first.pin(); self.grids.append(reader)
        first.add_grid(second); second.close(); first.clear()
        self.assertEqual(first.stored_pages, 0)
        self.assertTrue(torch.equal(reader.read_tile(0, 3, 0, 9), torch.full((3, 9), 0.3, dtype=torch.float64)))
        self.assertEqual(first.read_values(0, 3, 0, 9), ((0.,) * 9,) * 3)

    def test_ram_and_disk_admission_failures_preserve_existing_grid(self):
        grid = self.grid(); grid.add_tile(0, 0, [[1.0]])
        before = grid.read_values(0, 4, 0, 19)
        self.ledger.deny = "derivative dirty page"
        with self.assertRaises(RuntimeError): grid.add_tile(0, 0, torch.ones((4, 19)))
        self.assertEqual(grid.read_values(0, 4, 0, 19), before)
        self.pool.max_disk_bytes = self.pool.disk_bytes
        with self.assertRaises(T.UltraTemporalPause): grid.add_tile(0, 0, torch.ones((4, 19)))
        self.assertEqual(grid.read_values(0, 4, 0, 19), before)
        self.pool.max_disk_bytes = 1 << 30

    def test_cancellation_after_staged_pages_never_publishes_partial_grid(self):
        grid = self.grid(); counter = []
        def cancel(): counter.append(True); return len(counter) >= 5
        with self.assertRaises(InterruptedError): grid.add_tile(0, 0, torch.ones((4, 19)), cancelled=cancel)
        self.assertEqual(grid.stored_pages, 0); self.assertEqual(self.pool.disk_bytes, 0)

    def test_resource_callback_cannot_reenter_add_clear_or_close(self):
        grid, rejected = self.grid(), []
        def probe(purpose):
            if "derivative dirty page" not in purpose: return
            for action in (lambda: grid.add_tile(0, 0, [[7.0]]), grid.clear, grid.close):
                try: action()
                except RuntimeError: rejected.append(True)
                else: raise AssertionError("reentrant derivative publication")
        self.ledger.probe = probe; grid.add_tile(0, 0, [[1.0]]); self.ledger.probe = None
        self.assertEqual(len(rejected), 3); self.assertEqual(grid.read_values(0, 1, 0, 1), ((1.0,),))

    def test_dirty_release_fault_preserves_original_grid_and_retained_charge(self):
        grid = self.grid(); self.ledger.fail_release = "derivative dirty page"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised: grid.add_tile(0, 0, torch.ones((4, 19)))
        self.assertFalse(getattr(raised.exception, "derivative_generation_committed", False))
        owner = raised.exception.retirement_owner
        self.assertTrue(owner.retired)
        owner.retry_cleanup(); gc.collect(); self.pool.retry_cleanup(); self.pool.collect()
        self.assertEqual(grid.stored_pages, 0)

    def test_published_cleanup_fault_distinguishes_coherent_new_grid(self):
        grid = self.grid()
        token = grid._reader.pin.lease.lease.token
        self.ledger.fail_token = token
        with self.assertRaises(T.UltraTemporalCleanupError) as raised: grid.add_tile(0, 0, [[1.0]])
        error = raised.exception
        self.assertTrue(error.committed)
        self.assertTrue(error.derivative_generation_committed)
        self.assertIs(error.result_owner, grid)
        self.assertEqual(error.phase, "derivative-grid-publication")
        self.assertIn(token, self.ledger.held)
        error.retirement_owner.retry_cleanup()
        self.pool.retry_cleanup()
        self.assertNotIn(token, self.ledger.held)
        self.assertEqual(grid.read_values(0, 1, 0, 1), ((1.0,),))

    def test_limits_are_checked_before_tensors_or_full_grid_initialization(self):
        grid = self.grid(1000, 1000)
        with patch.object(torch, "zeros", side_effect=AssertionError("full zeros disallowed")):
            grid.add_tile(0, 0, [[1.0]])
        with patch.object(torch, "tensor", side_effect=AssertionError("must reject before tensor materialization")):
            with self.assertRaises(G.UltraGradientError): grid.read_tile(0, 33, 0, 256)
        with self.assertRaises(G.UltraGradientError): grid.add_tile(0, 0, torch.ones((33, 256)))
        self.assertEqual(grid.read_values(0, 1, 0, 1), ((1.0,),))

    def test_cancelled_generator_closes_its_upstream_context(self):
        grid, closed = self.grid(), []
        def producer():
            try:
                yield 0, 0, torch.ones((4, 19))
                yield 0, 0, [[1.0]]
            finally: closed.append(True)
        calls = []
        def cancel(): calls.append(True); return len(calls) >= 3
        with self.assertRaises(InterruptedError): grid.add_tiles(producer(), cancelled=cancel)
        self.assertEqual(closed, [True]); self.assertEqual(grid.stored_pages, 0)

    def test_self_addition_uses_one_immutable_source_and_exact_row_major_values(self):
        grid = self.grid(3, 13)
        values = torch.arange(39, dtype=torch.float64).reshape(3, 13) / 3
        grid.add_tile(0, 0, values); grid.add_grid(grid)
        self.assertTrue(torch.equal(grid.read_tile(0, 3, 0, 13), values + values))

    def test_generator_close_failure_still_retires_candidate_buffers(self):
        grid = self.grid()
        class Producer:
            def __iter__(self): return self
            def __next__(self): raise ValueError("fixture producer failed")
            def close(self): raise RuntimeError("fixture upstream close failed")
        with self.assertRaisesRegex(RuntimeError, "upstream close failed"): grid.add_tiles(Producer())
        self.assertEqual(grid.stored_pages, 0)
        self.assertFalse(any("derivative candidate metadata" in purpose for _size, purpose in self.ledger.held.values()))

    def test_sparse_index_admission_refusal_leaves_zero_root_without_input_truncation(self):
        grid = self.grid()
        self.pool.max_metadata_bytes = 4096
        with self.assertRaises(T.UltraTemporalPause): grid.add_tile(0, 0, torch.ones((4, 19)))
        self.assertEqual(grid.stored_pages, 0)
        self.assertEqual(self.pool.disk_bytes, 0)
        self.pool.max_metadata_bytes = 8192
        grid.add_tile(0, 0, [[1.0]])
        self.assertEqual(grid.read_values(0, 1, 0, 1), ((1.0,),))

    def test_upstream_close_fault_cannot_hide_an_owned_buffer_cleanup_receipt(self):
        grid = self.grid()
        class Producer:
            def __init__(self): self.sent = False
            def __iter__(self): return self
            def __next__(self):
                if self.sent: raise StopIteration
                self.sent = True; return 0, 0, torch.ones((4, 19))
            def close(self): raise RuntimeError("fixture close failure alongside resource fault")
        self.ledger.fail_release = "derivative dirty page"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised: grid.add_tiles(Producer())
        self.assertFalse(raised.exception.derivative_generation_committed)
        cleanup = raised.exception.retirement_owner
        self.assertTrue(cleanup.retired)
        cleanup.retry_cleanup(); self.pool.collect()
        self.assertEqual(grid.stored_pages, 0)

    def test_real_native_file_ledger_accounts_only_written_transient_pages(self):
        module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        ledger = module.SharedResourceLedger(self.root / "native.sqlite"); ledger.register_owner("brain:fixture", 1024 * 1024)
        pool = P.UltraPagePool(self.root / "native-pages", "brain:fixture", page_bytes=64,
            reserve_spill=lambda size, purpose: ledger.reserve("brain:fixture", "spill", size))
        grid = G.UltraPagedGradientGrid(pool, 5, 17)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        grid.add_tile(0, 0, torch.ones((5, 17)))
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], pool.disk_bytes)
        self.assertGreater(pool.disk_bytes, 0)
        grid.close(); pool.close(); self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__": unittest.main()
