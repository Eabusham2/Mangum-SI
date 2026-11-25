"""Genuine native Basic table component under zero hot-weight RAM, not a brain."""
from __future__ import annotations

import gc
import unittest
from unittest.mock import patch

import torch

from .test_basic_tables import BasicTableCases as _Fixture
from omni_core import basic_tables as T, jsonl_span_runtime
from omni_core.basic_table_layout import BasicTableDeclaration
from omni_core.native_core_paging import NativeCorePager


class BasicColdTableTests(unittest.TestCase):
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    retire_native = classmethod(_Fixture.retire_native.__func__)
    setUp = _Fixture.setUp
    retire = _Fixture.retire
    activity = _Fixture.activity
    born = _Fixture.born
    raw = staticmethod(_Fixture.raw)
    reference = _Fixture.reference

    def pager(self, name):
        pager = NativeCorePager(self.directory / name, resource_policy=self.policy,
            cpu_hot_bytes=0, accelerator_hot_bytes=0, chunk_bytes=65536)
        self.pagers.append(pager)
        return pager

    def test_mapped_full_workspace_range_keeps_independent_admission(self):
        if not T._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified M1 table profile")
        rows, width = 32, 672
        _, (view,) = self.born("cold-workspace-range", views=(BasicTableDeclaration(
            "decoder.global_workspace.latent_table", "embedding", rows, width, .125),))
        owner = view.table_owner
        self.assertTrue(self.pagers[0]._owners[owner].maps)
        with torch.no_grad(), patch.object(T, "_handoff_table_output",
                side_effect=AssertionError("the mapped workspace range must keep the stock admissions")):
            actual = T.basic_table_range_rows(view, 0, rows, torch.device("cpu"))
            self.assertTrue(torch.equal(actual.view(torch.uint8), self.reference(view).view(torch.uint8)))
        actual = None; gc.collect(); owner.retry_cleanup()

    def test_original_paged_native_embedding_and_column_gathers_preserve_exact_wire(self):
        before = torch.get_rng_state().clone()
        domain, (embedding, codebook) = self.born("cold-original-tables")
        pager = self.pagers[0]
        self.assertGreater(pager.status()["cpuMappedLogicalBytes"], 0)
        self.assertEqual(pager.status()["cpuHotTargetBytes"], 0)
        self.assertEqual(pager.status()["acceleratorAdmittedBytes"], 0)
        self.assertEqual(list(domain.root.parameters()), [])
        self.assertTrue(all(value.dtype == torch.uint8 for value in domain.root.buffers()))
        for view in (embedding, codebook):
            matrix = self.reference(view)
            ids = torch.tensor([[1, 2, 1], [0, view.entries - 1, 2]], dtype=torch.int32).t()
            expected = matrix[ids.long()] if view is embedding else matrix.t()[ids.long()]
            paths = tuple(page.path for page in pager._owners[view.table_owner].maps.values())
            self.assertTrue(paths)
            self.assertTrue(all(path.is_file() for path in paths))
            with torch.no_grad():
                first = view(ids)
                repeated = view(ids)
                empty = view(torch.empty((2, 0), dtype=torch.int64))
            self.assertTrue(torch.equal(first.view(torch.uint8), expected.contiguous().view(torch.uint8)))
            self.assertTrue(torch.equal(first.view(torch.uint8), repeated.view(torch.uint8)))
            self.assertEqual(tuple(empty.shape), (2, 0, view.dimensions))
            self.assertGreater(pager.status()["cpuMappedLogicalBytes"], 0)
            self.assertEqual(pager.status()["cpuHeapBytes"], 0)
            first = repeated = empty = None
            gc.collect()
            view.table_owner.retry_cleanup()
        self.assertTrue(torch.equal(self.reference(embedding)[0], torch.zeros(73)))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertGreater(self.ledger.status()["physicalSpillUsageBytes"], 0)
        # The genuine open component still owns its kernel/control promises.
        # The reused fixture verifies zero pending RAM after actual retirement,
        # not prematurely while its canonical owners are intentionally live.


del _Fixture

if __name__ == "__main__": unittest.main()
