"""Actual tiny native code tables, no model/brain constructor or media corpus."""
from __future__ import annotations

from array import array
import gc
import importlib
import unittest
from unittest.mock import patch

import torch

import test_ultra_native_construction as F

Q = importlib.import_module(F.PACKAGE + ".modalities")
N = importlib.import_module(F.PACKAGE + ".ultra_native_modality_table")
L = importlib.import_module(F.PACKAGE + ".ultra_native_learning")
PS = importlib.import_module(F.PACKAGE + ".ultra_torch_paged_state")


class NativeModalityTableCases(unittest.TestCase):
    setUp = F.DirectConstructionCases.setUp
    cleanup = F.DirectConstructionCases.cleanup
    backend = F.DirectConstructionCases.backend
    build = F.DirectConstructionCases.build
    pool = F.DirectConstructionCases.pool
    setUpClass = classmethod(lambda cls: torch.set_num_threads(1))

    def table(self, *, paged=False, codes=7, dimensions=5):
        pool = self.pool() if paged else None
        backend = self.backend(page_pool=pool)
        result = self.build(backend, lambda: Q.PackedTernaryTable(codes, dimensions, scale=.08))
        return result.module, result

    def dense(self, table):
        owner = N.native_owner(table)
        values = torch.tensor([[owner.matrix.contact(row, column).weight for column in range(table.rows)]
            for row in range(table.dimensions)], dtype=torch.float64)
        for contact in owner.matrix.parallel.iter_contacts(): values[contact.row, contact.column] += contact.weight
        return values * owner.scale

    def parallel(self, table):
        owner = N.native_owner(table)
        matrix = owner.matrix.with_parallel_contact(1, 2, sign=1, strength=26, resistance=3)
        states, readers = [], []
        try:
            value = owner.get_extra_state(); states.append(value)
            changed = dict(value); changed["matrix"] = matrix.snapshot(); states.append(changed["matrix"])
            if owner._paged_activity_state:
                credits = owner._eligibility.resized(PS.credit_count(matrix)); readers.append(credits)
                changed["eligibility"] = credits.snapshot(); states.append(changed["eligibility"])
                changed["eligibility_binding"] = PS.binding(matrix)
            else:
                credits = array("h", owner._eligibility); credits.append(0)
                changed["eligibility"] = F.U._credit_bytes(credits)
            owner.set_extra_state(changed)
        finally:
            F.P.release_snapshot_readers(states)
            for reader in readers: reader.close()
            if owner._paged_activity_state: matrix.close()

    def test_actual_transposed_read_distances_nearest_and_input_adjoint_include26_parallel(self):
        table, _result = self.table()
        self.parallel(table); table.eval()
        weights = self.dense(table)
        ids = torch.tensor([[0, 2, 2, 6]])
        with torch.no_grad():
            actual = table(ids)
            torch.testing.assert_close(actual, weights[:, ids].permute(1, 2, 0).float(), rtol=0, atol=1e-7)
        inputs = torch.tensor([[.1, -.2, .3, .4, -.5], [1., 0., 0., -1., .5]], dtype=torch.float64, requires_grad=True)
        before = N.native_owner(table).generation_signature()
        scores = table.scores(inputs)
        expected = 2 * inputs.detach() @ weights - weights.square().sum(0)
        torch.testing.assert_close(scores, expected.float(), rtol=0, atol=1e-6)
        self.assertTrue(torch.equal(table.nearest_indices(inputs.detach()), expected.argmax(-1)))
        scores.sum().backward()
        torch.testing.assert_close(inputs.grad, 2 * torch.ones((2, table.rows), dtype=torch.float64) @ weights.T, rtol=0, atol=1e-7)
        self.assertEqual(N.native_owner(table).generation_signature(), before)

    def test_distance_backward_uses_exact_old_snapshot_without_moving_target_codes(self):
        table, _result = self.table(); table.train()
        owner, weights = N.native_owner(table), self.dense(table)
        inputs = torch.full((1, table.dimensions), .2, requires_grad=True)
        scores = table.scores(inputs)
        owner.learn_from_gradient(torch.ones(1, table.rows), torch.full((1, table.dimensions), 100.))
        revision = owner.revision
        scores.sum().backward()
        torch.testing.assert_close(inputs.grad, (2 * torch.ones((1, table.rows), dtype=torch.float64) @ weights.T).float(), rtol=0, atol=1e-6)
        self.assertEqual(owner.revision, revision)

    def test_actual_selected_code_backward_joins_one_deferred_owner_update(self):
        table, result = self.table(); table.train()
        owner = N.native_owner(table); before = owner.revision
        ids = torch.tensor([1, 1, 4])
        with F.N.packed_online_step((table,), max_scratch_synapses=64):
            left, right = table(ids), table(ids)
            (left.sum() * 100. + right.sum() * 200.).backward()
            self.assertEqual(owner.revision, before)
        self.assertEqual(owner.revision, before + 1)
        self.assertEqual(result.owners, (owner,))

    def test_paged_table_read_selected_learning_and_full_learning_keep_same_owner_pool(self):
        table, result = self.table(paged=True)
        self.parallel(table)
        owner, pool = N.native_owner(table), result.owners[0].paged_state_pool
        table.eval()
        ids = torch.tensor([0, 3, 6])
        with torch.no_grad(): torch.testing.assert_close(table(ids), self.dense(table)[:, ids].T.float(), rtol=0, atol=1e-6)
        before = owner.revision
        table.learn_selected(ids, torch.full((3, table.dimensions), 200.))
        self.assertEqual(owner.revision, before + 1)
        table.learn_from_gradient(torch.full((table.rows, table.dimensions), -100.))
        self.assertIs(owner.paged_state_pool, pool)
        self.assertEqual(owner._credit_binding, PS.binding(owner.matrix))

    def test_nonfinite_late_gradient_and_out_of_range_indices_leave_authority_unchanged(self):
        table, _result = self.table()
        owner = N.native_owner(table); before = owner.get_extra_state()
        gradient = torch.zeros(3, table.dimensions); gradient[-1, -1] = float("nan")
        with self.assertRaises(ValueError): table.learn_selected(torch.tensor([0, 1, 2]), gradient)
        with self.assertRaises((ValueError, IndexError)): table(torch.tensor([0, table.rows]))
        self.assertEqual(owner.get_extra_state(), before)


if __name__ == "__main__": unittest.main()
