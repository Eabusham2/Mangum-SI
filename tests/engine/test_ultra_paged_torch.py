"""Actual tiny CPU projection/autograd over real immutable disk pages."""
from __future__ import annotations

import gc
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest

import torch


PACKAGE = "owned_ultra_paged_tensor_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
    sys.modules[PACKAGE] = package
connections = importlib.import_module(PACKAGE + ".ultra_connections")
paging = importlib.import_module(PACKAGE + ".ultra_paged_connections")
operators = importlib.import_module(PACKAGE + ".ultra_torch")


class UltraPagedTensorTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="omni-ultra-paged-tensor-")
        self.addCleanup(self.folder.cleanup)
        self.pool = paging.UltraPagePool(Path(self.folder.name).resolve() / "pages", "brain/tensor-fixture",
            page_bytes=32, cache_bytes=128, batch_pages=8)
        self.readers, self.owners = [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for owner in self.owners:
            owner.close()
        for reader in self.readers:
            reader.close()
        self.owners.clear()
        self.readers.clear()
        gc.collect()
        self.pool.retry_cleanup()
        self.pool.close()

    def paged(self, matrix):
        result = paging.UltraPagedConnectionMatrix.from_resident(self.pool, matrix)
        self.readers.append(result)
        return result

    def owner(self, matrix, **settings):
        result = operators.UltraTorchMatrixOwner("brain/paged-projection", matrix, **settings)
        self.owners.append(result)
        return result

    def test_real_paged_tensor_forward_and_exact_adjoint_include_parallel_and_bias(self):
        resident = connections.UltraConnectionMatrix.from_values(2, 3,
            [1, -1, 0, -1, 1, 1], [26, 17, 1, 9, 21, 4])
        resident = resident.with_parallel_contact(0, 1, sign=1, strength=25)
        bias = connections.UltraConnectionMatrix.from_values(1, 2, [-1, 1], [19, 26])
        canonical = self.owner(self.paged(resident), bias=self.paged(bias), scale=.25)
        layer = operators.UltraPackedLinear(canonical).eval()
        values = torch.tensor([[2., -3., 1.]], dtype=torch.float64, requires_grad=True)
        weight = torch.tensor([[26., 8., 0.], [-9., 21., 4.]], dtype=torch.float64)
        expected = (values.detach().matmul(weight.t()) + torch.tensor([[-19., 26.]])) * .25
        output = layer(values)
        self.assertTrue(torch.equal(output, expected))
        output.sum().backward()
        self.assertTrue(torch.equal(values.grad, torch.ones_like(output).matmul(weight) * .25))
        self.assertLessEqual(self.pool.cached_bytes, self.pool.cache_bytes)
        with self.assertRaises(paging.PagedAuthorityAccessError):
            _ = canonical.matrix.signs

    def test_actual_local_learning_changes_paged_contacts_without_mutating_old_reader(self):
        original = self.paged(connections.UltraConnectionMatrix.from_values(1, 1, [1], [26]))
        canonical = self.owner(original, learning_rate=1)
        layer = operators.UltraPackedLinear(canonical)
        layer(torch.ones((1, 1))).sum().backward()
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 25)
        self.assertEqual(original.contact(0, 0).weight, 26)
        self.assertIsInstance(canonical.matrix, paging.UltraPagedConnectionMatrix)

    def test_canonical_owner_keeps_its_own_reader_when_callers_release_theirs(self):
        original = self.paged(connections.UltraConnectionMatrix.from_values(1, 1, [1], [26]))
        canonical = self.owner(original)
        original.close()
        with torch.no_grad():
            self.assertEqual(float(operators.UltraPackedLinear(canonical).eval()(torch.ones((1, 1)))), 26)

    def test_graph_pin_keeps_forward_contacts_after_source_reader_close_and_learning(self):
        original = self.paged(connections.UltraConnectionMatrix.from_values(1, 1, [1], [26]))
        canonical = self.owner(original, learning_rate=1)
        layer = operators.UltraPackedLinear(canonical)
        values = torch.ones((1, 1), requires_grad=True)
        pending = layer(values)
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        original.close()
        pending.sum().backward()
        self.assertEqual(float(values.grad), 26)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 24)


if __name__ == "__main__":
    unittest.main()
