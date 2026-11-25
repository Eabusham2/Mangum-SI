"""Actual tiny paged Torch-owner deferred learning; no brain/training workload."""
from __future__ import annotations
import gc
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_native_paged_learning"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
C = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
U = importlib.import_module(PACKAGE + ".ultra_torch")
M = importlib.import_module(PACKAGE + ".model")
L = importlib.import_module(PACKAGE + ".ultra_native_learning")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
G = importlib.import_module(PACKAGE + ".ultra_paged_gradients")


class Ledger:
    def __init__(self): self.held, self.serial, self.deny = {}, 0, None
    def reserve(self, size, purpose):
        if self.deny and self.deny in purpose: self.deny = None; raise RuntimeError("fixture admitted RAM refusal")
        token = self.serial; self.serial += 1; self.held[token] = (size, purpose); return token
    def release(self, token):
        if token not in self.held: raise AssertionError("lease released twice")
        del self.held[token]
    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


def registered(owner):
    root = nn.ModuleList((U.UltraPackedLinear(owner),))
    root.__dict__["_ultra_native_owner_registry"] = (owner,)
    return root


class NativePagedLearningCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-native-paged-inert-"); self.addCleanup(self.temp.cleanup)
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(Path(self.temp.name).resolve() / "pages", "brain:fixture", page_bytes=64,
            cache_bytes=256, resources=self.ledger.hooks())
        self.owners = []; self.addCleanup(self.cleanup)
    def cleanup(self):
        gc.collect(); self.pool.retry_cleanup()
        for owner in self.owners: owner.retry_retired_leases(); owner.close()
        gc.collect(); self.pool.retry_cleanup(); self.pool.close()
        self.assertEqual(self.ledger.held, {})
    def owner(self, *, shape=(2, 3), bias=True):
        matrix = C.UltraConnectionMatrix.from_values(*shape, [1] * (shape[0] * shape[1]), [3] * (shape[0] * shape[1]))
        companion = C.UltraConnectionMatrix.from_values(1, shape[0], [0] * shape[0]) if bias else None
        paged = P.UltraPagedConnectionMatrix.from_resident(self.pool, matrix)
        paged_bias = None if companion is None else P.UltraPagedConnectionMatrix.from_resident(self.pool, companion)
        owner = U.UltraTorchMatrixOwner("fixture:" + str(len(self.owners)), paged, bias=paged_bias,
            learning_rate=1, resources=self.ledger.hooks(), paged_state_pool=self.pool)
        self.owners.append(owner); paged.close()
        if paged_bias is not None: paged_bias.close()
        oracle = U.UltraTorchMatrixOwner("oracle:" + str(len(self.owners)), matrix, bias=companion,
            learning_rate=1, resources=self.ledger.hooks())
        self.owners.append(oracle)
        return owner, oracle
    @staticmethod
    def state(owner):
        def values(vector):
            return vector.values(0, len(vector)) if hasattr(vector, "values") else tuple(vector)
        return (owner.matrix.identity(), None if owner.bias_matrix is None else owner.bias_matrix.identity(),
            values(owner._eligibility), values(owner._bias_eligibility), values(owner._row_stability),
            values(owner._bias_row_stability), owner.revision)

    def test_deferred_begin_uses_sparse_grids_not_dense_float64_buffers(self):
        owner, _oracle = self.owner()
        with patch.object(L.torch, "zeros", side_effect=AssertionError("dense derivative zeros are forbidden")):
            step = L._DeferredStep((owner,), 100).begin()
            try:
                entry = step.entries[0]
                for grid in (entry.weight, entry.staging_weight, entry.bias, entry.staging_bias):
                    self.assertIsInstance(grid, G.UltraPagedGradientGrid)
                    self.assertEqual(grid.stored_pages, 0)
            finally: step.discard()

    def test_actual_repeated_projection_backwards_match_single_resident_owner_update(self):
        owner, oracle = self.owner()
        tree = registered(owner)
        inputs = torch.tensor([[0.2, -0.5, 0.7], [0.4, 0.1, -0.2]], dtype=torch.float64)
        gradients = torch.tensor([[0.3, 0.1], [-0.2, 0.6]], dtype=torch.float64)
        before = self.state(owner)
        with M.packed_online_step((tree,)):
            for index in range(2):
                tree[0](inputs[index:index + 1]).backward(gradients[index:index + 1])
                self.assertEqual(self.state(owner), before)
        oracle.learn_from_gradient(inputs, gradients, use_bias=True)
        self.assertEqual(self.state(owner), self.state(oracle))
        self.assertEqual(owner.revision, 1)
        self.assertNotIn("_ultra_native_gradient_consumer", owner.__dict__)

    def test_failed_generator_poisoning_rolls_back_owner_and_all_paged_learning_state(self):
        owner, _oracle = self.owner(); tree = registered(owner); before = self.state(owner)
        with self.assertRaisesRegex(RuntimeError, "failed derivative"):
            with M.packed_online_step((tree,)):
                snapshot = owner.capture_projection()
                try:
                    def broken():
                        yield 0, 0, torch.ones((1, 3))
                        raise ValueError("fixture incomplete gradient producer")
                    with self.assertRaisesRegex(ValueError, "incomplete gradient"):
                        owner._learn_tiles(snapshot, broken())
                finally: snapshot.close()
        self.assertEqual(self.state(owner), before)
        self.assertNotIn("_ultra_native_gradient_consumer", owner.__dict__)

    def test_derivative_ram_denial_does_not_mutate_canonical_weights_or_credits(self):
        owner, _oracle = self.owner(); tree = registered(owner); before = self.state(owner)
        with self.assertRaisesRegex(RuntimeError, "RAM refusal"):
            with M.packed_online_step((tree,)):
                self.ledger.deny = "bounded derivative dirty page"
                tree[0](torch.ones((1, 3))).sum().backward()
        self.assertEqual(self.state(owner), before)


if __name__ == "__main__": unittest.main()
