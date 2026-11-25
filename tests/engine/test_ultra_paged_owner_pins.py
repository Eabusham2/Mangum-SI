"""Real tiny immutable page pools, independent Torch pins and faulted cleanup."""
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
PACKAGE = "owned_ultra_paged_owner_pin_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
U = importlib.import_module(PACKAGE + ".ultra_torch")
O = importlib.import_module(PACKAGE + ".ultra_torch_ops")
C = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Ledger:
    def __init__(self):
        self.held, self.serial = {}, 0
        self.fail_label, self.failures_left, self.callback = None, 0, None

    def reserve(self, size, label):
        if self.callback is not None:
            self.callback(label)
        self.serial += 1
        self.held[self.serial] = (size, label)
        return self.serial

    def release(self, token):
        if token not in self.held:
            raise AssertionError("paged owner released a charge twice")
        if self.fail_label is not None and self.fail_label in self.held[token][1] and self.failures_left:
            self.failures_left -= 1
            raise RuntimeError("injected paged owner release denial")
        del self.held[token]

    def hooks(self):
        return T.ResourceHooks(self.reserve, self.release)


class UltraPagedOwnerPinTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.folder = tempfile.TemporaryDirectory(prefix="omni-ultra-owned-pins-")
        self.addCleanup(self.folder.cleanup)
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(Path(self.folder.name).resolve() / "pages", "pins:fixture",
            page_bytes=32, cache_bytes=128, batch_pages=8, resources=self.ledger.hooks())
        self.owners, self.readers = [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.fail_label, self.ledger.callback = None, None
        for owner in self.owners:
            owner.close()
        for reader in self.readers:
            reader.close()
        self.owners.clear()
        self.readers.clear()
        gc.collect()
        self.pool.retry_cleanup()
        self.pool.close()
        self.assertFalse(self.ledger.held)

    def reader(self, strength=26):
        result = P.UltraPagedConnectionMatrix.from_resident(self.pool,
            C.UltraConnectionMatrix.from_values(1, 1, [1], [strength]))
        self.readers.append(result)
        return result

    def owner(self, identity="pins:owner", *, bias=False):
        source, companion = self.reader(), self.reader(5) if bias else None
        result = U.UltraTorchMatrixOwner(identity, source, bias=companion, learning_rate=1,
                                         resources=self.ledger.hooks())
        self.owners.append(result)
        source.close()
        if companion is not None:
            companion.close()
        return result

    def test_owner_and_graph_hold_independent_pins_until_explicit_retirement(self):
        canonical = self.owner()
        self.assertEqual(self.pool.pinned_readers, 1)
        snapshot = canonical.capture_projection()
        self.assertIsNot(snapshot.matrix, canonical.matrix)
        self.assertIs(snapshot.authority_matrix, canonical.matrix)
        self.assertEqual(self.pool.pinned_readers, 2)
        canonical.close()
        self.assertEqual(self.pool.pinned_readers, 1)
        self.assertEqual(canonical.project(torch.ones((1, 1)), snapshot).item(), 26)
        snapshot.close()
        self.assertEqual(self.pool.pinned_readers, 0)

    def test_rollback_pin_preserves_old_generation_and_retires_discarded_new_reader(self):
        first, second = self.owner("pins:a"), self.owner("pins:b")
        transaction = O.UltraLearningTransaction((first, second)).begin()
        self.assertEqual(self.pool.pinned_readers, 4)
        for canonical in (first, second):
            canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
            self.assertEqual(canonical.matrix.contact(0, 0).weight, 25)
        transaction.discard()
        self.assertEqual(self.pool.pinned_readers, 2)
        self.assertEqual([item.matrix.contact(0, 0).weight for item in (first, second)], [26, 26])
        self.assertEqual([item.revision for item in (first, second)], [0, 0])

    def test_transaction_commit_retires_only_rollback_pin(self):
        canonical = self.owner()
        transaction = O.UltraLearningTransaction((canonical,)).begin()
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        self.assertEqual(self.pool.pinned_readers, 2)
        transaction.commit()
        self.assertEqual(self.pool.pinned_readers, 1)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 25)

    def test_pending_autograd_reader_survives_canonical_close(self):
        canonical = self.owner()
        layer = U.UltraPackedLinear(canonical).eval()
        inputs = torch.ones((1, 1), requires_grad=True)
        graph = layer(inputs)
        canonical.close()
        graph.sum().backward()
        self.assertEqual(inputs.grad.item(), 26)
        del graph
        gc.collect()
        canonical.retry_retired_leases()
        self.assertEqual(self.pool.pinned_readers, 0)

    def test_failed_graph_pin_release_remains_owned_and_retryable(self):
        canonical = self.owner()
        snapshot = canonical.capture_projection()
        self.ledger.fail_label, self.ledger.failures_left = "generation reader pin", 1
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            snapshot.close()
        self.assertTrue(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, canonical)
        self.assertEqual(canonical.pending_retirements, 1)
        self.assertEqual(self.pool.pinned_readers, 2)
        canonical.retry_retired_leases()
        self.pool.retry_cleanup()
        self.assertEqual(self.pool.pinned_readers, 1)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 26)

    def test_native_deferred_step_uses_independent_pins_without_false_identity_divergence(self):
        native = importlib.import_module(PACKAGE + ".model")
        canonical = self.owner()
        layer = U.UltraPackedLinear(canonical)
        root = nn.ModuleList([layer])
        root.__dict__["_ultra_native_owner_registry"] = (canonical,)
        with native.packed_online_step((root,)):
            first, second = layer(torch.ones((1, 1))), layer(torch.ones((1, 1)))
            first.backward()
            second.backward()
            self.assertEqual(canonical.matrix.contact(0, 0).weight, 26)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 24)
        self.assertEqual(canonical.revision, 1)
        del first, second
        gc.collect()
        self.assertEqual(self.pool.pinned_readers, 1)
        with self.assertRaisesRegex(RuntimeError, "abort packed step"):
            with native.packed_online_step((root,)):
                graph = layer(torch.ones((1, 1)))
                graph.backward()
                raise RuntimeError("abort packed step")
        del graph
        gc.collect()
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 24)
        self.assertEqual(self.pool.pinned_readers, 1)

    def test_page_pin_admission_cannot_reenter_owner_close(self):
        canonical = self.owner()
        calls = []
        def callback(label):
            if "generation reader pin" in label:
                self.ledger.callback = None
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    canonical.close()
                calls.append("blocked")
        self.ledger.callback = callback
        canonical.capture_projection().close()
        self.assertEqual(calls, ["blocked"])
        self.assertFalse(canonical._closed)

    def test_failed_bias_credit_closes_unadopted_weight_generation(self):
        canonical = self.owner(bias=True)
        before_pins = self.pool.pinned_readers
        original = U.UltraTorchMatrixOwner._credit_candidate
        def fail_bias(self, matrix, *args, **kwargs):
            if self is canonical and matrix is self.bias_matrix:
                raise ValueError("injected bias credit failure")
            return original(self, matrix, *args, **kwargs)
        with patch.object(U.UltraTorchMatrixOwner, "_credit_candidate", fail_bias):
            with self.assertRaisesRegex(ValueError, "bias credit"):
                canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)), use_bias=True)
        self.assertEqual(self.pool.pinned_readers, before_pins)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 26)
        self.assertEqual(canonical.bias_matrix.contact(0, 0).weight, 5)
        self.assertEqual(canonical.revision, 0)

    def test_committed_page_catalog_cleanup_does_not_commit_failed_owner_learning(self):
        canonical = self.owner()
        self.ledger.fail_label, self.ledger.failures_left = "paged packed transaction transfer scratch", 1
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        self.assertFalse(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, self.pool)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 26)
        self.assertEqual(canonical.revision, 0)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            raised.exception.result_owner.contact(0, 0)
        self.pool.retry_cleanup()
        self.assertEqual(self.pool.pinned_readers, 1)


if __name__ == "__main__":
    unittest.main()
