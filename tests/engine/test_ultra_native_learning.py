"""Tiny native packed operators/workspace only, never a decoder or brain."""
from __future__ import annotations

import importlib
import gc
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_native_learning_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
L = importlib.import_module(PACKAGE + ".ultra_native_learning")
M = importlib.import_module(PACKAGE + ".model")
U = importlib.import_module(PACKAGE + ".ultra_torch")
O = importlib.import_module(PACKAGE + ".ultra_torch_ops")
C = importlib.import_module(PACKAGE + ".ultra_connections")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
F = importlib.import_module(PACKAGE + ".ultra_native_factory")


class Ledger:
    def __init__(self):
        self.held, self.number, self.labels = {}, 0, []
        self.fail_label, self.callback = None, None
        self.held_labels = {}
        self.fail_release_label, self.release_failures_left = None, 0

    def reserve(self, amount, label):
        self.labels.append((amount, label))
        if self.callback is not None:
            self.callback(label)
        if self.fail_label is not None and self.fail_label in label:
            raise MemoryError("injected deferred admission denial")
        self.number += 1
        self.held[self.number] = amount
        self.held_labels[self.number] = label
        return self.number

    def release(self, token):
        if token not in self.held:
            raise AssertionError("deferred learning released a reservation twice")
        if (self.fail_release_label is not None and self.fail_release_label in self.held_labels[token]
                and self.release_failures_left):
            self.release_failures_left -= 1
            raise RuntimeError("injected deferred retirement denial")
        del self.held[token]
        del self.held_labels[token]

    def hooks(self):
        return T.ResourceHooks(self.reserve, self.release)


def owner(identity="fixture:owner", *, shape=(1, 1), sign=1, strength=2, bias=False, resources=None):
    matrix = C.UltraConnectionMatrix.from_values(*shape, [sign] * (shape[0] * shape[1]),
                                                 [strength] * (shape[0] * shape[1]))
    companion = C.UltraConnectionMatrix.from_values(1, shape[0], [0] * shape[0]) if bias else None
    return U.UltraTorchMatrixOwner(identity, matrix, bias=companion, learning_rate=1, resources=resources)


def registered(*modules):
    root = nn.ModuleList(modules)
    authorities = tuple({id(module): module for module in root.modules() if isinstance(module, U.UltraTorchMatrixOwner)}.values())
    root.__dict__["_ultra_native_owner_registry"] = authorities
    return root


class UltraNativeLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_native_dispatch_freezes_repeated_uses_and_commits_once(self):
        canonical = owner()
        self.addCleanup(canonical.close)
        projection = U.UltraPackedLinear(canonical)
        tree = registered(projection)
        before = canonical.get_extra_state()
        with M.packed_online_step((tree,)):
            first = projection(torch.ones((1, 1)))
            first.backward()
            self.assertEqual(canonical.get_extra_state(), before)
            second = projection(torch.ones((1, 1)))
            self.assertEqual(first.item(), second.item())
            second.backward()
            self.assertEqual(canonical.get_extra_state(), before)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 0)
        self.assertEqual(canonical.revision, 1)
        self.assertNotIn("_learn_tiles", canonical.__dict__)
        self.assertNotIn("_ultra_native_deferred_step", canonical.__dict__)

    def test_combined_gradient_matches_one_actual_owner_update_including_bias(self):
        canonical = owner(shape=(2, 2), bias=True)
        expected = canonical.fork("fixture:expected")
        self.addCleanup(canonical.close)
        self.addCleanup(expected.close)
        tree = registered(U.UltraPackedLinear(canonical))
        inputs = torch.tensor([[0.2, -0.5], [0.4, 0.1]], dtype=torch.float64)
        gradients = torch.tensor([[0.3, 0.1], [-0.2, 0.6]], dtype=torch.float64)
        with M.packed_online_step((tree,)):
            for index in range(2):
                tree[0](inputs[index:index + 1]).backward(gradients[index:index + 1])
        expected.learn_from_gradient(inputs, gradients, use_bias=True)
        actual_state, expected_state = canonical.get_extra_state(), expected.get_extra_state()
        expected_state["owner_id"] = actual_state["owner_id"]
        self.assertEqual(actual_state, expected_state)

    def test_shared_linear_and_embedding_authority_is_credited_once(self):
        canonical = owner(shape=(2, 2), sign=0)
        self.addCleanup(canonical.close)
        linear, embedding = U.UltraPackedLinear(canonical), U.UltraPackedEmbedding(canonical)
        tree = registered(linear, embedding, linear)
        self.assertEqual(L.ultra_learning_synapses((tree, tree)), 4)
        with M.packed_online_step((tree, tree), max_scratch_synapses=4):
            linear(torch.ones((1, 2))).sum().backward()
            embedding(torch.tensor([0])).sum().backward()
            self.assertEqual(canonical.revision, 0)
        self.assertEqual(canonical.revision, 1)
        self.assertEqual([canonical.matrix.contact(row, 0).weight for row in range(2)], [-2, -1])

    def test_retained_graph_and_parallel_contacts_do_not_receive_double_credit(self):
        matrix = C.UltraConnectionMatrix.from_values(1, 1, [0]).with_parallel_contact(0, 0, sign=0, strength=1)
        canonical = U.UltraTorchMatrixOwner("fixture:parallel", matrix, learning_rate=1)
        self.addCleanup(canonical.close)
        tree = registered(U.UltraPackedLinear(canonical))
        self.assertEqual(L.ultra_learning_synapses((tree,)), 2)
        with M.packed_online_step((tree,), max_scratch_synapses=2):
            result = tree[0](torch.ones((1, 1)))
            result.backward(retain_graph=True)
            result.backward()
        self.assertEqual(canonical.matrix.contact(0, 0).weight, -1)
        self.assertEqual(next(canonical.matrix.parallel.iter_contacts()).weight, -1)
        self.assertEqual(canonical.revision, 1)

    def test_convolution_uses_the_same_combined_native_learning_boundary(self):
        canonical = owner(shape=(1, 2), sign=0, bias=True)
        expected = canonical.fork("fixture:conv-oracle")
        self.addCleanup(canonical.close)
        self.addCleanup(expected.close)
        conv = O.UltraPackedConv1d(canonical, 1, 1, 2)
        oracle = O.UltraPackedConv1d(expected, 1, 1, 2)
        inputs = torch.ones((1, 1, 3))
        with M.packed_online_step((registered(conv),)):
            conv(inputs).sum().backward()
            conv(inputs).sum().backward()
        oracle.learn_from_gradient(inputs, torch.full((1, 1, 2), 2.0))
        actual_state, expected_state = canonical.get_extra_state(), expected.get_extra_state()
        expected_state["owner_id"] = actual_state["owner_id"]
        self.assertEqual(actual_state, expected_state)

    def test_body_exception_rolls_back_and_fences_abandoned_forward(self):
        canonical = owner()
        self.addCleanup(canonical.close)
        tree = registered(U.UltraPackedLinear(canonical))
        before = canonical.get_extra_state()
        with self.assertRaisesRegex(RuntimeError, "body failed"):
            with M.packed_online_step((tree,)):
                graph = tree[0](torch.ones((1, 1)))
                graph.backward(retain_graph=True)
                raise RuntimeError("body failed")
        self.assertEqual(canonical.get_extra_state(), before)
        with self.assertRaisesRegex(ValueError, "predates"):
            graph.backward()

    def test_late_owner_commit_failure_restores_all_packed_and_metaplastic_state(self):
        first, second = owner("fixture:a"), owner("fixture:b")
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        first.configure_packed_stability(enabled=True, strength=0.025)
        second.configure_packed_stability(enabled=True, strength=0.025)
        tree = registered(U.UltraPackedLinear(first), U.UltraPackedLinear(second))
        before = first.get_extra_state(), second.get_extra_state()
        original = U.UltraTorchMatrixOwner._credit_candidate
        saw_first_publication = []
        def failing(self, *args, **kwargs):
            if self is second:
                saw_first_publication.append(first.revision == 1 and first._pending_stability_events == 1)
                raise MemoryError("second owner publication denied")
            return original(self, *args, **kwargs)
        with patch.object(U.UltraTorchMatrixOwner, "_credit_candidate", failing):
            with self.assertRaisesRegex(MemoryError, "second owner"):
                with M.packed_online_step((tree,)):
                    for projection in tree:
                        projection(torch.ones((1, 1))).sum().backward()
        self.assertEqual(saw_first_publication, [True])
        self.assertEqual((first.get_extra_state(), second.get_extra_state()), before)
        self.assertTrue(all("_learn_tiles" not in item.__dict__ for item in (first, second)))

    def test_missing_or_malformed_registry_and_mixed_sources_fail_before_yield(self):
        canonical = owner()
        self.addCleanup(canonical.close)
        projection = U.UltraPackedLinear(canonical)
        legacy = M.PackedAdaptiveBitLinear(1, 1)
        cases = [registered(projection, legacy), registered(projection, nn.Linear(1, 1))]
        incomplete = registered(projection)
        incomplete.__dict__["_ultra_native_owner_registry"] = ()
        cases.append(incomplete)
        before = canonical.get_extra_state()
        for tree in cases:
            with self.subTest(type=type(tree).__name__), self.assertRaises(ValueError):
                with M.packed_online_step((tree,)):
                    self.fail("invalid mixed learning was admitted")
            self.assertEqual(canonical.get_extra_state(), before)
        with self.assertRaisesRegex(ValueError, "explicit"):
            with L.ultra_packed_online_step((projection,)):
                self.fail("unregistered owner was admitted")

    def test_logical_cap_and_real_memory_denial_leave_no_pending_updates_or_leases(self):
        ledger = Ledger()
        canonical = owner(shape=(2, 2), bias=True, resources=ledger.hooks())
        tree = registered(U.UltraPackedLinear(canonical))
        baseline = dict(ledger.held)
        before = canonical.get_extra_state()
        with self.assertRaisesRegex(ValueError, "scratch"):
            with M.packed_online_step((tree,), max_scratch_synapses=5):
                self.fail("bias contacts were omitted from the cap")
        ledger.fail_label = "deferred loss-gradient"
        with self.assertRaises(MemoryError):
            with M.packed_online_step((tree,)):
                self.fail("denied derivatives were admitted")
        self.assertEqual(canonical.get_extra_state(), before)
        self.assertEqual(ledger.held, baseline)
        self.assertNotIn("_ultra_native_deferred_step", canonical.__dict__)
        canonical.close()
        self.assertFalse(ledger.held)

    def test_reentrant_learning_during_resource_admission_is_rejected_before_update(self):
        ledger = Ledger()
        canonical = owner(resources=ledger.hooks())
        self.addCleanup(canonical.close)
        tree = registered(U.UltraPackedLinear(canonical))
        before = canonical.get_extra_state()
        inside = False
        def reenter(label):
            nonlocal inside
            if "deferred loss-gradient" in label and not inside:
                inside = True
                try:
                    canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
                finally:
                    inside = False
        ledger.callback = reenter
        with self.assertRaisesRegex(RuntimeError, "recursively"):
            with M.packed_online_step((tree,)):
                self.fail("reentrant admission was published")
        self.assertEqual(canonical.get_extra_state(), before)
        self.assertNotIn("_learn_tiles", canonical.__dict__)

    def test_caught_tile_failure_poisoning_prevents_partial_derivative_publication(self):
        canonical = owner(shape=(2, 1))
        self.addCleanup(canonical.close)
        tree = registered(U.UltraPackedLinear(canonical))
        before = canonical.get_extra_state()
        with self.assertRaisesRegex(RuntimeError, "failed derivative"):
            with M.packed_online_step((tree,)):
                snapshot = canonical.capture_projection()
                try:
                    def failing():
                        yield 0, 0, torch.ones((1, 1))
                        raise ValueError("failed second tile")
                    with self.assertRaisesRegex(ValueError, "second tile"):
                        canonical._learn_tiles(snapshot, failing())
                finally:
                    snapshot.close()
        self.assertEqual(canonical.get_extra_state(), before)

    def test_nested_step_is_rejected_without_destroying_outer_accumulation(self):
        canonical = owner()
        self.addCleanup(canonical.close)
        tree = registered(U.UltraPackedLinear(canonical))
        with M.packed_online_step((tree,)):
            with self.assertRaisesRegex(RuntimeError, "active"):
                with M.packed_online_step((tree,)):
                    self.fail("nested same-owner learning was admitted")
            tree[0](torch.ones((1, 1))).sum().backward()
        self.assertEqual(canonical.revision, 1)

    def test_ordinary_native_transaction_keeps_its_original_direct_packed_path(self):
        projection = M.PackedAdaptiveBitLinear(1, 1, scale=1, online_learning_rate=1)
        calls = []
        original = projection.commit_online_step
        def commit():
            calls.append("legacy")
            return original()
        with patch.object(L, "ultra_packed_online_step", side_effect=AssertionError("ordinary tier imported Ultra path")):
            with patch.object(projection, "commit_online_step", commit):
                before = projection.packed_forward_weight().clone()
                with M.packed_online_step((projection,)):
                    projection.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)), 1.0)
                    self.assertTrue(torch.equal(projection.packed_forward_weight(), before))
        self.assertEqual(calls, ["legacy"])

    def test_actual_converted_workspace_chunk_backward_matches_full_summary_adjoint(self):
        # This is a tiny actual workspace constructor, not a decoder or brain.
        source = M.GlobalWorkspace(2, 4, iterations=1)
        source.query_chunk_slots = 2
        source.eval()
        built = F.build_ultra_native_tree(source, owner_id="fixture:workspace")
        self.addCleanup(built.close)
        workspace = built.module
        workspace.eval()
        values = torch.tensor([[[0.2, -0.3], [0.4, 0.1]]], requires_grad=True)
        reference = values.detach().clone().requires_grad_(True)
        expected = workspace._ordered_summary(reference, None)
        actual = workspace.summarize(values)
        torch.testing.assert_close(actual, expected)
        derivative = torch.tensor([[0.3, -0.7]])
        actual.backward(derivative)
        expected.backward(derivative)
        torch.testing.assert_close(values.grad, reference.grad, rtol=1e-5, atol=1e-6)
        self.assertEqual(workspace.last_chunk_backward_mode, "exact-ultra-packed-transaction")

    def test_actual_workspace_training_defers_every_owner_across_all_chunks(self):
        source = M.GlobalWorkspace(2, 4, iterations=1)
        source.query_chunk_slots = 1
        built = F.build_ultra_native_tree(source, owner_id="fixture:workspace-learn")
        self.addCleanup(built.close)
        workspace = built.module
        workspace.train()
        owners = workspace.__dict__["_ultra_native_owner_registry"]
        before = {id(item): item.get_extra_state() for item in owners}
        revisions = []
        original = workspace._summary_chunk
        def observed(*args, **kwargs):
            revisions.append(tuple(item.revision for item in owners))
            return original(*args, **kwargs)
        workspace._summary_chunk = observed
        values = torch.tensor([[[0.2, -0.3], [0.4, 0.1]]], requires_grad=True)
        summary = workspace.summarize(values)
        summary.sum().backward()
        self.assertTrue(revisions)
        self.assertTrue(all(all(revision == 0 for revision in chunk) for chunk in revisions))
        self.assertTrue(all(item.revision == 1 for item in owners))
        self.assertEqual(workspace.last_chunk_backward_mode, "exact-ultra-packed-transaction")
        self.assertTrue(any(item.get_extra_state() != before[id(item)] for item in owners))

    def test_workspace_over_legacy_scratch_cutoff_stays_exact_or_pauses(self):
        ledger = Ledger()
        source = M.GlobalWorkspace(2, 4, iterations=1).eval()
        source.query_chunk_slots = 2
        built = F.build_ultra_native_tree(source, owner_id="fixture:workspace-large-boundary", resources=ledger.hooks())
        self.addCleanup(built.close)
        workspace = built.module
        # A real additional packed operator raises the complete registered
        # closure above the legacy 65536 cutoff. It need not execute to be
        # included in admission of this owner's atomic learning boundary.
        spare = owner("fixture:spare", shape=(257, 256), resources=ledger.hooks())
        self.addCleanup(spare.close)
        workspace.spare = U.UltraPackedLinear(spare)
        workspace.__dict__["_ultra_native_owner_registry"] += (spare,)
        self.assertGreater(L.ultra_learning_synapses((workspace,)), 65536)
        values = torch.tensor([[[0.2, -0.3], [0.4, 0.1]]], requires_grad=True)
        workspace.summarize(values).sum().backward()
        self.assertEqual(workspace.last_chunk_backward_mode, "exact-ultra-packed-transaction")
        before = tuple(item.get_extra_state() for item in workspace.__dict__["_ultra_native_owner_registry"])
        ledger.fail_label = "deferred loss-gradient"
        with self.assertRaises(MemoryError):
            workspace.summarize(values.detach().clone().requires_grad_(True)).sum().backward()
        self.assertEqual(workspace.last_chunk_backward_mode, "exact-ultra-packed-transaction")
        self.assertEqual(tuple(item.get_extra_state() for item in workspace.__dict__["_ultra_native_owner_registry"]), before)

    def test_transient_component_cleanup_error_reports_whole_step_rollback(self):
        ledger = Ledger()
        canonical = owner(resources=ledger.hooks())
        self.addCleanup(canonical.close)
        tree = registered(U.UltraPackedLinear(canonical))
        before = canonical.get_extra_state()
        ledger.fail_release_label, ledger.release_failures_left = "immutable forward contacts", 1
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            with M.packed_online_step((tree,)):
                graph = tree[0](torch.ones((1, 1)))
                graph.backward()
        self.assertFalse(raised.exception.committed)
        self.assertEqual(canonical.get_extra_state(), before)
        self.assertNotIn("_ultra_native_gradient_consumer", canonical.__dict__)
        del graph
        gc.collect()
        canonical.retry_retired_leases()
        self.assertEqual(len(ledger.held), 1)

    def test_final_rollback_lease_cleanup_error_preserves_committed_step(self):
        ledger = Ledger()
        canonical = owner(resources=ledger.hooks())
        self.addCleanup(canonical.close)
        tree = registered(U.UltraPackedLinear(canonical))
        ledger.fail_release_label, ledger.release_failures_left = "multi-owner learning rollback", 1
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            with M.packed_online_step((tree,)):
                graph = tree[0](torch.ones((1, 1)))
                graph.backward()
        self.assertTrue(raised.exception.committed)
        self.assertEqual(canonical.revision, 1)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 1)
        self.assertNotIn("_ultra_native_deferred_step", canonical.__dict__)
        canonical.retry_retired_leases()
        del graph
        gc.collect()
        self.assertEqual(len(ledger.held), 1)

    def test_deferred_admission_fences_cross_owner_close_before_any_derivative(self):
        ledger = Ledger()
        first = owner("fixture:a", resources=ledger.hooks())
        second = owner("fixture:b", resources=ledger.hooks())
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        tree = registered(U.UltraPackedLinear(first), U.UltraPackedLinear(second))
        calls = []
        def callback(label):
            if "deferred loss-gradient" in label:
                ledger.callback = None
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    second.close()
                calls.append("blocked")
        ledger.callback = callback
        with M.packed_online_step((tree,)):
            self.assertEqual(first.revision, 0)
        self.assertEqual(calls, ["blocked"])
        self.assertFalse(second._closed)

    def test_deferred_public_controls_are_rejected_before_mutation(self):
        canonical = owner()
        self.addCleanup(canonical.close)
        tree = registered(U.UltraPackedLinear(canonical))
        before = canonical.get_extra_state()
        with M.packed_online_step((tree,)):
            for action in (canonical.close, lambda: canonical.set_extra_state(before),
                           lambda: canonical.configure_packed_stability(enabled=True, strength=0.025),
                           lambda: canonical.train(False)):
                with self.assertRaisesRegex(RuntimeError, "forbids"):
                    action()
        self.assertEqual(canonical.get_extra_state(), before)


if __name__ == "__main__":
    unittest.main()
