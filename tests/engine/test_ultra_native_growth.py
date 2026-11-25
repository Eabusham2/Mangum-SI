"""Tiny actual native components and constructor-free decoder growth methods."""
from __future__ import annotations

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
PACKAGE = "owned_ultra_native_growth_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
F = importlib.import_module(PACKAGE + ".ultra_native_factory")
G = importlib.import_module(PACKAGE + ".ultra_native_growth")
M = importlib.import_module(PACKAGE + ".model")
U = importlib.import_module(PACKAGE + ".ultra_torch")
R = importlib.import_module(PACKAGE + ".ultra_native_runtime")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
C = importlib.import_module(PACKAGE + ".ultra_native_checkpoint")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
O = importlib.import_module(PACKAGE + ".optimizers")
I = importlib.import_module(PACKAGE + ".generation_invocation")
B = importlib.import_module(PACKAGE + ".ultra_native_construction")
SP = importlib.import_module(PACKAGE + ".spiking")
V = importlib.import_module(PACKAGE + ".vsa")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")


class Ledger:
    def __init__(self):
        self.number, self.held, self.calls = 0, {}, []
        self.callback = self.deny = None
        self.fail_release = None

    def reserve(self, size, label):
        self.calls.append((size, label))
        if self.callback is not None: self.callback(size, label)
        if self.deny is not None and self.deny in label: raise MemoryError("injected growth admission denial")
        self.number += 1
        self.held[self.number] = (size, label)
        return self.number

    def release(self, token):
        if token not in self.held: raise AssertionError("growth charge released twice")
        if self.fail_release is not None and self.fail_release in self.held[token][1]:
            raise OSError("injected growth cleanup fault")
        del self.held[token]

    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


def source_fixture(seed=7):
    # Never invokes OmniDecoder.__init__. Only tiny real embedding/projection
    # leaves and newly requested expert/block components are constructed.
    decoder = object.__new__(M.OmniDecoder)
    nn.Module.__init__(decoder)
    decoder.config = M.OmniConfig(seed=seed, vocab_size=4, max_seq_len=8, d_model=4, n_heads=2,
                                 n_layers=0, d_ff=8, idea_dim=4)
    decoder.native_core_pager = None
    decoder.embedding = M.PackedAdaptiveTernaryEmbedding(4, 4, padding_idx=0, initial_level=0)
    decoder.experts, decoder.expert_prototypes, decoder.blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
    decoder.last_generation_cache_mode = "not-started"
    root = nn.Module()
    root.primary = root.alias = decoder
    root.sibling = M.PackedAdaptiveBitLinear(4, 4)
    return root


class UltraNativeGrowthCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        self.ledger = Ledger()
        self.built = F.build_ultra_native_tree(source_fixture(), owner_id="fixture:growth", resources=self.ledger.hooks())
        self.addCleanup(self.built.close)
        self.decoder = self.built.module.primary

    def states(self):
        return {owner.owner_id: owner.get_extra_state() for owner in self.built.owners}

    def rng(self): return self.built.registry_domain.generator.get_state().clone()

    def assert_registries(self):
        domain = self.built.registry_domain
        for module in self.built.module.modules():
            self.assertIs(module.__dict__.get(F.REGISTRY_DOMAIN), domain)
            actual = tuple(item for item in module.modules() if isinstance(item, U.UltraTorchMatrixOwner))
            if actual:
                self.assertEqual({id(item) for item in R.ultra_native_owners(module)}, {id(item) for item in actual})
            else:
                self.assertNotIn(F.OWNER_REGISTRY, module.__dict__)

    def test_append_only_growth_preserves_existing_exact_recurrence_family_and_registry(self):
        backend = B.UltraNativeConstruction("fixture:growth-with-router", seed=7, resources=self.ledger.hooks(), auxiliary_budget_bytes=8192)
        self.addCleanup(backend.close)
        def source():
            root = source_fixture(); root.router = SP.AssociativeSpikingRouter(4, 3); return root
        built = backend.build(source); self.addCleanup(built.close)
        recurrence = built.module.router.synapses
        before = recurrence.generation_signature()
        with built.quiescent_growth(): built.module.primary.grow_expert()
        self.assertEqual(recurrence.generation_signature(), before)
        self.assertEqual(built.recurrence_owners, (recurrence,))
        self.assertEqual(built.module.__dict__[F.RECURRENCE_REGISTRY], (recurrence,))
        self.assertNotIn(F.RECURRENCE_REGISTRY, built.module.primary.experts[0].__dict__)
        built.registry_domain._current()
        with torch.no_grad(): built.module.router.route(torch.ones(4), steps=2, learn=True)

    def test_real_execution_read_blocks_growth_upgrade_and_binding_invalidates_after_growth(self):
        domain = self.built.registry_domain; binding = domain.execution_binding()
        with domain.execution_read(kind="forward"):
            with self.assertRaisesRegex(RuntimeError, "read-to-write"):
                with self.built.quiescent_growth(): pass
        with domain.slow_transaction():
            with domain.execution_write(kind="learning"):
                with self.assertRaises(RuntimeError):
                    with self.built.quiescent_growth(): pass
            with self.built.quiescent_growth(): self.decoder.grow_expert()
        with self.assertRaisesRegex(RuntimeError, "rebind or rebase"): domain.validate_execution_binding(binding)

    def test_append_growth_retains_substrate_and_cortical_control_families_without_transfer(self):
        backend = B.UltraNativeConstruction("fixture:growth-all-families", seed=7, resources=self.ledger.hooks(), auxiliary_budget_bytes=8192)
        self.addCleanup(backend.close)
        def source():
            root = source_fixture()
            root.memory = backend.construct_substrate(V.NeuralSubstrate, (16,), {})
            root.cortex = backend.construct_cortical_region(1)
            return root
        built = backend.build(source); self.addCleanup(built.close)
        memories, controls, regions = built.substrate_owners, built.cortical_owners, built.cortical_regions
        before = tuple(owner.generation_signature() for owner in (*memories, *controls))
        with built.quiescent_growth(): built.module.primary.grow_expert()
        self.assertEqual((built.substrate_owners, built.cortical_owners, built.cortical_regions), (memories, controls, regions))
        self.assertEqual(tuple(owner.generation_signature() for owner in (*memories, *controls)), before)
        self.assertEqual(built.module.__dict__[F.SUBSTRATE_REGISTRY], memories)
        self.assertEqual(built.module.__dict__[F.CORTICAL_REGISTRY], controls)
        built.registry_domain._current()

    def test_actual_paged_expert_and_depth_growth_construct_direct26_in_same_pool_without_legacy_initializers(self):
        temporary = tempfile.TemporaryDirectory(prefix="ultra-direct-paged-growth-")
        self.addCleanup(temporary.cleanup)
        pool = P.UltraPagePool(Path(temporary.name).resolve() / "pages", "growth:pool", page_bytes=33,
            cache_bytes=99, resources=self.ledger.hooks())
        self.addCleanup(pool.close)
        backend = B.UltraNativeConstruction("fixture:paged-growth", seed=7, resources=self.ledger.hooks(),
            page_pool=pool, auxiliary_budget_bytes=8192)
        self.addCleanup(backend.close)
        built = backend.build(source_fixture); self.addCleanup(built.close)
        before_rng = torch.random.get_rng_state().clone()
        with patch.object(M.PackedAdaptiveBitLinear, "__init__", side_effect=AssertionError("legacy16 constructor forbidden")), \
             patch.object(M.PackedAdaptiveTernaryEmbedding, "__init__", side_effect=AssertionError("legacy16 embedding forbidden")):
            with built.quiescent_growth():
                built.module.primary.grow_expert(torch.tensor([1., -1., 0., 0.]))
                built.module.primary.grow_depth(1)
        self.assertTrue(all(owner.activity_state_format == "paged-integer-v3" and owner.paged_state_pool is pool for owner in built.owners))
        hidden = torch.ones(1, 2, 4)
        with torch.no_grad():
            self.assertTrue(torch.equal(built.module.primary.experts[0](hidden), torch.zeros_like(hidden)))
            self.assertTrue(torch.equal(built.module.primary.blocks[0](hidden), hidden))
        self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))
        built.registry_domain._current()

    def test_direct_source_postpublication_cleanup_failure_retires_unadopted_tree_and_keeps_parent_rng(self):
        before, rng, held = self.states(), self.rng(), dict(self.ledger.held)
        self.ledger.fail_release = "direct source packed-build scratch envelope"
        try:
            with self.assertRaises(C.UltraNativeCheckpointCleanupError) as caught:
                with self.built.quiescent_growth(): self.decoder.grow_expert()
            self.assertFalse(caught.exception.committed)
            self.assertIs(caught.exception.retirement_owner, self.built)
        finally: self.ledger.fail_release = None
        self.assertEqual(self.states(), before); self.assertTrue(torch.equal(rng, self.rng()))
        self.assertEqual(self.decoder.expert_count, 0)
        self.built.retry_cleanup(); self.assertEqual(self.ledger.held, held)

    def test_native_expert_growth_preserves_old_state_aliases_and_zero_residual_with_real_route(self):
        before, old_owners = self.states(), tuple(self.built.owners)
        sibling = tuple(R.ultra_native_owners(self.built.module.sibling))
        signature = R.ultra_generation_signature(self.decoder)
        global_rng = torch.get_rng_state().clone()
        with self.built.quiescent_growth():
            index = self.decoder.grow_expert(torch.tensor([1.0, -1.0, 0.1, 0.0]))
        self.assertEqual(index, 0)
        self.assertIs(self.built.module.primary, self.built.module.alias)
        self.assertIsInstance(self.decoder.experts[0], M.TernaryExpert)
        self.assertIsInstance(self.decoder.experts[0].network.down, U.UltraPackedLinear)
        self.assertEqual([self.decoder.expert_prototypes[0].owner.matrix.contact(0, column).sign
                          for column in range(4)], [1, -1, 0, 0])
        with torch.no_grad():
            self.assertTrue(torch.equal(self.decoder.experts[0](torch.ones((1, 2, 4))), torch.zeros((1, 2, 4))))
        self.assertTrue(any(self.decoder.experts[0].network.up.owner.matrix.contact(row, column).sign
                            for row in range(32) for column in range(4)))
        self.assertEqual({owner.owner_id: owner.get_extra_state() for owner in old_owners}, before)
        self.assertEqual(tuple(R.ultra_native_owners(self.built.module.sibling)), sibling)
        self.assertNotEqual(signature, R.ultra_generation_signature(self.decoder))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        self.assertEqual(self.built.registry_domain.mutation_revision, 1)
        self.assertGreater(len(self.built.owners), len(old_owners))
        self.assert_registries()

    def test_native_depth_growth_adds_actual_zero_residual_blocks_without_changing_config_or_old_owners(self):
        before, old = self.states(), tuple(self.built.owners)
        config = self.decoder.config.to_dict()
        hidden = torch.tensor([[[1.0, 0.25, -0.5, 0.75], [0.5, -0.25, 0.75, 1.0]]])
        with self.built.quiescent_growth():
            self.assertEqual(self.decoder.grow_depth(2), [0, 1])
        for block in self.decoder.blocks:
            self.assertIsInstance(block, M.DecoderBlock)
            self.assertIsInstance(block.attention.output, U.UltraPackedLinear)
            with torch.no_grad(): self.assertTrue(torch.equal(block(hidden), hidden))
        self.assertEqual(self.decoder.config.to_dict(), config)
        self.assertEqual({owner.owner_id: owner.get_extra_state() for owner in old}, before)
        self.assert_registries()

    def test_owned_rng_is_reproducible_and_never_changes_global_rng_or_other_domain(self):
        other = F.build_ultra_native_tree(source_fixture(), owner_id="fixture:other-growth", resources=self.ledger.hooks())
        self.addCleanup(other.close)
        other_before = other.registry_domain.generator.get_state().clone()
        global_rng = torch.get_rng_state().clone()
        with self.built.quiescent_growth(): self.decoder.grow_expert()
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(other_before, other.registry_domain.generator.get_state()))
        with other.quiescent_growth(): other.module.primary.grow_expert()
        left = self.decoder.experts[0].network.up.owner.matrix.snapshot()
        right = other.module.primary.experts[0].network.up.owner.matrix.snapshot()
        self.assertEqual(left, right)
        self.assertEqual(self.decoder.expert_prototypes[0].owner.matrix.snapshot(),
                         other.module.primary.expert_prototypes[0].owner.matrix.snapshot())

    def test_adoption_failure_and_cancellation_keep_closure_charges_and_canonical_rng(self):
        before, rng, held = self.states(), self.rng(), dict(self.ledger.held)
        experts, blocks = self.decoder.experts._modules, self.decoder.blocks._modules
        self.ledger.deny = "atomic adopted subtree registries"
        try:
            with self.built.quiescent_growth(), self.assertRaises(MemoryError): self.decoder.grow_expert()
        finally: self.ledger.deny = None
        self.assertEqual(self.states(), before)
        self.assertIs(self.decoder.experts._modules, experts)
        self.assertIs(self.decoder.blocks._modules, blocks)
        self.assertTrue(torch.equal(rng, self.rng()))
        self.assertEqual(self.ledger.held, held)
        cancelled = False
        def cancel(_size, label):
            nonlocal cancelled
            if "direct source metadata envelope" in label: cancelled = True
        self.ledger.callback = cancel
        try:
            with self.built.quiescent_growth(cancelled=lambda: cancelled), self.assertRaises(InterruptedError):
                self.decoder.grow_depth(1)
        finally: self.ledger.callback = None
        self.assertEqual(self.states(), before)
        self.assertEqual(self.ledger.held, held)
        self.assertTrue(torch.equal(rng, self.rng()))
        self.assertEqual(self.built.registry_domain.mutation_revision, 0)

    def test_growth_callback_cannot_inherit_boundary_authority_for_recursive_growth(self):
        attempted = []
        def reenter(_size, label):
            if not attempted and "staged native expert source" in label:
                attempted.append(True)
                with self.assertRaisesRegex(RuntimeError, "non-reentrant"):
                    self.decoder.grow_depth(1)
        self.ledger.callback = reenter
        try:
            with self.built.quiescent_growth(): self.decoder._grow_expert_impl()
        finally: self.ledger.callback = None
        self.assertTrue(attempted)
        self.assertEqual((len(self.decoder.experts), len(self.decoder.blocks)), (1, 0))

    def test_resource_callback_new_old_owner_work_is_not_overwritten_or_adopted(self):
        old = self.decoder.embedding.owner
        rng, held = self.rng(), dict(self.ledger.held)
        changed = False
        def change(_size, label):
            nonlocal changed
            if not changed and "staged native expert source" in label:
                changed = True
                old.configure_packed_stability(enabled=True, strength=0.125)
        self.ledger.callback = change
        try:
            with self.built.quiescent_growth(), self.assertRaisesRegex(F.UltraNativeFactoryError, "changed"):
                self.decoder.grow_expert()
        finally: self.ledger.callback = None
        self.assertEqual(old._packed_stability_strength, 0.5)
        self.assertEqual(len(self.decoder.experts), 0)
        self.assertTrue(torch.equal(rng, self.rng()))
        self.assertEqual(self.ledger.held, held)

    def test_required_host_boundary_generation_frames_deferred_work_and_legacy_pager_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, "quiescent_growth"):
            self.decoder.grow_expert()
        frame = I.GenerationInvocation((("decoder", self.decoder),))
        with self.built.quiescent_growth(), frame.activate(), self.assertRaisesRegex(RuntimeError, "generation invocation"):
            self.decoder.grow_expert()
        owner = self.decoder.embedding.owner
        owner.__dict__["_ultra_native_deferred_step"] = object()
        try:
            with self.built.quiescent_growth(), self.assertRaisesRegex(C.UltraNativeCheckpointError, "deferred"):
                self.decoder.grow_expert()
        finally: owner.__dict__.pop("_ultra_native_deferred_step")
        self.decoder.native_core_pager = object()
        try:
            with self.built.quiescent_growth(), self.assertRaisesRegex(G.UltraNativeGrowthError, "NativeCorePager"):
                self.decoder.grow_depth(1)
        finally: self.decoder.native_core_pager = None

    def test_all_existing_snapshot_paths_refuse_old_topology_after_growth(self):
        with tempfile.TemporaryDirectory(prefix="ultra-growth-checkpoint-") as directory:
            store = S.UltraStateStore(Path(directory).resolve() / "state", "growth:fixture", chunk_bytes=32)
            self.addCleanup(store.close)
            checkpoint = C.UltraNativeCheckpoint(self.built.module, store)
            self.addCleanup(checkpoint.close)
            checkpoint.save(0)
            rollback = O.PackedMutationSnapshot.capture((self.decoder,), reserve=lambda _size: None)
            self.addCleanup(rollback.close)
            with self.built.quiescent_growth(): self.decoder.grow_expert()
            current = self.states()
            with self.assertRaises(C.UltraNativeCheckpointError): checkpoint.restore()
            with self.assertRaises(C.UltraNativeCheckpointError): rollback.restore()
            self.assertEqual(self.states(), current)

    def test_adopted_owner_and_auxiliary_lifetimes_remain_charged_until_root_close(self):
        with self.built.quiescent_growth(): self.decoder.grow_depth(1)
        new_owners = tuple(self.built.owners)
        self.assertTrue(self.ledger.held)
        self.assertGreater(self.built.inventory()["auxiliaryBufferBytes"], 0)
        self.built.close()
        self.assertFalse(self.ledger.held)
        self.assertTrue(all(owner._closed for owner in new_owners))

    def test_scoped_native_initializers_cover_linear_embedding_and_conv_without_global_draws(self):
        global_rng = torch.get_rng_state().clone()
        private = torch.Generator().manual_seed(123)
        with M.native_packed_initialization(private):
            leaves = (M.PackedAdaptiveBitLinear(2, 2), M.PackedAdaptiveTernaryEmbedding(2, 2),
                      M.PackedAdaptiveBitConv1d(1, 1, 2))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        self.assertTrue(all(item._packed_forward_weight.numel() for item in leaves))
        legacy_before = torch.get_rng_state().clone()
        M.PackedAdaptiveBitLinear(2, 2)
        self.assertFalse(torch.equal(legacy_before, torch.get_rng_state()))

    def test_committed_source_retirement_fault_does_not_repeat_growth_and_is_retryable(self):
        self.ledger.fail_release = "staged native expert source"
        try:
            with self.built.quiescent_growth(), self.assertRaises(C.UltraNativeCheckpointCleanupError) as failure:
                self.decoder.grow_expert()
            self.assertTrue(failure.exception.committed)
            self.assertIs(failure.exception.retirement_owner, self.built)
            self.assertEqual(len(self.decoder.experts), 1)
            with self.assertRaises(C.UltraNativeCheckpointCleanupError) as again:
                self.built.retry_cleanup()
            self.assertTrue(again.exception.committed)
        finally: self.ledger.fail_release = None
        self.built.retry_cleanup()
        self.assertEqual(len(self.decoder.experts), 1)
        self.assert_registries()

    def test_uncommitted_candidate_retirement_fault_retains_new_lifetime_until_retry(self):
        held, rng = dict(self.ledger.held), self.rng()
        self.ledger.deny = "atomic adopted subtree registries"
        self.ledger.fail_release = "Torch packed authority and integer eligibility"
        try:
            with self.built.quiescent_growth(), self.assertRaises(C.UltraNativeCheckpointCleanupError) as failure:
                self.decoder.grow_expert()
            self.assertFalse(failure.exception.committed)
            self.assertIs(failure.exception.retirement_owner, self.built)
            self.assertEqual(len(self.decoder.experts), 0)
            self.assertTrue(torch.equal(rng, self.rng()))
        finally:
            self.ledger.deny = self.ledger.fail_release = None
        self.built.retry_cleanup()
        self.assertEqual(self.ledger.held, held)

    def test_known_cached_operation_arm_requires_retiring_that_authority_before_growth(self):
        cached = importlib.import_module(PACKAGE + ".cached_decoder_execution")
        controller = cached.CachedDecoderExecution("growth:cached-fixture", object())
        controller._phase = "armed"
        cached.bind_cached_decoder(self.decoder, controller)
        with self.built.quiescent_growth(), self.assertRaisesRegex(G.UltraNativeGrowthError, "retained-operation"):
            self.decoder.grow_expert()
        self.assertEqual(len(self.decoder.experts), 0)


if __name__ == "__main__": unittest.main()
