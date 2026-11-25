"""Typed slow rollback with actual tiny modules and a constructor-free host.

No AdaptiveBrain/OmniDecoder constructor, saved instance or training corpus is
used. These tests do not enable the pending real slow host/growth integration.
"""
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
PACKAGE = "owned_ultra_slow_integrity_fixture"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
A = importlib.import_module(PACKAGE + ".ultra_slow_state_snapshot")
B = importlib.import_module(PACKAGE + ".ultra_native_construction")
M = importlib.import_module(PACKAGE + ".model")
S = importlib.import_module(PACKAGE + ".spiking")
O = importlib.import_module(PACKAGE + ".optimizers")
R = importlib.import_module(PACKAGE + ".recent_token_activity")
L = importlib.import_module(PACKAGE + ".slow_state_snapshot")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
G = importlib.import_module(PACKAGE + ".ultra_native_cortical_learning")
H = importlib.import_module(PACKAGE + ".ultra_slow_host")
I = importlib.import_module(PACKAGE + ".generation_invocation")


class UltraSlowDeviceRecoveryIdentityCases(unittest.TestCase):
    def test_cpu_recovery_uses_snapshot_identity_not_mapping_equality(self):
        snapshot = A.UltraSlowStateSnapshot()
        other = A.UltraSlowStateSnapshot()
        self.assertEqual(dict(snapshot), dict(other))
        with A._device_recovery_scope(snapshot, {}):
            self.assertNotEqual(snapshot, other)


class Ledger:
    def __init__(self): self.held, self.number, self.callback, self.deny, self.fail_release = {}, 0, None, None, None
    def reserve(self, size, purpose):
        if self.callback: self.callback(size, purpose)
        if self.deny and self.deny in purpose: raise MemoryError("fixture refused slow admission")
        self.number += 1; self.held[self.number] = size, purpose; return self.number
    def release(self, token):
        if token not in self.held: raise AssertionError("slow charge released twice")
        if self.fail_release and self.fail_release in self.held[token][1]: raise OSError("fixture slow retirement fault")
        del self.held[token]
    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


def source():
    root = nn.Module()
    decoder = M.OmniDecoder.__new__(M.OmniDecoder); nn.Module.__init__(decoder)
    decoder.config = M.OmniConfig(seed=17, vocab_size=4, max_seq_len=8, d_model=4, n_heads=2, n_layers=0, d_ff=8, idea_dim=4)
    decoder.native_core_pager = None
    decoder.embedding = M.PackedAdaptiveTernaryEmbedding(4, 4, padding_idx=0, initial_level=0)
    decoder.experts, decoder.expert_prototypes, decoder.blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
    decoder.last_generation_cache_mode = "not-started"
    root.decoder, root.memory_bridge, root.idea_adapter = decoder, M.PackedAdaptiveBitLinear(4, 4), M.PackedAdaptiveBitLinear(4, 4)
    root.router = S.AssociativeSpikingRouter(4, 3)
    return root


class Host:
    """Only the actual slow control fields, not a fabricated brain model."""
    def __init__(self, result):
        self.decoder, self.memory_bridge, self.idea_adapter, self.router = (
            result.module.decoder, result.module.memory_bridge, result.module.idea_adapter, result.module.router)
        self._optimizer, self._optimizer_offloaded, self._optimizer_scratch_pointer = O.PackedOnlyOptimizer(), False, None
        self.slow_anchors, self.slow_importance, self._connected_regions = {}, {}, None
        self.counters = {"experiences": 1, "training_steps": 0, "plasticity_events": 2}
        self.recent_token_context = [1, 2, 3]
        self.recent_token_activity = R.RecentTokenActivity([{"tokenCount": 3, "afterimageId": "fast:admitted"}])
        self.current_context = {"tokenCount": 3, "recentTokenCount": 3, "tokenHash": "h", "updatedAt": "2026-10-26"}
        self.novelty_streak, self.growth_pause = 2, None
        self.fast_substrate = {"admittedExperiences": ["already here"]}
        self.working_memory = ["already admitted"]
    def modules(self, *, full=False):
        result = {"decoder": self.decoder, "memory_bridge": self.memory_bridge, "idea_adapter": self.idea_adapter}
        if full: result["router"] = self.router
        return result


class UltraSlowCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ultra-slow-typed-")
        self.directory, self.ledger = Path(self.temp.name).resolve(), Ledger()
        self.backends, self.results, self.snapshots, self.pools = [], [], [], []
        self.addCleanup(self.cleanup)
    def cleanup(self):
        self.ledger.callback = self.ledger.deny = self.ledger.fail_release = None
        for snapshot in reversed(self.snapshots): snapshot.retry_cleanup(); snapshot.close()
        for result in reversed(self.results): result.close()
        for backend in reversed(self.backends): backend.retry_cleanup(); backend.close()
        for pool in reversed(self.pools): pool.retry_cleanup(); pool.close()
        self.assertEqual(self.ledger.held, {})
        self.temp.cleanup()
    def host(self, *, paged=False, cortical=False):
        pool = None
        if paged:
            pool = P.UltraPagePool(self.directory / ("pool" + str(len(self.pools))), "slow:brain", page_bytes=33,
                cache_bytes=99, max_metadata_bytes=1024 * 1024, resources=self.ledger.hooks()); self.pools.append(pool)
        backend = B.UltraNativeConstruction("slow:" + str(len(self.backends)), seed=17, resources=self.ledger.hooks(),
            page_pool=pool, auxiliary_budget_bytes=4096)
        self.backends.append(backend)
        def build():
            root = source()
            if cortical: root.decoder.cortex = backend.construct_cortical_region(1)
            return root
        result = backend.build(build); self.results.append(result)
        return Host(result), result
    def capture(self, host, *, full=False, **kwargs):
        snapshot = A.UltraSlowStateSnapshot.capture(host, modules=host.modules(full=full),
            resources=self.ledger.hooks(), directory=self.directory, **kwargs)
        self.snapshots.append(snapshot); return snapshot
    @staticmethod
    def neural(host):
        result = []
        for root in host.modules().values():
            for owner in root.__dict__.get("_ultra_native_owner_registry", ()):
                value = owner.get_extra_state()
                try:
                    # Bounded semantic data suitable for both resident and paged fixtures.
                    result.append((owner.owner_id, tuple(owner.matrix.contact(row, column).weight
                        for row in range(owner.matrix.rows) for column in range(owner.matrix.columns)), owner.scale, owner.learning_rate))
                finally: P.release_snapshot_readers(value)
        return tuple(result)
    @staticmethod
    def mutate(host, domain):
        owner = host.memory_bridge.owner
        owner.learn_from_gradient(torch.ones(1, 4), torch.full((1, 4), -100.), use_bias=owner.bias_matrix is not None)
        host.counters["training_steps"] += 5; host.novelty_streak += 3
        host.recent_token_context = [8, 9]
        host.recent_token_activity = R.RecentTokenActivity([{"tokenCount": 2, "afterimageId": "slow:temporary"}])
        host.current_context = {"tokenCount": 2, "tokenHash": "later", "updatedAt": "later"}
        host.decoder.eval()
        torch.randint(0, 1000, (17,), generator=domain.generator)

    def test_fixed_slow_restore_preserves_fast_admission_and_restores_actual_weights_controls_and_private_rng(self):
        host, result = self.host()
        before, controls = self.neural(host), A._clone(A._controls(host))
        private = result.registry_domain.generator.get_state().clone()
        snapshot = self.capture(host)
        self.assertEqual(snapshot["module_scope"], tuple(host.modules()))
        self.mutate(host, result.registry_domain)
        host.fast_substrate["admittedExperiences"].append("new fast fact")
        host.working_memory.append("new fast activity")
        self.assertNotEqual(self.neural(host), before)
        snapshot.restore(host)
        self.assertEqual(self.neural(host), before)
        self.assertEqual(A._controls(host), controls)
        self.assertTrue(host.decoder.training)
        self.assertTrue(torch.equal(result.registry_domain.generator.get_state(), private))
        self.assertEqual(host.fast_substrate["admittedExperiences"], ["already here", "new fast fact"])
        self.assertEqual(host.working_memory, ["already admitted", "new fast activity"])
        self.mutate(host, result.registry_domain); snapshot.restore(host)
        self.assertEqual(self.neural(host), before)

    def test_actual_expert_growth_rolls_back_maps_neural_controls_rng_and_owned_registry_in_one_boundary(self):
        host, result = self.host(); domain = result.registry_domain
        before, old_owners, old_rng = self.neural(host), result.owners, domain.generator.get_state().clone()
        old_buffers, old_metadata = result._buffer_leases, result._metadata_leases
        with domain.slow_transaction():
            snapshot = self.capture(host, full=True, allow_growth=True)
            old_binding = domain.execution_binding()
            self.mutate(host, domain)
            with result.quiescent_growth(): host.decoder.grow_expert(torch.ones(4))
            grown = tuple(owner for owner in result.owners if owner not in old_owners)
            self.assertEqual(host.decoder.expert_count, 1)
            snapshot.restore(host)
            self.assertEqual(host.decoder.expert_count, 0)
            self.assertEqual(self.neural(host), before)
            self.assertEqual(result.owners, old_owners)
            self.assertEqual(result._buffer_leases, old_buffers); self.assertEqual(result._metadata_leases, old_metadata)
            self.assertTrue(all(owner._closed for owner in grown))
            self.assertTrue(torch.equal(domain.generator.get_state(), old_rng))
            self.assertEqual(domain.mutation_revision, 2)
            with self.assertRaisesRegex(RuntimeError, "rebind or rebase"): domain.validate_execution_binding(old_binding)
            domain._current()
            # The same retained snapshot can roll back a second logical retry;
            # no previous, already released registry charge is re-adopted.
            with result.quiescent_growth(): host.decoder.grow_expert(torch.ones(4))
            snapshot.restore(host)
            self.assertEqual(host.decoder.expert_count, 0)
            self.assertEqual(domain.mutation_revision, 4)
        self.assertTrue(snapshot.inventory()["growthRollbackImplemented"])

    def test_neural_and_topology_publication_failure_restores_entire_prepublication_grown_state(self):
        host, result = self.host(); domain = result.registry_domain
        with domain.slow_transaction():
            snapshot = self.capture(host, allow_growth=True)
            with result.quiescent_growth(): host.decoder.grow_expert()
            self.mutate(host, domain)
            old_owners, before, rng, epoch = result.owners, self.neural(host), domain.generator.get_state().clone(), domain.mutation_revision
            original = A._SlowPublication.apply
            def failure(plan): original(plan); raise RuntimeError("fixture topology publication fault")
            with patch.object(A._SlowPublication, "apply", failure):
                with self.assertRaisesRegex(RuntimeError, "topology publication"): snapshot.restore(host)
            self.assertEqual(host.decoder.expert_count, 1); self.assertEqual(result.owners, old_owners)
            self.assertEqual(self.neural(host), before); self.assertEqual(domain.mutation_revision, epoch)
            self.assertTrue(torch.equal(domain.generator.get_state(), rng)); domain._current()
            snapshot.restore(host); self.assertEqual(host.decoder.expert_count, 0)

    def test_actual_native_depth_growth_and_auxiliary_leases_roll_back_without_reinitializing_old_owners(self):
        host, result = self.host(); domain = result.registry_domain
        with domain.slow_transaction():
            snapshot = self.capture(host, allow_growth=True)
            owners, buffers, metadata = result.owners, result._buffer_leases, result._metadata_leases
            with result.quiescent_growth(): self.assertEqual(host.decoder.grow_depth(2), [0, 1])
            self.assertEqual(len(host.decoder.blocks), 2)
            removed = tuple(owner for owner in result.owners if owner not in owners)
            snapshot.restore(host)
            self.assertEqual(len(host.decoder.blocks), 0); self.assertEqual(result.owners, owners)
            self.assertEqual(result._buffer_leases, buffers); self.assertEqual(result._metadata_leases, metadata)
            self.assertTrue(all(owner._closed for owner in removed)); domain._current()

    def test_selected_native_decoder_cortical_controls_join_actual_learning_growth_and_slow_rollback(self):
        host, result = self.host(cortical=True); domain = result.registry_domain
        region = host.decoder.cortex; controls = region.control_owner
        original, owner_identity = controls.get_extra_state(), id(controls)
        with domain.slow_transaction():
            snapshot = self.capture(host, allow_growth=True)
            sequence = None
            try:
                with M.packed_online_step((host.decoder,), max_scratch_synapses=100):
                    sequence = region.sequence(torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64),
                        learning=G.current_cortical_learning(region))
                    sequence.output.sum().backward()
            finally:
                if sequence is not None: sequence.close(); sequence.cursor.close()
            self.assertNotEqual(controls.get_extra_state(), original)
            with result.quiescent_growth(): host.decoder.grow_expert()
            snapshot.restore(host)
            self.assertEqual(controls.get_extra_state(), original)
            self.assertIs(region.control_owner, controls); self.assertEqual(id(controls), owner_identity)
            self.assertEqual(host.decoder.expert_count, 0)
            self.assertEqual(domain.mutation_revision, 2)

    def host_boundary(self, host):
        host._slow_transaction_modules = host.modules
        host._live_paging_cache_directory = self.directory
        host.resource_policy = types.SimpleNamespace(reserve_spill=lambda _size, _purpose: None)
        host.config = host.decoder.config

    def test_host_boundary_owns_only_active_slow_work_not_the_retained_snapshot_lifetime(self):
        host, result = self.host(cortical=True); self.host_boundary(host)
        snapshot = H.capture(host); self.snapshots.append(snapshot)
        self.assertEqual(result.registry_domain.execution_status()["exclusiveKind"], "slow")
        self.mutate(host, result.registry_domain)
        snapshot.finish_execution()
        self.assertIsNone(result.registry_domain.execution_status()["exclusiveKind"])
        self.assertFalse(snapshot.closed)
        with result.quiescent_growth(): host.decoder.grow_expert()
        H.restore(host, snapshot)
        self.assertEqual(host.decoder.expert_count, 0)
        self.assertIsNone(result.registry_domain.execution_status()["exclusiveKind"])

    def test_host_admission_refuses_active_generation_or_collective_before_any_snapshot_charge(self):
        host, result = self.host(); self.host_boundary(host)
        frame = I.GenerationInvocation((("decoder", host.decoder),))
        held = dict(self.ledger.held)
        with frame.activate(), self.assertRaises(H.NeuralStateResourcePause): H.capture(host)
        host._packed_collective_controller = types.SimpleNamespace(step_id="open:step")
        with self.assertRaises(H.NeuralStateResourcePause): H.capture(host)
        self.assertEqual(self.ledger.held, held)
        self.assertIsNone(result.registry_domain.execution_status()["exclusiveKind"])

    def test_host_growth_preserves_record_cursor_and_input_when_topology_is_deferred(self):
        host, result = self.host(); self.host_boundary(host)
        host.config.growth_patience = 1
        host.ingestion_checkpoints = {"source": {"activeRecordWindowCursor": "original:cursor", "windowOffset": 7}}
        host._allow_substrate_growth = lambda _size: self.fail("record guard must precede allocation or mutation")
        before, streak, owners = A._clone(host.ingestion_checkpoints), host.novelty_streak, result.owners
        prototype = torch.ones(4); original = prototype.clone()
        with self.assertRaises(H.NeuralStateResourcePause) as caught: H.maybe_grow(host, 1., prototype)
        self.assertTrue(caught.exception.status["deferred"])
        self.assertEqual(host.ingestion_checkpoints, before); self.assertEqual(host.novelty_streak, streak)
        self.assertTrue(torch.equal(prototype, original)); self.assertEqual(result.owners, owners)
        self.assertEqual(host.decoder.expert_count, 0)

    def test_topology_registry_admission_denial_keeps_grown_tree_and_rng_then_retry_succeeds(self):
        host, result = self.host(); domain = result.registry_domain
        with domain.slow_transaction():
            snapshot = self.capture(host, allow_growth=True)
            with result.quiescent_growth(): host.decoder.grow_expert()
            before, owners, rng = self.neural(host), result.owners, domain.generator.get_state().clone()
            self.ledger.deny = "replacement retained-layout registry"
            try:
                with self.assertRaises(MemoryError): snapshot.restore(host)
            finally: self.ledger.deny = None
            self.assertEqual(self.neural(host), before); self.assertEqual(result.owners, owners)
            self.assertEqual(host.decoder.expert_count, 1); self.assertEqual(domain.mutation_revision, 1)
            self.assertTrue(torch.equal(domain.generator.get_state(), rng))
            snapshot.restore(host); self.assertEqual(host.decoder.expert_count, 0)

    def test_committed_growth_retirement_fault_keeps_restored_topology_and_retryable_owned_cleanup(self):
        host, result = self.host(); domain = result.registry_domain
        with domain.slow_transaction():
            snapshot = self.capture(host, allow_growth=True)
            with result.quiescent_growth(): host.decoder.grow_expert()
            self.ledger.fail_release = "atomic adopted subtree registries"
            try:
                with self.assertRaises(A.neural.UltraNativeNeuralCleanupError) as caught: snapshot.restore(host)
                self.assertTrue(caught.exception.committed)
                self.assertIs(caught.exception.retirement_owner, snapshot)
            finally: self.ledger.fail_release = None
            self.assertEqual(host.decoder.expert_count, 0); self.assertEqual(domain.mutation_revision, 2)
            self.assertTrue(domain._retired)
            snapshot.retry_cleanup(); self.assertFalse(domain._retired)

    def test_topology_admission_callbacks_cannot_inherit_read_learning_or_growth_authority(self):
        host, result = self.host(); domain = result.registry_domain
        with domain.slow_transaction():
            snapshot = self.capture(host, allow_growth=True)
            with result.quiescent_growth(): host.decoder.grow_expert()
            refusals = []
            def callback(_size, purpose):
                if "replacement retained-layout registry" not in purpose: return
                for context in (domain.execution_read(), domain.execution_write(), result.quiescent_growth()):
                    try:
                        with context: refusals.append(False)
                    except RuntimeError: refusals.append(True)
                with self.assertRaises(RuntimeError): host.router.reset_activity()
                with self.assertRaises(RuntimeError): result.close()
                self.assertFalse(result._closing)
            self.ledger.callback = callback
            try: snapshot.restore(host)
            finally: self.ledger.callback = None
            self.assertEqual(refusals, [True, True, True])

    def test_raw_private_rng_change_in_topology_admission_is_not_overwritten(self):
        host, result = self.host(); domain = result.registry_domain
        with domain.slow_transaction():
            snapshot = self.capture(host, allow_growth=True)
            with result.quiescent_growth(): host.decoder.grow_expert()
            expected = []
            def callback(_size, purpose):
                if "replacement retained-layout registry" not in purpose: return
                torch.randint(0, 1000, (3,), generator=domain.generator)
                expected.append(domain.generator.get_state().clone())
            self.ledger.callback = callback
            try:
                with self.assertRaisesRegex(ValueError, "topology changed"): snapshot.restore(host)
            finally: self.ledger.callback = None
            self.assertEqual(host.decoder.expert_count, 1); self.assertEqual(domain.mutation_revision, 1)
            self.assertTrue(torch.equal(domain.generator.get_state(), expected[0]))

    def test_original_alias_replacement_refuses_without_discarding_grown_or_new_work(self):
        host, result = self.host(); domain = result.registry_domain
        with domain.slow_transaction():
            snapshot = self.capture(host, allow_growth=True)
            old_map = host.decoder._modules
            changed = dict(old_map); changed["embedding"] = host.memory_bridge
            host.decoder.__dict__["_modules"] = changed
            try:
                with self.assertRaises(ValueError): snapshot.restore(host)
                self.assertIs(host.decoder._modules, changed)
            finally: host.decoder.__dict__["_modules"] = old_map

    def test_global_rng_is_never_read_or_reset_and_other_brain_private_rng_is_not_changed(self):
        host, result = self.host(); _other, other = self.host()
        other_before = other.registry_domain.generator.get_state().clone()
        global_before = torch.random.get_rng_state().clone()
        blocked = {"side_effect": AssertionError("process RNG API forbidden")}
        with patch.object(torch.random, "get_rng_state", **blocked), patch.object(torch.random, "set_rng_state", **blocked), \
             patch.object(torch.cuda, "get_rng_state_all", **blocked), patch.object(torch.cuda, "set_rng_state_all", **blocked):
            snapshot = self.capture(host)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), global_before))
        self.mutate(host, result.registry_domain)
        torch.rand(7); global_after = torch.random.get_rng_state().clone()
        with patch.object(torch.random, "get_rng_state", **blocked), patch.object(torch.random, "set_rng_state", **blocked):
            snapshot.restore(host)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), global_after))
        self.assertTrue(torch.equal(other.registry_domain.generator.get_state(), other_before))

    def test_full_scope_uses_real_joint_recurrence_lif_and_paged_owner_adapter(self):
        host, result = self.host(paged=True)
        with torch.no_grad(): host.router.route(torch.ones(4), steps=3, learn=True)
        recurrence = host.router.synapses.capture()
        try: before = recurrence["preTrace"], recurrence["postTrace"]
        finally: host.router.synapses.release_capture(recurrence)
        lif = host.router.population.membrane.clone()
        snapshot = self.capture(host, full=True)
        host.router.reset_activity(); self.mutate(host, result.registry_domain)
        snapshot.restore(host)
        actual = host.router.synapses.capture()
        try: self.assertEqual((actual["preTrace"], actual["postTrace"]), before)
        finally: host.router.synapses.release_capture(actual)
        self.assertTrue(torch.equal(host.router.population.membrane, lif))

    def test_failed_candidate_admission_does_not_restore_half_controls_or_rewind_rng(self):
        host, result = self.host(); snapshot = self.capture(host)
        self.mutate(host, result.registry_domain)
        before, controls, rng = self.neural(host), A._clone(A._controls(host)), result.registry_domain.generator.get_state().clone()
        self.ledger.deny = "complete neural/control restore candidates"
        try:
            with self.assertRaises(MemoryError): snapshot.restore(host)
        finally: self.ledger.deny = None
        self.assertEqual(self.neural(host), before); self.assertEqual(A._controls(host), controls)
        self.assertTrue(torch.equal(result.registry_domain.generator.get_state(), rng))

    def test_publication_fault_rolls_back_neural_controls_training_and_rng_as_one_unit(self):
        host, result = self.host(); snapshot = self.capture(host)
        self.mutate(host, result.registry_domain)
        before, controls, rng = self.neural(host), A._clone(A._controls(host)), result.registry_domain.generator.get_state().clone()
        signatures = tuple(owner.generation_signature() for owner in result.owners)
        original = A._SlowPublication.apply
        def failed(plan): original(plan); raise RuntimeError("fixture after complete staged exchange")
        with patch.object(A._SlowPublication, "apply", failed):
            with self.assertRaisesRegex(RuntimeError, "staged exchange"): snapshot.restore(host)
        self.assertEqual(self.neural(host), before); self.assertEqual(A._controls(host), controls)
        self.assertFalse(host.decoder.training)
        self.assertTrue(torch.equal(result.registry_domain.generator.get_state(), rng))
        self.assertEqual(tuple(owner.generation_signature() for owner in result.owners), signatures)

    def test_new_control_and_private_rng_work_in_admission_callback_is_cas_detected_not_overwritten(self):
        host, result = self.host(); snapshot = self.capture(host)
        self.mutate(host, result.registry_domain)
        before, count = self.neural(host), host.counters["training_steps"]
        rng, changed = result.registry_domain.generator.get_state().clone(), []
        def callback(_size, label):
            if "complete neural/control restore candidates" in label and not changed:
                changed.append(True); host.counters["training_steps"] += 1
                torch.randint(0, 1000, (1,), generator=result.registry_domain.generator)
        self.ledger.callback = callback
        try:
            with self.assertRaisesRegex(A.UltraSlowSnapshotError, "changed"):
                snapshot.restore(host)
        finally: self.ledger.callback = None
        self.assertEqual(self.neural(host), before)
        self.assertEqual(host.counters["training_steps"], count + 1)
        self.assertFalse(torch.equal(result.registry_domain.generator.get_state(), rng))

    def test_typed_controls_and_private_rng_join_real_streamed_disk_neural_restore(self):
        host, result = self.host(paged=True)
        before, denied = self.neural(host), []
        def reserve(size, label):
            if label == "Ultra slow integrity joint neural boundary" and not denied:
                denied.append(True); raise MemoryError("choose actual private file snapshot")
            return self.ledger.reserve(size, label)
        hooks = T.ResourceHooks(reserve, self.ledger.release)
        snapshot = A.UltraSlowStateSnapshot.capture(host, modules=host.modules(), resources=hooks,
            directory=self.directory, disk_reserve=lambda _size, _purpose: None, disk_chunk_bytes=8)
        self.snapshots.append(snapshot)
        self.assertEqual(snapshot.neural_snapshot.storage_mode, "private-disk-packed-snapshot")
        private_path = snapshot.neural_snapshot.state_store.root
        self.mutate(host, result.registry_domain); snapshot.restore(host)
        self.assertEqual(self.neural(host), before)
        self.assertEqual(host.counters["training_steps"], 0)
        snapshot.close(); self.assertFalse(private_path.exists())

    def test_unknown_tensor_controls_dense_optimizer_and_global_generator_fail_without_adoption(self):
        for kind in ("anchors", "optimizer", "context", "pause", "rng"):
            host, result = self.host()
            if kind == "anchors": host.slow_anchors["fake"] = torch.ones(3)
            elif kind == "optimizer": host._optimizer = object()
            elif kind == "context": host.current_context["unknown"] = torch.ones(1)
            elif kind == "pause": host.growth_pause = {"reason": "r", "readings": {"bad": object()}, "estimatedGrowthBytes": 1, "at": "now"}
            else: result.registry_domain.generator = torch.default_generator
            with self.assertRaises(A.UltraSlowSnapshotError): self.capture(host)

    def test_growth_or_host_topology_changes_refuse_without_fabricating_a_quiescent_boundary(self):
        host, result = self.host()
        with self.assertRaisesRegex(A.UltraSlowSnapshotError, "slow_transaction"):
            self.capture(host, allow_growth=True)
        snapshot = self.capture(host)
        host.decoder.experts.append(nn.Identity())
        before = host.counters.copy()
        with self.assertRaisesRegex(A.UltraSlowSnapshotError, "topology"):
            snapshot.restore(host)
        self.assertEqual(len(host.decoder.experts), 1); self.assertEqual(host.counters, before)
        self.assertFalse(snapshot.inventory()["actualBrainDispatchEnabled"])
        self.assertTrue(A.required_domain_anchor_api()["implemented"])
        self.assertFalse(A.required_domain_anchor_api()["actualBrainDispatchEnabled"])

    def test_slow_lifetime_not_nested_batch_lifetime_owns_snapshot_and_mapping_reads_are_isolated(self):
        host, _result = self.host(); slow, batch = [], []
        first, second = L._LIFETIME.set(slow), O._BATCH_SNAPSHOTS.set(batch)
        try:
            snapshot = self.capture(host)
            self.assertEqual(slow, [snapshot]); self.assertEqual(batch, [])
        finally: L._LIFETIME.reset(first); O._BATCH_SNAPSHOTS.reset(second)
        copied = snapshot["counters"]; copied["training_steps"] = 999
        self.assertEqual(snapshot["counters"]["training_steps"], 0)
        snapshot.close(); self.assertTrue(snapshot.closed)


if __name__ == "__main__": unittest.main()
