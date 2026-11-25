"""Actual tiny native router geometry transactions; no brain/decoder ctor."""
import copy
import importlib
from contextlib import contextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_ultra_torch_cortex import PACKAGE, torch, Ledger

G = importlib.import_module(PACKAGE + ".ultra_native_router_geometry")
J = importlib.import_module(PACKAGE + ".ultra_router_geometry_journal")
B = importlib.import_module(PACKAGE + ".ultra_native_construction")
S = importlib.import_module(PACKAGE + ".spiking")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
STORE = importlib.import_module(PACKAGE + ".ultra_state_store")
N = importlib.import_module(PACKAGE + ".ultra_native_neural_state")
PR = importlib.import_module(PACKAGE + ".ultra_private_restore")
H = importlib.import_module(PACKAGE + ".ultra_native_brain_host")


class UltraNativeRouterGeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.directory = tempfile.TemporaryDirectory(prefix="omni-ultra-router-geometry-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.ledger, self.backends, self.results, self.pools = Ledger(), [], [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.deny = self.ledger.release_failure = self.ledger.callback = None
        for result in reversed(self.results): result.retry_cleanup(); result.close()
        for backend in reversed(self.backends): backend.close()
        for pool in reversed(self.pools): pool.retry_cleanup(); pool.close()
        self.assertFalse(self.ledger.held)

    def router(self, *, paged=False, namespace="router:geometry:actual"):
        pool = None
        if paged:
            pool = P.UltraPagePool(self.root / ("pool-" + str(len(self.pools))), "geometry:pool:" + str(len(self.pools)),
                page_bytes=64, cache_bytes=256, resources=self.ledger.hooks())
            self.pools.append(pool)
        backend = B.UltraNativeConstruction(namespace, seed=17, resources=self.ledger.hooks(),
            page_pool=pool, auxiliary_budget_bytes=8192)
        self.backends.append(backend)
        def construct():
            root = torch.nn.Module()
            root.router = S.AssociativeSpikingRouter(2, 3)
            root.incoming_alias = root.router.input_projection
            return root
        with patch.object(S.STDPSynapses, "__init__", side_effect=AssertionError("legacy16 recurrence must not be created")):
            built = backend.build(construct)
        self.results.append(built)
        return built.module.router, built

    def grow(self, router, built, count=2, *, region_sizes=None, cancelled=None, replay=None):
        with built.registry_domain.quiescent_growth(cancelled=cancelled):
            return G._grow_owned_router(router, (built.module,), count,
                region_sizes=region_sizes, cancelled=cancelled, replay=replay)

    def exercise(self, paged):
        router, built = self.router(paged=paged)
        router.synapses.step(torch.tensor([1., 0., 0.]), torch.zeros(3))
        router.synapses.step(torch.zeros(3), torch.tensor([0., 1., 0.]))
        identities = (id(router), id(router.population), id(router.synapses),
            id(router.input_projection), id(router.output_projection), tuple(id(owner) for owner in built.owners))
        old_input = tuple(router.input_projection.owner.matrix.contact(row, column) for row in range(3) for column in range(2))
        old_output = tuple(router.output_projection.owner.matrix.contact(row, column) for row in range(2) for column in range(3))
        old_recurrence = {key: tuple(block.matrix.contact(row, column) for row in range(3) for column in range(3))
            for key, block in router.synapses._blocks.items()}
        router.population.membrane.copy_(torch.tensor([.1, .2, .3])); router.population.spike_count.copy_(torch.tensor([2., 3., 4.]))
        old_trace = router.synapses.pre_trace.clone()
        output_before = router.output_projection(torch.tensor([[.2, .5, .7]])).detach()
        global_rng = torch.get_rng_state().clone()
        receipt = self.grow(router, built, region_sizes=(1, 1))
        self.assertEqual(identities, (id(router), id(router.population), id(router.synapses),
            id(router.input_projection), id(router.output_projection), tuple(id(owner) for owner in built.owners)))
        self.assertIs(built.module.incoming_alias, router.input_projection)
        self.assertEqual((router.input_projection.in_features, router.input_projection.out_features), (2, 5))
        self.assertEqual((router.output_projection.in_features, router.output_projection.out_features), (5, 2))
        self.assertEqual(router.region_ends.tolist(), [3, 4, 5]); self.assertEqual(int(router.active_prefix_neurons), 3)
        self.assertTrue(torch.equal(router.population.membrane, torch.tensor([.1, .2, .3, 0., 0.])))
        self.assertTrue(torch.equal(router.synapses.pre_trace[:3], old_trace))
        self.assertFalse(bool(router.synapses.pre_trace[3:].any()))
        self.assertEqual(old_input, tuple(router.input_projection.owner.matrix.contact(row, column) for row in range(3) for column in range(2)))
        self.assertEqual(old_output, tuple(router.output_projection.owner.matrix.contact(row, column) for row in range(2) for column in range(3)))
        for row in range(2):
            for column in range(3, 5): self.assertEqual(router.output_projection.owner.matrix.contact(row, column).weight, 0)
        for key, values in old_recurrence.items():
            matrix = router.synapses._blocks[key].matrix
            self.assertEqual(values, tuple(matrix.contact(row, column) for row in range(3) for column in range(3)))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(output_before, router.output_projection(torch.tensor([[.2, .5, .7, 4., 9.]])).detach()))
        with torch.no_grad(): output, _metrics = router.route(torch.tensor([.3, .6]), steps=2, learn=True)
        self.assertEqual(tuple(output.shape), (1, 2)); self.assertTrue(bool(torch.isfinite(output).all()))
        brain = SimpleNamespace(router=router, config=SimpleNamespace(router_neurons=3))
        with built.registry_domain._execution_gate.exclusive("snapshot"):
            header = G.capture_router_geometry(brain)
        self.assertIs(J.validate_router_geometry(header, initial_neurons=3), header)
        self.assertEqual(header["neurons"], 5); self.assertTrue(receipt["ownerIdentitiesPreserved"])
        root, _ = N._roots((built.module,))
        closure = N._inspect(root)
        self.assertEqual(tuple(closure.recurrences), (router.synapses,))

    def test_actual_resident_router_grows_as_one_atomic_aliased_native_component(self): self.exercise(False)
    def test_actual_same_pool_router_grows_projection_credit_recurrence_and_lif_geometry(self): self.exercise(True)

    def test_late_admission_refusal_and_callback_reentry_do_not_publish_any_shape(self):
        router, built = self.router(paged=True)
        before = (router.neurons, router.synapses.generation_signature(), tuple(owner.generation_signature() for owner in built.owners),
            built.registry_domain.generator.get_state().clone(), built.registry_domain.mutation_revision)
        attempted = []
        def callback(purpose):
            if "projection geometry staging" in purpose:
                with self.assertRaises(RuntimeError): router.population.reset()
                attempted.append(True)
        self.ledger.callback = callback
        self.ledger.deny = "registry and journal"
        with self.assertRaises(Exception): self.grow(router, built)
        self.ledger.deny = self.ledger.callback = None
        self.assertTrue(attempted)
        self.assertEqual((router.neurons, router.synapses.generation_signature(), tuple(owner.generation_signature() for owner in built.owners)), before[:3])
        self.assertTrue(torch.equal(built.registry_domain.generator.get_state(), before[3]))
        self.assertEqual(built.registry_domain.mutation_revision, before[4])
        self.assertEqual(built.registry_domain._router_geometry_history, ())

    def test_postpublication_cleanup_refusal_keeps_new_shape_and_one_retryable_custodian(self):
        router, built = self.router(paged=True)
        self.ledger.release_failure = "router geometry source"
        with self.assertRaises(Exception) as raised: self.grow(router, built)
        self.assertTrue(raised.exception.committed)
        self.assertEqual(router.neurons, 5)
        state = built.registry_domain.generator.get_state().clone()
        self.ledger.release_failure = None
        raised.exception.retirement_owner.retry_cleanup()
        self.assertEqual(len(built.registry_domain._router_geometry_history), 1)
        self.assertTrue(torch.equal(state, built.registry_domain.generator.get_state()))

    def test_actual_private_construction_frontier_replays_without_global_rng_or_id_rewrites(self):
        router, built = self.router()
        receipt = self.grow(router, built, region_sizes=(1, 1))
        replay = J.decode_record(receipt["constructionRecord"])
        other, duplicate = self.router()
        ids = tuple(owner.owner_id for owner in duplicate.owners)
        global_rng = torch.get_rng_state().clone()
        self.grow(other, duplicate, region_sizes=(1, 1), replay=replay)
        self.assertEqual(tuple(owner.owner_id for owner in duplicate.owners), ids)
        self.assertEqual(tuple(owner.matrix.snapshot() for owner in duplicate.owners), tuple(owner.matrix.snapshot() for owner in built.owners))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        with self.assertRaisesRegex(ValueError, "frontier"):
            self.grow(other, duplicate, replay=replay)

    def test_real_native_checkpoint_replays_geometry_under_exact_constructor_custody_before_neural_restore(self):
        router, original = self.router()
        router.synapses.step(torch.ones(3), torch.zeros(3))
        router.synapses.step(torch.zeros(3), torch.ones(3))
        self.grow(router, original, region_sizes=(1, 1))
        router.population.step(torch.ones(5))
        brain = SimpleNamespace(router=router, config=SimpleNamespace(router_neurons=3))
        with original.registry_domain._execution_gate.exclusive("snapshot"):
            geometry = G.capture_router_geometry(brain)
        @contextmanager
        def reserve(size, purpose):
            lease = self.ledger.hooks().acquire(size, purpose)
            try: yield lease
            finally: lease.release()
        store = STORE.UltraStateStore(self.root / "native-state", "router:checkpoint", reserve=reserve)
        self.addCleanup(store.close)
        source_root, _ = N._roots((original.module,))
        adapter = N.UltraNativeNeuralState(source_root, store, resources=self.ledger.hooks())
        self.addCleanup(adapter.close)
        receipt = adapter.save(1)
        pointer = STORE.StatePointer.from_record(receipt["pointer"])
        other, rebuilt = self.router()
        host = object.__new__(H.UltraNativeBrainHost); host.result = rebuilt
        candidate = SimpleNamespace(router=other, _ultra_native_host=host,
            decoder=rebuilt.module, config=SimpleNamespace(router_neurons=3), _trainable_modules=lambda: (rebuilt.module,))
        # The real issued plan and its real guard methods execute. The exact
        # tiny forest supplies constructor-free host identity; no brain or
        # decoder constructor/load method is invoked or patched into success.
        plan = PR.verified_restore_plan(brain_id="fixture", engine_path=self.root / "unpublished" / "engine",
            config=SimpleNamespace(hardware_tier="ultra-workstation"), pointer=pointer)
        plan.host, plan.root, plan.brain, plan._constructed = host, rebuilt.module, candidate, True
        host.__dict__[PR._FIELD] = plan; candidate.__dict__[PR._FIELD] = plan
        result = G.restore_router_geometry(candidate, geometry, restore_plan=plan)
        self.assertFalse(result["learnedNeuralStateRestored"])
        target_root, _ = N._roots((rebuilt.module,))
        target_adapter = N.UltraNativeNeuralState(target_root, store, resources=self.ledger.hooks())
        self.addCleanup(target_adapter.close)
        target_adapter.restore(pointer.record())
        self.assertTrue(torch.equal(other.population.membrane, router.population.membrane))
        self.assertTrue(torch.equal(other.population.spike_count, router.population.spike_count))
        self.assertEqual(tuple(other.synapses._blocks), tuple(router.synapses._blocks))
        for old, new in zip(original.owners, rebuilt.owners): self.assertEqual(old.get_extra_state(), new.get_extra_state())
        before = G.router_geometry_signature(candidate)
        record = rebuilt.registry_domain._router_geometry_history[0]
        saved = record.__dict__["rng_after"]
        record.__dict__["rng_after"] = bytes([saved[0] ^ 1]) + saved[1:]
        self.assertNotEqual(G.router_geometry_signature(candidate), before)
        record.__dict__["rng_after"] = saved
        with self.assertRaises(ValueError): G.restore_router_geometry(candidate, geometry, restore_plan=True)


if __name__ == "__main__": unittest.main()
