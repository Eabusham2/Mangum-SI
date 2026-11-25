"""Direct native construction of tiny actual operators/components, no brain."""
from __future__ import annotations
import gc
import importlib
import math
from pathlib import Path
import struct
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_direct_constructor"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
B = importlib.import_module(PACKAGE + ".ultra_native_construction")
N = importlib.import_module(PACKAGE + ".model")
U = importlib.import_module(PACKAGE + ".ultra_torch")
O = importlib.import_module(PACKAGE + ".ultra_torch_ops")
C = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
R = importlib.import_module(PACKAGE + ".ultra_native_runtime")
S = importlib.import_module(PACKAGE + ".spiking")
US = importlib.import_module(PACKAGE + ".ultra_spiking")
F = importlib.import_module(PACKAGE + ".ultra_native_factory")
V = importlib.import_module(PACKAGE + ".vsa")
UV = importlib.import_module(PACKAGE + ".ultra_substrate")
NC = importlib.import_module(PACKAGE + ".native_projection_construction")


class Ledger:
    def __init__(self):
        self.held, self.serial, self.calls, self.probe, self.deny, self.fail_release = {}, 0, [], None, None, None
        self.fail_releases_left = 1
    def reserve(self, size, purpose):
        self.calls.append((size, purpose))
        if self.probe: self.probe(purpose)
        if self.deny and self.deny in purpose: self.deny = None; raise RuntimeError("fixture allocation refusal")
        token = self.serial; self.serial += 1; self.held[token] = (size, purpose); return token
    def release(self, token):
        if token not in self.held: raise AssertionError("double release")
        if self.fail_release and self.fail_release in self.held[token][1]:
            self.fail_releases_left -= 1
            if not self.fail_releases_left: self.fail_release = None
            raise RuntimeError("fixture failure-atomic release refusal")
        del self.held[token]
    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


class DirectConstructionCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)
    def setUp(self):
        self.ledger = Ledger(); self.backends, self.results, self.other_owners, self.pools = [], [], [], []
        self.temp = tempfile.TemporaryDirectory(prefix="omni-direct-inert-"); self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.cleanup)
    def cleanup(self):
        gc.collect(); self.ledger.deny = self.ledger.fail_release = self.ledger.probe = None
        for backend in self.backends: backend.retry_cleanup()
        for result in self.results: result.close()
        for owner in self.other_owners: owner.retry_retired_leases(); owner.close()
        for backend in self.backends: backend.close()
        gc.collect()
        for pool in self.pools: pool.retry_cleanup(); pool.close()
        self.assertEqual(self.ledger.held, {})
    def backend(self, **options):
        value = B.UltraNativeConstruction("fixture:direct", seed=41, resources=self.ledger.hooks(), **options)
        self.backends.append(value); return value
    def build(self, backend, source):
        result = backend.build(source); self.results.append(result); return result
    def pool(self):
        value = P.UltraPagePool(Path(self.temp.name).resolve() / ("pool-" + str(len(self.pools))), "brain:fixture",
            page_bytes=64, resources=self.ledger.hooks())
        self.pools.append(value); return value

    def test_native_linear_call_bypasses_old_initializer_and_keeps_exact_arguments(self):
        backend = self.backend()
        with patch.object(N.PackedAdaptiveBitLinear, "__init__", side_effect=AssertionError("old initializer must not run")):
            result = self.build(backend, lambda: N.PackedAdaptiveBitLinear(3, 5, True, scale=0.7, online_learning_rate=0.2))
        view = result.module
        self.assertIs(type(view), U.UltraPackedLinear)
        self.assertEqual(view.owner.matrix.shape, (5, 3)); self.assertEqual(view.owner.bias_matrix.shape, (1, 5))
        self.assertEqual(view.owner.scale, struct.unpack("<f", struct.pack("<f", 0.7))[0])
        self.assertEqual(view.owner.learning_rate, struct.unpack("<f", struct.pack("<f", 0.2))[0])
        self.assertTrue(all(contact.sign == 0 for row in range(1) for contact in
            (view.owner.bias_matrix.contact(row, column) for column in range(5))))
        self.assertEqual(R.ultra_native_owners(view), (view.owner,))
        self.assertTrue(result.receipt()["directPackedInitialization"])

    def test_device_resolver_preserves_original_callback_fence_and_owner(self):
        calls, selected = [], object()
        backend = None
        def resolve():
            self.assertTrue(backend._callback)
            calls.append(True)
            return selected
        hooks = T.ResourceHooks(self.ledger.reserve, self.ledger.release, device_allocator=resolve)
        backend = B.UltraNativeConstruction("fixture:device-resolver", seed=41, resources=hooks)
        self.backends.append(backend)
        self.assertIs(backend.resources.device_allocator(), selected)
        self.assertEqual(calls, [True])
        self.assertFalse(backend._callback)
        with backend._callback_phase(), self.assertRaisesRegex(RuntimeError, "recursively reenter"):
            backend.resources.device_allocator()
        self.assertEqual(calls, [True])

    def test_missing_device_resolver_refuses_instead_of_unwrapping_cpu_resources(self):
        backend = self.backend()
        with self.assertRaisesRegex(RuntimeError, "original main-granted resource binding"):
            backend.resources.device_allocator()

    def test_private_chunked_cpu_rng_does_not_change_global_rng_or_make_full_float_matrix(self):
        backend, calls = self.backend(), []
        before = torch.random.get_rng_state().clone()
        original = torch.randint
        def bounded(low, high, shape, **options):
            self.assertEqual((low, high), (-1, 2)); self.assertLessEqual(math.prod(shape), 4096)
            self.assertEqual(options["dtype"], torch.int8); self.assertEqual(options["device"], "cpu")
            self.assertIsInstance(options["generator"], torch.Generator)
            calls.append(shape); return original(low, high, shape, **options)
        with patch.object(torch, "randint", bounded):
            result = self.build(backend, lambda: N.PackedAdaptiveBitLinear(4097, 3))
        self.assertGreater(len(calls), 1)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertFalse(result.receipt()["fullFloatLearnedMatrixCreated"])
        self.assertEqual(backend.committed_counter, 1)

    def test_embedding_initial_level_and_padding_row_are_exact(self):
        backend = self.backend()
        result = self.build(backend, lambda: N.PackedAdaptiveTernaryEmbedding(5, 7, 2, initial_level=-1))
        view = result.module; self.assertIs(type(view), U.UltraPackedEmbedding)
        self.assertEqual(view.padding_idx, 2)
        for row in range(5):
            for column in range(7): self.assertEqual(view.owner.matrix.contact(row, column).sign, 0 if row == 2 else -1)
        view.eval()
        with torch.no_grad(): self.assertEqual(view(torch.tensor([2])).tolist(), [[0.0] * 7])

    def test_rms_and_scalar_are_direct_zero_offsets_with_native_fixed_bases(self):
        backend = self.backend()
        with patch.object(N.RMSNorm, "__init__", side_effect=AssertionError("legacy RMS")), \
                patch.object(N.PackedAdaptiveTernaryScalar, "__init__", side_effect=AssertionError("legacy scalar")):
            result = self.build(backend, lambda: nn.ModuleList((N.RMSNorm(5, eps=1e-5), N.PackedAdaptiveTernaryScalar(-0.4, digits=7, digit_scale=0.02))))
        norm, scalar = result.module
        self.assertIs(type(norm), O.UltraRMSNorm); self.assertIs(type(scalar), O.UltraPackedScalar)
        self.assertEqual(norm.gain.offset.owner.matrix.shape, (1, 5)); self.assertEqual(scalar.levels.owner.matrix.shape, (1, 7))
        self.assertTrue(all(owner.matrix.contact(0, col).sign == 0 for owner in result.owners for col in range(owner.matrix.columns)))
        value = torch.arange(5, dtype=torch.float32).reshape(1, 5)
        result.module.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(norm(value), value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5)))
            self.assertTrue(torch.equal(scalar(), torch.tanh(torch.tensor(-0.4))))

    def test_all_six_convolution_layouts_and_skinny_bias_are_preserved(self):
        backend = self.backend()
        constructors = ((N.PackedAdaptiveBitConv1d, O.UltraPackedConv1d), (N.PackedAdaptiveBitConv2d, O.UltraPackedConv2d),
            (N.PackedAdaptiveBitConv3d, O.UltraPackedConv3d), (N.PackedAdaptiveBitConvTranspose1d, O.UltraPackedConvTranspose1d),
            (N.PackedAdaptiveBitConvTranspose2d, O.UltraPackedConvTranspose2d), (N.PackedAdaptiveBitConvTranspose3d, O.UltraPackedConvTranspose3d))
        for native_type, target in constructors:
            with self.subTest(native_type=native_type.__name__), patch.object(native_type, "__init__", side_effect=AssertionError("legacy convolution")):
                result = self.build(backend, lambda: native_type(2, 4, 2, groups=2, bias=True))
            view = result.module; dimensions = native_type.dimensions
            self.assertIs(type(view), target)
            expected = (4 * 2 ** dimensions, 1) if native_type.transposed else (4, 2 ** dimensions)
            self.assertEqual(view.owner.matrix.shape, expected); self.assertEqual(view.owner.bias_matrix.shape, (1, 4))
            self.assertEqual(view.groups, 2); view.eval()
            with torch.no_grad(): output = view(torch.ones((1, 2, *((3,) * dimensions))))
            self.assertEqual(output.shape[:2], (1, 4)); self.assertTrue(bool(torch.isfinite(output).all()))

    def test_paged_construction_never_calls_resident_matrix_factory_or_legacy_initializer(self):
        pool, backend = self.pool(), None
        backend = self.backend(page_pool=pool)
        with patch.object(C.UltraConnectionMatrix, "from_values", side_effect=AssertionError("resident fallback")), \
                patch.object(N.PackedAdaptiveBitLinear, "__init__", side_effect=AssertionError("legacy source")):
            result = self.build(backend, lambda: N.PackedAdaptiveBitLinear(7, 3, bias=True))
        self.assertTrue(result.receipt()["pagePoolProvided"])
        self.assertEqual(result.owners[0].activity_state_format, "paged-integer-v3")
        self.assertIs(result.owners[0].matrix.pool, pool)
        with self.assertRaises(P.PagedAuthorityAccessError): result.owners[0].matrix.signs

    def test_actual_global_workspace_is_same_source_object_and_has_real_component_forward(self):
        backend, captured = self.backend(), []
        def source():
            module = N.GlobalWorkspace(2, 4, iterations=1); captured.append(module); return module
        result = self.build(backend, source)
        self.assertIs(result.module, captured[0]); self.assertEqual(len(result.owners), 7)
        self.assertEqual(R.ultra_native_owners(result.module.norm), (result.module.norm.gain.offset.owner,))
        result.module.eval()
        with torch.no_grad(): latents, summary = result.module(torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]]))
        self.assertEqual(latents.shape, (1, 4, 2)); self.assertEqual(summary.shape, (1, 2))
        self.assertTrue(bool(torch.isfinite(latents).all()) and bool(torch.isfinite(summary).all()))

    def test_all_envelopes_precede_source_callable_and_actual_fixed_buffers_are_counted(self):
        backend = self.backend(auxiliary_budget_bytes=64)
        captured = []
        def source():
            labels = [purpose for _size, purpose in self.ledger.calls]
            for required in ("metadata envelope", "fixed auxiliary envelope", "packed-build scratch envelope"):
                self.assertTrue(any(required in label for label in labels))
            root = nn.Module(); root.layer = N.PackedAdaptiveBitLinear(2, 2)
            root.register_buffer("fixed", torch.arange(17, dtype=torch.uint8)); captured.append(root.fixed)
            return root
        result = self.build(backend, source)
        self.assertIs(result.module.fixed, captured[0]); self.assertEqual(result.inventory()["auxiliaryBufferBytes"], 17)
        self.assertFalse(result.receipt()["genericPythonAllocationContainment"])

    def test_auxiliary_dense_parameter_foreign_and_unused_closures_are_rejected(self):
        backend = self.backend()
        foreign = U.UltraTorchMatrixOwner("foreign:fixture", C.UltraConnectionMatrix.from_values(1, 1, [1]), resources=self.ledger.hooks())
        self.other_owners.append(foreign)
        def extra_tensor():
            root = N.PackedAdaptiveBitLinear(1, 1); root.register_buffer("fixed", torch.ones(1)); return root
        def dense(): return nn.ModuleList((N.PackedAdaptiveBitLinear(1, 1), nn.Linear(1, 1)))
        def foreign_tree(): return nn.ModuleList((N.PackedAdaptiveBitLinear(1, 1), U.UltraPackedLinear(foreign)))
        def unused(): N.PackedAdaptiveBitLinear(1, 1); return N.PackedAdaptiveBitLinear(1, 1)
        for source in (extra_tensor, dense, foreign_tree, unused):
            with self.subTest(source=source.__name__), self.assertRaises(B.UltraNativeConstructionError): backend.build(source)
            self.assertEqual(backend.committed_counter, 0)
        self.assertEqual(foreign.matrix.contact(0, 0).sign, 1)

    def test_source_failure_rolls_private_rng_and_owner_counter_back_exactly(self):
        backend, fresh = self.backend(), self.backend()
        def failing(): N.PackedAdaptiveBitLinear(7, 3); raise RuntimeError("fixture source failed")
        with self.assertRaisesRegex(RuntimeError, "source failed"): backend.build(failing)
        self.assertEqual(backend.committed_counter, 0)
        actual = self.build(backend, lambda: N.PackedAdaptiveBitLinear(7, 3))
        expected = self.build(fresh, lambda: N.PackedAdaptiveBitLinear(7, 3))
        self.assertEqual(actual.owners[0].owner_id, expected.owners[0].owner_id)
        self.assertEqual(actual.owners[0].matrix.identity(), expected.owners[0].matrix.identity())
        next_result = self.build(backend, lambda: N.PackedAdaptiveBitLinear(7, 3))
        self.assertNotEqual(next_result.owners[0].owner_id, actual.owners[0].owner_id)

    def test_resource_callback_cannot_reenter_constructor_or_publication(self):
        backend, rejected = self.backend(), []
        def probe(purpose):
            if "bounded packed leaf build" not in purpose: return
            for action in (lambda: N.PackedAdaptiveBitLinear(1, 1), lambda: backend.publish(nn.Identity()), backend.close):
                try: action()
                except RuntimeError: rejected.append(True)
                else: raise AssertionError("constructor callback reentered active backend")
        self.ledger.probe = probe
        self.build(backend, lambda: N.PackedAdaptiveBitLinear(2, 2)); self.ledger.probe = None
        self.assertEqual(len(rejected), 3)

    def test_ordinary_thread_constructs_legacy_while_source_thread_is_opted_in(self):
        backend, observed = self.backend(), []
        def source():
            worker = threading.Thread(target=lambda: observed.append(type(N.PackedAdaptiveBitLinear(1, 1))))
            worker.start(); worker.join(5); self.assertFalse(worker.is_alive())
            return N.PackedAdaptiveBitLinear(1, 1)
        result = self.build(backend, source)
        self.assertEqual(observed, [N.PackedAdaptiveBitLinear]); self.assertIs(type(result.module), U.UltraPackedLinear)
        self.assertIs(type(N.PackedAdaptiveBitLinear(1, 1)), N.PackedAdaptiveBitLinear)

    def test_signature_unknown_subclass_and_invalid_argument_fail_before_owners(self):
        backend = self.backend()
        class Unsupported(N.PackedAdaptiveBitLinear): pass
        for source in (lambda: N.PackedAdaptiveBitLinear(0, 2), lambda: N.PackedAdaptiveBitLinear(2, 2, scale=0),
                       lambda: N.PackedAdaptiveTernaryEmbedding(2, 3, initial_level=True),
                       lambda: N.PackedAdaptiveBitLinear(2, 3, surprise=True), lambda: Unsupported(2, 3)):
            with self.assertRaises(B.UltraNativeConstructionError): backend.build(source)
        self.assertEqual(backend.committed_counter, 0)

    def test_post_publication_scratch_cleanup_fault_retains_result_and_counter(self):
        backend = self.backend(); self.ledger.fail_release = "packed-build scratch envelope"
        with self.assertRaises(B.UltraNativeConstructionCleanupError) as raised:
            backend.build(lambda: N.PackedAdaptiveBitLinear(2, 2))
        error = raised.exception; self.assertTrue(error.committed)
        self.results.append(error.result_owner); self.assertEqual(backend.committed_counter, 1)
        self.assertIs(error.retirement_owner, backend); self.assertGreater(backend.pending_retirements, 0)
        backend.retry_cleanup(); self.assertEqual(backend.pending_retirements, 0)
        self.assertEqual(error.result_owner.module.owner.matrix.shape, (2, 2))

    def test_paged_workspace_direct_construction_has_actual_forward_and_no_resident_fallback(self):
        pool = self.pool(); backend = self.backend(page_pool=pool)
        with patch.object(C.UltraConnectionMatrix, "from_values", side_effect=AssertionError("resident source fallback")):
            result = self.build(backend, lambda: N.GlobalWorkspace(2, 4, 1))
        self.assertTrue(all(owner.activity_state_format == "paged-integer-v3" for owner in result.owners))
        result.module.eval()
        with torch.no_grad(): latents, summary = result.module(torch.ones((1, 3, 2)))
        self.assertEqual(latents.shape, (1, 4, 2)); self.assertTrue(bool(torch.isfinite(summary).all()))

    def test_rejected_envelope_never_calls_source_and_never_advances_private_counter(self):
        backend, called = self.backend(), []
        self.ledger.deny = "source metadata envelope"
        with self.assertRaisesRegex(RuntimeError, "allocation refusal"):
            backend.build(lambda: called.append(True))
        self.assertEqual(called, []); self.assertEqual(backend.committed_counter, 0)
        self.build(backend, lambda: N.PackedAdaptiveBitLinear(1, 1))

    def test_requested_pool_pressure_never_switches_to_resident_authority(self):
        pool = self.pool(); pool.max_disk_bytes = 1
        backend = self.backend(page_pool=pool)
        with patch.object(C.UltraConnectionMatrix, "from_values", side_effect=AssertionError("resident fallback")), self.assertRaises(T.UltraTemporalPause):
            backend.build(lambda: N.PackedAdaptiveBitLinear(3, 2))
        self.assertEqual(backend.committed_counter, 0); self.assertEqual(pool.disk_bytes, 0)
        pool.max_disk_bytes = 1 << 30
        self.build(backend, lambda: N.PackedAdaptiveBitLinear(3, 2))

    def test_aliases_are_preserved_and_lifetime_close_invalidates_the_same_tree(self):
        backend = self.backend()
        def source():
            root = nn.Module(); root.first = N.PackedAdaptiveBitLinear(2, 2); root.second = root.first
            return root
        result = self.build(backend, source)
        self.assertIs(result.module.first, result.module.second)
        self.assertEqual(len(result.owners), 1); self.assertTrue(result.receipt()["moduleAliases"])
        self.assertIs(result.module.first.owner, R.ultra_native_owners(result.module)[0])
        result.close()
        self.assertTrue(result.module.first.owner._closed)
        with self.assertRaises(RuntimeError): result.module.first.owner.capture_projection()

    def test_module_closure_mutation_during_domain_admission_is_detected(self):
        backend, captured = self.backend(), []
        def source():
            root = nn.Module(); root.layer = N.PackedAdaptiveBitLinear(1, 1); captured.append(root); return root
        def mutate(purpose):
            if "registry domain" in purpose:
                captured[0].changed = nn.Identity()
        self.ledger.probe = mutate
        with self.assertRaisesRegex(B.UltraNativeConstructionError, "closure"): backend.build(source)
        self.ledger.probe = None
        self.assertEqual(backend.committed_counter, 0)
        self.assertTrue(hasattr(captured[0], "changed"))
        self.assertTrue(captured[0].layer.owner._closed)

    def test_domain_constructor_cleanup_failure_keeps_opaque_lease_receipt(self):
        backend, captured = self.backend(), []
        def source():
            root = nn.Module(); root.layer = N.PackedAdaptiveBitLinear(1, 1)
            root.config = types.SimpleNamespace(seed=2 ** 100); captured.append(root); return root
        self.ledger.fail_release, self.ledger.fail_releases_left = "registry domain", 2
        with self.assertRaises(B.UltraNativeConstructionCleanupError) as raised: backend.build(source)
        self.assertFalse(raised.exception.committed); self.assertIs(raised.exception.retirement_owner, backend)
        self.assertGreater(backend.pending_retirements, 0)
        self.assertTrue(any("registry domain" in label for _size, label in self.ledger.held.values()))
        backend.retry_cleanup(); self.assertEqual(backend.pending_retirements, 0)
        self.assertEqual(backend.committed_counter, 0)

    def test_current_backend_accessor_and_cross_thread_rejection_are_explicit(self):
        backend, seen = self.backend(), []
        self.assertIsNone(B.current_ultra_native_construction())
        def source():
            self.assertIs(B.current_ultra_native_construction(), backend)
            def worker():
                seen.append(B.current_ultra_native_construction())
                try: backend.build(lambda: N.PackedAdaptiveBitLinear(1, 1))
                except RuntimeError: seen.append("rejected")
            thread = threading.Thread(target=worker); thread.start(); thread.join(5)
            self.assertFalse(thread.is_alive())
            return N.PackedAdaptiveBitLinear(1, 1)
        self.build(backend, source)
        self.assertEqual(seen, [None, "rejected"]); self.assertIsNone(B.current_ultra_native_construction())

    def test_actual_router_directly_owns_typed_ultra_recurrence_without_legacy_stdp_init(self):
        backend = self.backend(auxiliary_budget_bytes=64)
        with patch.object(S.STDPSynapses, "__init__", side_effect=AssertionError("legacy recurrent initializer")):
            result = self.build(backend, lambda: S.AssociativeSpikingRouter(2, 4))
        router = result.module
        self.assertIs(type(router.synapses), US.UltraSTDPSynapses)
        self.assertEqual(result.recurrence_owners, (router.synapses,))
        self.assertEqual(getattr(router, F.RECURRENCE_REGISTRY), (router.synapses,))
        self.assertEqual(getattr(router.synapses, F.RECURRENCE_REGISTRY), (router.synapses,))
        self.assertEqual(len(R.ultra_native_owners(router)), 2)
        self.assertEqual(result.inventory()["recurrentOwnerCount"], 1)
        self.assertTrue(result.receipt()["projectionOnlyCheckpointOmitsRecurrence"])
        self.assertFalse(result.receipt()["completeHostNeuralCheckpointVerified"])
        with torch.no_grad(): routed, metrics = router.route(torch.tensor([0.25, 0.75]), steps=3, learn=True)
        self.assertEqual(routed.shape, (1, 2)); self.assertTrue(bool(torch.isfinite(routed).all()))
        self.assertIn("stdp_update", metrics)
        result.close()
        with self.assertRaises(RuntimeError): router.synapses.recurrent(torch.ones(4))

    def test_paged_router_uses_same_pool_for_projection_and_recurrent_authority(self):
        pool = self.pool(); backend = self.backend(page_pool=pool, auxiliary_budget_bytes=64)
        result = self.build(backend, lambda: S.AssociativeSpikingRouter(2, 4))
        self.assertTrue(all(owner.paged_state_pool is pool for owner in result.owners))
        self.assertIs(result.module.synapses.pool, pool)
        self.assertEqual(result.module.synapses.inventory()["storage"], "shared-ultra-page-pool")
        with torch.no_grad(): result.module.route(torch.tensor([0.2, 0.7]), steps=2, learn=True)

    def test_exact_recurrence_only_lifetime_has_no_fake_projection_owners(self):
        backend = self.backend()
        result = self.build(backend, lambda: backend.construct_recurrence(S.STDPSynapses, (3, 4), {}))
        self.assertEqual(result.owners, ())
        self.assertEqual(result.recurrence_owners, (result.module,))
        self.assertEqual(result.inventory()["ownerCount"], 0)
        self.assertEqual(result.inventory()["recurrentTraceActivityBytes"], (3 + 4) * 4 + 16)
        self.assertEqual(R.ultra_native_owners(result.module), ())

    def test_foreign_or_unconsumed_recurrence_cannot_hide_in_auxiliary_or_registry(self):
        backend = self.backend(auxiliary_budget_bytes=4096)
        foreign = US.UltraSTDPSynapses(2, 2, owner_id="foreign:recurrence", resources=self.ledger.hooks())
        self.addCleanup(foreign.close)
        def unused():
            backend.construct_recurrence(S.STDPSynapses, (2, 2), {})
            return N.PackedAdaptiveBitLinear(1, 1)
        for source in (lambda: nn.ModuleList((N.PackedAdaptiveBitLinear(1, 1), foreign)), unused,
                       lambda: S.STDPSynapses(2, 2)):
            with self.assertRaises(B.UltraNativeConstructionError): backend.build(source)
        self.assertFalse(foreign._closed)

    def test_recurrence_constructor_failure_restores_counter_and_retires_exact_partial_owner(self):
        backend = self.backend()
        self.ledger.deny = "STDP vectors"
        with self.assertRaisesRegex(RuntimeError, "allocation refusal"):
            backend.build(lambda: backend.construct_recurrence(S.STDPSynapses, (2, 2), {}))
        self.assertEqual(backend.committed_counter, 0)
        result = self.build(backend, lambda: backend.construct_recurrence(S.STDPSynapses, (2, 2), {}))
        self.assertEqual(backend.committed_counter, 1); self.assertFalse(result.module._closed)

    def test_growth_retains_existing_recurrence_but_refuses_new_family_transfer(self):
        rec_backend = self.backend()
        recurrence = self.build(rec_backend, lambda: rec_backend.construct_recurrence(S.STDPSynapses, (2, 2), {}))
        old_recurrence = recurrence.recurrence_owners
        with recurrence.quiescent_growth():
            with recurrence.registry_domain.stage() as ticket:
                self.assertEqual(ticket.family_owners, old_recurrence)
        self.assertEqual(recurrence.recurrence_owners, old_recurrence)
        projection = self.build(self.backend(), lambda: nn.ModuleList((N.PackedAdaptiveBitLinear(1, 1),)))
        before = projection.module[0]
        with projection.quiescent_growth():
            with projection.registry_domain.stage() as ticket:
                with self.assertRaisesRegex(ValueError, "recurrence"):
                    projection.registry_domain.adopt(ticket, (recurrence,), ((projection.module, {"0": recurrence.module}),))
        self.assertIs(projection.module[0], before); self.assertFalse(recurrence._transferred)

    def test_recurrence_close_failure_is_owned_by_factory_and_retryable(self):
        backend = self.backend()
        result = self.build(backend, lambda: backend.construct_recurrence(S.STDPSynapses, (2, 2), {}))
        self.ledger.fail_release = "STDP vectors"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised: result.close()
        self.assertIs(raised.exception.retirement_owner, result)
        self.assertTrue(any("STDP vectors" in label for _size, label in self.ledger.held.values()))
        result.close(); self.assertTrue(result._closed)

    def test_backend_close_fault_cannot_reopen_with_unreserved_or_reset_rng_state(self):
        backend = self.backend(); result = self.build(backend, lambda: N.PackedAdaptiveBitLinear(2, 2))
        self.ledger.fail_release = "namespace and private RNG"
        with self.assertRaises(B.UltraNativeConstructionCleanupError): backend.close()
        with self.assertRaises(RuntimeError): backend.build(lambda: N.PackedAdaptiveBitLinear(1, 1))
        backend.retry_cleanup(); self.assertTrue(backend._closed)
        with self.assertRaises(RuntimeError): backend.build(lambda: N.PackedAdaptiveBitLinear(1, 1))
        result.module.eval()
        with torch.no_grad(): self.assertTrue(bool(torch.isfinite(result.module(torch.ones((1, 2)))).all()))

    def test_published_owners_resource_callbacks_are_isolated_between_threads(self):
        backend = self.backend()
        result = self.build(backend, lambda: nn.ModuleList((N.PackedAdaptiveBitLinear(1, 1), N.PackedAdaptiveBitLinear(1, 1))))
        barrier, errors = threading.Barrier(2), []
        def probe(purpose):
            if purpose == "fixture parallel runtime admission": barrier.wait(5)
        self.ledger.probe = probe
        def worker(owner):
            try:
                lease = owner.resources.acquire(32, "fixture parallel runtime admission"); lease.release()
            except BaseException as error: errors.append(error)
        threads = [threading.Thread(target=worker, args=(owner,)) for owner in result.owners]
        for thread in threads: thread.start()
        for thread in threads: thread.join(6); self.assertFalse(thread.is_alive())
        self.ledger.probe = None; self.assertEqual(errors, [])

    def test_explicit_substrate_constructor_attaches_one_actual_memory_lifetime(self):
        backend = self.backend()
        def source():
            root = nn.Module(); root.projection = N.PackedAdaptiveBitLinear(2, 2)
            root.memory = NC.construct_native_substrate(V.NeuralSubstrate, (16,), {"seed": 23})
            root.alias = root.memory
            child = nn.Module(); child.memory = root.memory; root.child = child
            return root
        result = self.build(backend, source)
        self.assertIs(type(result.module.memory), UV.UltraNeuralSubstrate)
        self.assertEqual(len(result.substrate_owners), 1)
        self.assertIs(result.module.memory, result.module.alias)
        self.assertEqual(result.module.__dict__[F.SUBSTRATE_REGISTRY], result.substrate_owners)
        self.assertEqual(result.module.child.__dict__[F.SUBSTRATE_REGISTRY], result.substrate_owners)
        self.assertTrue(result.receipt()["projectionOnlyCheckpointOmitsSubstrate"])
        self.assertFalse(result.receipt()["completeHostNeuralCheckpointVerified"])
        self.assertEqual(result.inventory()["substrateOwnerCount"], 1)
        self.assertEqual(backend.committed_counter, 2)

    def test_substrate_only_tree_is_real_plain_owner_not_a_fake_projection(self):
        backend = self.backend()
        def source():
            root = nn.Module(); root.memory = backend.construct_substrate(V.NeuralSubstrate, (16,), {})
            return root
        result = self.build(backend, source)
        self.assertEqual(result.owners, ()); self.assertEqual(result.recurrence_owners, ())
        self.assertEqual(len(result.substrate_owners), 1)
        owner = result.module.memory
        result.close(); self.assertTrue(owner._closed)

    def test_substrate_unused_foreign_legacy_and_nested_only_attachments_fail_closed(self):
        backend = self.backend()
        foreign = UV.UltraNeuralSubstrate(16, owner_id="foreign", resources=self.ledger.hooks())
        self.addCleanup(foreign.close)
        def unused():
            backend.construct_substrate(V.NeuralSubstrate, (16,), {})
            return N.PackedAdaptiveBitLinear(1, 1)
        def nested():
            root = nn.Module(); root.hidden = [backend.construct_substrate(V.NeuralSubstrate, (16,), {})]
            root.projection = N.PackedAdaptiveBitLinear(1, 1); return root
        def foreign_source():
            root = nn.Module(); root.memory = foreign; root.projection = N.PackedAdaptiveBitLinear(1, 1); return root
        def legacy():
            root = nn.Module(); root.memory = V.NeuralSubstrate(16); root.projection = N.PackedAdaptiveBitLinear(1, 1); return root
        for source in (unused, nested, foreign_source, legacy):
            with self.assertRaises(B.UltraNativeConstructionError): backend.build(source)
        self.assertFalse(foreign._closed)

    def test_substrate_mutation_before_publish_and_late_domain_alias_change_are_rejected(self):
        backend = self.backend()
        def mutated():
            root = nn.Module(); root.memory = backend.construct_substrate(V.NeuralSubstrate, (16,), {})
            root.memory.neurons["unclosed"] = {"id": "unclosed"}; return root
        with self.assertRaisesRegex(ValueError, "changed"): backend.build(mutated)
        attached = []
        def late():
            root = nn.Module(); root.memory = backend.construct_substrate(V.NeuralSubstrate, (16,), {}); attached.append(root); return root
        def probe(purpose):
            if purpose == "Ultra owned registry domain and growth RNG": attached[0].extra = attached[0].memory
        self.ledger.probe = probe
        with self.assertRaisesRegex(ValueError, "changed"): backend.build(late)
        self.ledger.probe = None
        self.assertEqual(backend.committed_counter, 0)

    def test_substrate_partial_construction_and_close_faults_remain_owned(self):
        backend = self.backend()
        def source():
            root = nn.Module(); root.memory = backend.construct_substrate(V.NeuralSubstrate, (16,), {}); return root
        self.ledger.deny = "substrate owner metadata"
        with self.assertRaisesRegex(RuntimeError, "allocation refusal"): backend.build(source)
        self.assertEqual(backend.committed_counter, 0)
        result = self.build(backend, source)
        self.ledger.fail_release = "substrate owner metadata"
        with self.assertRaises(UV.UltraSubstrateCleanupError) as raised: result.close()
        self.assertIs(raised.exception.retirement_owner, result)
        result.close(); self.assertTrue(result._closed)

    def test_existing_substrate_can_be_retained_during_append_only_projection_staging(self):
        backend = self.backend()
        def source():
            root = nn.Module(); root.memory = backend.construct_substrate(V.NeuralSubstrate, (16,), {}); return root
        result = self.build(backend, source)
        before = result.substrate_owners[0].generation_signature()
        with result.quiescent_growth():
            with result.registry_domain.stage() as ticket:
                self.assertEqual(ticket.family_owners, result.substrate_owners)
                self.assertFalse(ticket.committed)
        self.assertEqual(result.substrate_owners[0].generation_signature(), before)
        result.registry_domain._current()
        self.assertIs(NC.construct_native_substrate(V.NeuralSubstrate, (16,), {}), NotImplemented)

    def test_fresh_projection_initializer_is_packed_bounded_and_rejects_learning_or_published_owners(self):
        backend = self.backend()
        def source():
            root = nn.Module(); root.constant = N.PackedAdaptiveBitLinear(3, 2)
            root.row = N.PackedAdaptiveBitLinear(3, 1)
            backend.initialize_fresh_projection(root.constant, level=0)
            backend.initialize_fresh_projection(root.row, row_values=torch.tensor([[1, -26, 0]], dtype=torch.int8))
            return root
        result = self.build(backend, source)
        self.assertEqual([result.module.constant.owner.matrix.contact(row, column).sign for row in range(2) for column in range(3)], [0] * 6)
        self.assertEqual([result.module.row.owner.matrix.contact(0, column).weight for column in range(3)], [1, -26, 0])
        with self.assertRaises(RuntimeError): backend.initialize_fresh_projection(result.module.row, level=0)
        other = self.backend()
        def invalid():
            view = N.PackedAdaptiveBitLinear(1, 1)
            view.owner.learn_from_gradient(torch.ones(1, 1), torch.ones(1, 1))
            with self.assertRaisesRegex(ValueError, "learned or changed"): other.initialize_fresh_projection(view, level=0)
            return view
        with self.assertRaises(ValueError): other.build(invalid)

    def test_private_constructor_rng_state_is_transactional_and_does_not_touch_global_rng(self):
        generator = torch.Generator(device="cpu"); generator.manual_seed(89)
        state = generator.get_state().clone(); before = torch.random.get_rng_state().clone()
        backend = self.backend(private_rng_state=state)
        self.build(backend, lambda: N.PackedAdaptiveBitLinear(3, 2))
        other = self.backend(private_rng_state=state)
        left = self.results[-1].owners[0].matrix.snapshot()
        right = self.build(other, lambda: N.PackedAdaptiveBitLinear(3, 2)).owners[0].matrix.snapshot()
        self.assertEqual(left, right)
        self.assertTrue(torch.equal(backend.private_rng_state(), other.private_rng_state()))
        self.assertTrue(torch.equal(state, generator.get_state()))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))


if __name__ == "__main__": unittest.main()
