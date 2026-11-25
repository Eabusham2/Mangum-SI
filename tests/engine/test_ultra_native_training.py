"""Actual streaming trainer method with tiny native operators, never a brain ctor."""
from __future__ import annotations

import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_ultra_native_brain_host import UltraNativeBrainHostTests as _PolicyFixture, H, N, S, V, NC, P
from .test_ultra_torch_cortex import PACKAGE, torch


B = importlib.import_module(PACKAGE + ".brain")
Liquid = importlib.import_module(PACKAGE + ".liquid")
O = importlib.import_module(PACKAGE + ".optimizers")
R = importlib.import_module(PACKAGE + ".training_randomness")
T = importlib.import_module(PACKAGE + ".ultra_native_training")
F = importlib.import_module(PACKAGE + ".ultra_native_fingerprint")


class UltraNativeTrainingTests(unittest.TestCase):
    setUp = _PolicyFixture.setUp
    cleanup = _PolicyFixture.cleanup
    host = _PolicyFixture.host

    def source(self, host):
        root = torch.nn.Module()
        # Use real OmniDecoder method bodies without constructing a decoder or
        # AdaptiveBrain. Its leaves/workspace/temporal/router are actual tiny
        # native operators built by the normal trusted constructor scope.
        decoder = object.__new__(N.OmniDecoder)
        torch.nn.Module.__init__(decoder)
        decoder.config = SimpleNamespace(seed=41, hardware_tier="ultra-workstation", d_model=1,
            d_ff=2, n_layers=0, vocab_size=5, max_seq_len=12, gradient_checkpointing=False,
            grad_clip=1., metaplasticity=False, slow_stability_strength=.025, best_work_enabled=False)
        decoder.native_core_pager = None
        decoder.embedding = N.PackedAdaptiveTernaryEmbedding(5, 1)
        decoder.global_workspace = N.GlobalWorkspace(1, 8, iterations=1)
        decoder.workspace_strength = N.PackedAdaptiveTernaryScalar(.12, digits=2)
        decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.15, digits=2)
        decoder.memory_projection = N.PackedAdaptiveBitLinear(1, 1)
        decoder.final_norm = N.RMSNorm(1)
        decoder.language_head = N.PackedAdaptiveBitLinear(1, 5)
        decoder.action_policy = N.PackedAdaptiveBitLinear(1, 3)
        decoder.blocks, decoder.experts, decoder.expert_prototypes = (torch.nn.ModuleList() for _ in range(3))
        decoder._ultra_cortical_region = host.backend.construct_cortical_region(1)
        root.decoder = decoder
        root.memory_bridge = N.PackedAdaptiveBitLinear(16, 1)
        root.idea_adapter = torch.nn.Sequential(N.PackedAdaptiveBitLinear(1, 2), torch.nn.SiLU(), N.PackedAdaptiveBitLinear(2, 1))
        root.router = S.AssociativeSpikingRouter(1, 2)
        root.liquid = Liquid.LiquidController(1)
        root.modalities = torch.nn.Sequential(N.PackedAdaptiveBitLinear(1, 1))
        root.memory = NC.construct_native_substrate(V.NeuralSubstrate, (16,), {"seed": 41})
        return root

    def brain(self):
        host = self.host()
        root = host.build(lambda: self.source(host))
        brain = object.__new__(B.AdaptiveBrain)
        for name in H.MODULE_NAMES: setattr(brain, name, getattr(root, name))
        brain.memory, brain.config = root.memory, root.decoder.config
        brain.device, brain.device_backend = torch.device("cpu"), "cpu"
        brain.brain_id, brain.resource_policy = "native:logical-method-fixture", self.policy
        brain.core_pager, brain.router_state_pager = host.core_pager, host.router_pager
        brain._ultra_native_host = host
        brain._live_paging_cache_directory = self.directory
        brain._optimizer, brain._optimizer_offloaded, brain._optimizer_scratch_pointer = O.PackedOnlyOptimizer(), False, None
        brain.slow_anchors, brain.slow_importance = {}, {}
        brain.liquid_state = torch.zeros((1, 1))
        brain.counters, brain._allocator_oom_count = {"training_steps": 0}, 0
        brain._runtime_train_batch_size, brain._runtime_training_max_seq_len = 1, 4
        brain.tokenizer = SimpleNamespace(pad_id=0)
        brain._training_resource_plan = lambda: {"pauseBeforeStep": False, "physicalBatchRecords": 1, "windowTokens": 4}
        return brain

    def run_batch(self, brain, *, two=False):
        vector = torch.ones(16)
        batches = [([torch.tensor([1, 2, 3, 4])], [vector])]
        if two: batches.append(([torch.tensor([2, 3, 4, 1])], [vector]))
        experiences = tuple(("inert operator fixture", vector) for _ in batches)
        with R.training_execution("cpu", private=False, batches=lambda: iter(batches)):
            return brain._optimize_streaming_experience_batch(experiences)

    def test_actual_streaming_method_joins_all_six_and_private_rng_without_process_changes(self):
        brain = self.brain()
        domain = brain._ultra_native_host.result.registry_domain
        before, private = torch.get_rng_state().clone(), domain.generator.get_state().clone()
        calls, original = [], brain._experience_ids_batch_loss
        def observe(*args, **kwargs):
            scope = T.native_training_random_scope()
            calls.append((scope.step.roots, domain.execution_status()["exclusiveKind"]))
            return original(*args, **kwargs)
        brain._experience_ids_batch_loss = observe
        metrics = self.run_batch(brain, two=True)
        self.assertEqual(metrics["records"], 2.)
        self.assertEqual(metrics["optimizer_steps"], 1.)
        self.assertEqual(brain.counters["training_steps"], 1)
        self.assertTrue(calls and all(tuple(brain._trainable_modules()) == roots and kind == "learning" for roots, kind in calls))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertFalse(torch.equal(domain.generator.get_state(), private))
        self.assertEqual(brain.decoder._ultra_cortical_region.control_owner.revision, 1)
        self.assertIsNone(domain.execution_status()["exclusiveKind"])
        with self.assertRaises(RuntimeError): T.native_training_random_scope()

    def test_late_actual_loss_failure_restores_router_lif_projections_controls_and_private_rng(self):
        brain = self.brain()
        domain = brain._ultra_native_host.result.registry_domain
        before = F.ultra_native_checksum(tuple(brain._trainable_modules()))
        rng = domain.generator.get_state().clone()
        membrane = brain.router.population.membrane.clone()
        original = brain._experience_ids_batch_loss
        def fail(*args, **kwargs):
            value = original(*args, **kwargs)
            brain.router.population.step(torch.ones(2))
            brain.router.synapses.step(torch.ones(2), torch.ones(2))
            raise ValueError("actual late native record refused")
        brain._experience_ids_batch_loss = fail
        with self.assertRaisesRegex(ValueError, "late native"):
            self.run_batch(brain)
        self.assertEqual(F.ultra_native_checksum(tuple(brain._trainable_modules())), before)
        self.assertTrue(torch.equal(brain.router.population.membrane, membrane))
        self.assertTrue(torch.equal(domain.generator.get_state(), rng))
        self.assertEqual(brain.counters["training_steps"], 0)
        self.assertIsNone(domain.execution_status()["exclusiveKind"])

    def test_native_random_access_requires_actual_scope_and_strict_integer_draw_is_owned(self):
        brain = self.brain()
        with self.assertRaises(RuntimeError): T.native_training_random_scope()
        before = torch.get_rng_state().clone()
        with T.native_training_batch(brain):
            scope = T.native_training_random_scope()
            value = scope.integers(1, 4, (2,), device="cpu")
            self.assertTrue(bool(((value >= 1) & (value < 4)).all()))
            self.assertIs(value.dtype, torch.int64)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_committed_cleanup_error_carries_exact_metrics_and_retry_does_not_learn_again(self):
        brain = self.brain()
        neural = importlib.import_module(PACKAGE + ".ultra_native_neural_state")
        original, fault = neural.UltraNativeNeuralMutationSnapshot.close, [False]
        def fail_once(snapshot):
            if snapshot.learning_accepted and not fault[0]:
                fault[0] = True
                raise RuntimeError("actual accepted journal retirement refused")
            return original(snapshot)
        with patch.object(neural.UltraNativeNeuralMutationSnapshot, "close", fail_once):
            with self.assertRaises(T.UltraNativeTrainingCleanupError) as raised:
                self.run_batch(brain)
        error = raised.exception
        self.assertTrue(error.native_training_committed)
        self.assertEqual(error.native_training_metrics["records"], 1.)
        self.assertEqual(error.native_training_metrics["optimizer_steps"], 1.)
        self.assertEqual(brain.counters["training_steps"], 1)
        revision = brain.decoder._ultra_cortical_region.control_owner.revision
        self.assertEqual(revision, 1)
        error.retry_cleanup()
        self.assertEqual(brain.counters["training_steps"], 1)
        self.assertEqual(brain.decoder._ultra_cortical_region.control_owner.revision, revision)
        self.assertEqual(brain.decoder._ultra_cortical_region.control_owner.pending_retirements, 0)

    def test_actual_experience_entry_uses_original_window_and_native_learning_rate_policy(self):
        brain = self.brain()
        brain.config.learning_rate = .001
        domain = brain._ultra_native_host.result.registry_domain
        global_rng = torch.get_rng_state().clone()
        original = brain._experience_ids_batch_loss
        window, vector, observed = torch.tensor([[1, 2, 3, 4]]), torch.ones(16), []
        def observe(encoded, vectors):
            step = T.native_training_random_scope().step
            observed.append((encoded[0].clone(), step.learning_rate_scale, step.commit_stability,
                tuple(step.roots), domain.execution_status()["exclusiveKind"]))
            return original(encoded, vectors)
        brain._experience_ids_batch_loss = observe
        metrics = brain._optimize_experience("inert method boundary", vector, 1,
            learning_rate=.0005, commit_stability=False, window_source=lambda: iter((window,)))
        self.assertEqual(len(observed), 1)
        self.assertTrue(torch.equal(observed[0][0], window[0]))
        self.assertEqual(observed[0][1:3], (.5, False))
        self.assertEqual(observed[0][3], tuple(brain._trainable_modules()))
        self.assertEqual(observed[0][4], "learning")
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()))
        self.assertEqual(brain.counters["training_steps"], 1)
        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))


class UltraExperienceOrchestrationTests(unittest.TestCase):
    """Window/pass receipts only; the actual operator learner is tested above."""
    def brain(self):
        brain = object.__new__(B.AdaptiveBrain)
        brain.config = SimpleNamespace(learning_rate=.001)
        brain.device = torch.device("cpu")
        brain._maintain_neural_state_resources = lambda: None
        brain._streaming_experience_parameters = lambda: ()
        brain._commit_slow_anchors = lambda **_kwargs: None
        return brain

    def test_every_original_window_reaches_each_requested_pass_without_retokenizing(self):
        brain, seen, anchors = self.brain(), [], []
        windows = (torch.tensor([[1, 2, 3]]), torch.tensor([[3, 4, 2, 1]]))
        vector = torch.ones(1)
        def consume(_records, **kwargs):
            self.assertTrue(kwargs["schedule_locked"])
            batches = list(R.training_prepared_batches()())
            seen.append(batches[0][0][0].clone())
            return {key: float(len(seen)) for key in ("loss", "language_loss", "idea_loss", "workspace_loss", "stability_loss")}
        brain._optimize_streaming_experience_batch = consume
        brain._commit_slow_anchors = lambda **kwargs: anchors.append(kwargs)
        result = T.optimize_experience(brain, "not retokenized", vector, 2, window_source=lambda: iter(windows))
        self.assertEqual(len(seen), 4)
        self.assertTrue(all(torch.equal(actual, windows[index % 2][0]) for index, actual in enumerate(seen)))
        self.assertEqual(result["loss"], 2.5)
        self.assertEqual(len(anchors), 1)
        self.assertIsNone(T._EXPERIENCE.get())

    def test_cleanup_after_nonfinal_window_cannot_acknowledge_untrained_remainder(self):
        brain, calls = self.brain(), []
        metrics = {key: 1. for key in ("loss", "language_loss", "idea_loss", "workspace_loss", "stability_loss")}
        def consume(*_args, **_kwargs):
            calls.append(True)
            raise T.UltraNativeTrainingCleanupError(metrics, object(), cause=RuntimeError("retirement refused"))
        brain._optimize_streaming_experience_batch = consume
        windows = (torch.tensor([[1, 2]]), torch.tensor([[2, 3]]))
        with self.assertRaises(T.UltraNativeExperiencePartialCommitError) as raised:
            T.optimize_experience(brain, "inert", torch.ones(1), 1, window_source=lambda: iter(windows))
        self.assertTrue(raised.exception.remaining_source_not_trained)
        self.assertFalse(raised.exception.source_records_skipped)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(T._EXPERIENCE.get())


del _PolicyFixture

if __name__ == "__main__": unittest.main()
