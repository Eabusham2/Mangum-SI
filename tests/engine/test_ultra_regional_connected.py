"""Actual tiny connected native codecs/heads, never a brain/model constructor."""
from __future__ import annotations

import gc
import hashlib
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from . import test_ultra_native_connected as F

torch, N, C = F.torch, F.N, F.C
Q = importlib.import_module(F.PACKAGE + ".modalities")
G = importlib.import_module(F.PACKAGE + ".ultra_native_regional")
A = importlib.import_module(F.PACKAGE + ".ultra_action_outcome")
K = importlib.import_module(F.PACKAGE + ".tokenizer")


class ConnectedRegionalCases(unittest.TestCase):
    setUp = F.UltraNativeConnectedTests.setUp
    backend = F.UltraNativeConnectedTests.backend

    def cleanup(self):
        gc.collect()
        F.UltraNativeConnectedTests.cleanup(self)

    @staticmethod
    def config(width):
        value = F._config(width)
        value.image_enabled, value.vision_enabled, value.audio_enabled, value.video_enabled = True, False, False, False
        value.learning_rate, value.grad_clip, value.slow_stability_strength = .001, 1., .025
        return value

    def parent(self, identity, region_id):
        backend, config = self.backend(identity), self.config(1)
        def source():
            root = torch.nn.Module()
            decoder = object.__new__(N.OmniDecoder); torch.nn.Module.__init__(decoder)
            decoder.config, decoder.native_core_pager = config, None
            decoder.embedding = N.PackedAdaptiveTernaryEmbedding(261, 1)
            decoder.global_workspace = N.GlobalWorkspace(1, 8, iterations=1)
            decoder.workspace_strength, decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.12), N.PackedAdaptiveTernaryScalar(.15)
            decoder.memory_projection = N.PackedAdaptiveBitLinear(1, 1)
            decoder.final_norm, decoder.language_head = N.RMSNorm(1), N.PackedAdaptiveBitLinear(1, 261)
            decoder.action_policy, decoder.internal_action_policy = N.PackedAdaptiveBitLinear(1, len(N.ACTION_KINDS)), N.PackedAdaptiveBitLinear(1, len(N.ACTION_KINDS))
            decoder.tool_route_head, decoder.action_argument_head = N.ToolRouteHead(1), N.ActionArgumentHead(1)
            decoder.blocks, decoder.experts, decoder.expert_prototypes = (torch.nn.ModuleList() for _ in range(3))
            decoder._ultra_cortical_region = backend.construct_cortical_region(1)
            root.decoder = decoder
            root.memory_bridge = N.PackedAdaptiveBitLinear(16, 1)
            root.idea_adapter = torch.nn.Sequential(N.PackedAdaptiveBitLinear(1, 2), torch.nn.SiLU(), N.PackedAdaptiveBitLinear(2, 1))
            root.router, root.liquid = F.S.AssociativeSpikingRouter(1, 2), F.L.LiquidController(1)
            hub = object.__new__(Q.ModalityHub); torch.nn.Module.__init__(hub)
            hub.config = config
            hub.image = Q.TinyImageImagination(1, 8, 1)
            hub.imagination_selector = N.PackedAdaptiveBitLinear(1, 3)
            hub.ultra_regional = G.UltraRegionalHeads(1, 1, N.ACTION_KINDS, backend=backend)
            hub.image.ultra_regional = hub.ultra_regional
            root.modalities = hub
            root.memory = F.NC.construct_native_substrate(F.V.NeuralSubstrate, (16,), {"seed": 17})
            return root
        result = backend.build(source)
        self.results.append(result); result.module.eval()
        liquid = torch.tensor([[.125]])
        learned = F.F.ultra_native_checksum((result.module,))
        runtime = hashlib.sha256(liquid.numpy().tobytes() + result.registry_domain.generator.get_state().numpy().tobytes()).hexdigest()
        return F.J.UltraNativeParent(F.D.UltraConnectedComponent(region_id, (region_id + ":parent",), result,
            learned, runtime), config, liquid)

    def forest(self):
        parents = (self.parent("media-parent:a", "region:a"), self.parent("media-parent:b", "region:b"))
        forest = F.J.UltraNativeConnectedForest(self.config(2), parents, backend=self.backend("media:bridges"))
        self.forests.append(forest); forest.root.eval()
        return forest

    def test_real_connected_media_feedback_and_prediction_use_preserved_controls_and_original_byte_embeddings(self):
        forest = self.forest()
        heads, domain = forest.modalities.ultra_regional, forest.domain
        self.assertFalse(forest.bridge_result.cortical_owners)
        self.assertIs(heads.execution_domain(), domain)
        rng = tuple(value.generator.get_state().clone() for value in domain.domains)
        process = torch.get_rng_state().clone()
        revisions = tuple(owner.revision for component in domain.components for owner in component.result.owners)
        target = torch.linspace(-.8, .8, 3 * 8 * 8).reshape(1, 3, 8, 8)
        idea = torch.tensor([[.2, -.4]])
        with torch.no_grad():
            self.assertEqual(forest.modalities.selector(idea).shape[-1], 2)
            self.assertEqual(forest.modalities.imagination_selector(idea).shape[-1], 3)
            torch.testing.assert_close(forest.modalities.imagination_selector(idea), forest.modalities.imagination_logits(idea))
            sensed = forest.modalities.perception_embedding("image", target)
            output = forest.modalities.image(target, idea)
            generated = forest.modalities.generate("image", idea, seed=19)
            self.assertEqual(sensed.shape, idea.shape)
            self.assertEqual(generated.shape, target.shape)
            self.assertTrue(bool(torch.isfinite(output["loss"]) and torch.isfinite(generated).all()))
            brain = SimpleNamespace(config=forest.decoder.config, decoder=forest.decoder, modalities=forest.modalities,
                brain_id="fixture:connected-media", tokenizer=K.ByteTokenizer())
            action = {"kind": "tool", "toolId": "fixture.digital", "action": "move", "arguments": {"x": 1}}
            argument = A._arguments(brain, action)
            prediction = heads.predict(idea, argument)
            self.assertEqual(argument.shape, idea.shape)
            self.assertFalse(prediction["verified"])
            controls = tuple(value for component in domain.components for value in component.result.cortical_owners)
            checked = []
            def callback(purpose):
                if purpose != "Ultra native spatial and feedback activity": return
                self.assertTrue(all(control._mutation_phase is not None for control in controls))
                for control in controls:
                    with self.assertRaisesRegex(RuntimeError, "recursively reenter"):
                        control.set_extra_state({})
                checked.append(True)
            self.ledger.callback = callback
            refined = heads.feedback(idea, idea)
            self.ledger.callback = None
            self.assertTrue(checked)
        self.assertTrue(torch.equal(process, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(state, value.generator.get_state()) for state, value in zip(rng, domain.domains)))
        self.assertEqual(revisions, tuple(owner.revision for component in domain.components for owner in component.result.owners))
        del sensed, output, generated, refined, argument, prediction
        gc.collect()

    def test_actual_connected_codec_loss_and_action_credit_join_all_parent_owners_and_one_private_rng(self):
        forest = self.forest()
        roots = F.UltraNativeConnectedTests.roots(forest)
        domain, heads = forest.domain, forest.modalities.ultra_regional
        before = {id(owner): owner.revision for component in domain.components for owner in component.result.owners}
        process = torch.get_rng_state().clone()
        rng = {id(value): value.generator.get_state().clone() for value in domain.domains}
        target = torch.linspace(-.8, .8, 3 * 8 * 8).reshape(1, 3, 8, 8)
        idea = torch.tensor([[.2, -.4]])
        forest.root.train()
        with N.packed_online_step(roots, max_scratch_synapses=F.NL.ultra_learning_synapses(roots)) as step:
            with F.NT._NativeRandomScope(step).activate() as scope:
                self.assertIs(scope.domain, domain)
                output = forest.modalities.image(target, idea)
                brain = SimpleNamespace(config=forest.decoder.config, decoder=forest.decoder, modalities=forest.modalities,
                    brain_id="fixture:connected-credit", tokenizer=K.ByteTokenizer())
                argument = A._arguments(brain, {"toolId": "fixture.digital", "action": "move", "arguments": {"x": 1}})
                observed = A._observed(brain, {"provenance": {"executionState": "complete"}, "outputPresent": True,
                    "output": {"changed": True}})
                outcome = heads.outcome_loss(idea, argument, observed, action_kind="tool", succeeded=True)
                route = torch.nn.functional.cross_entropy(forest.modalities.imagination_logits(output["embedding"].detach()),
                    torch.zeros(1, dtype=torch.long))
                ((output["loss"] + outcome + route) * 100.).backward()
                del output, argument, observed, outcome, route
        forest.root.eval()
        self.assertTrue(torch.equal(process, torch.get_rng_state()))
        for parent in forest.parents:
            self.assertTrue(torch.equal(rng[id(parent.component.domain)], parent.component.domain.generator.get_state()))
            self.assertTrue(any(owner.revision > before[id(owner)] for owner in parent.component.result.owners))
        self.assertFalse(torch.equal(rng[id(forest.bridge_result.registry_domain)], domain.generator.get_state()))
        self.assertGreater(heads.heads["transition"].owner.revision, before[id(heads.heads["transition"].owner)])
        self.assertGreater(heads.heads["action_gate"].owner.revision, before[id(heads.heads["action_gate"].owner)])
        gc.collect()


class NativeConnectedMediaTrainerCases(unittest.TestCase):
    """Actual trainer + real per-brain RCC, with only fast bookkeeping inert."""
    config = staticmethod(ConnectedRegionalCases.config)
    parent = ConnectedRegionalCases.parent
    forest = ConnectedRegionalCases.forest

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-connected-native-media-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        F.UltraNativeConnectedTests.setUp(self)
        self.resources = importlib.import_module(F.PACKAGE + ".offload")
        shared = importlib.import_module(F.PACKAGE + ".shared_resource_ledger")
        self.quota = shared.SharedResourceLedger(self.directory / "quota.sqlite3", process_alive=lambda _pid: True)
        reading = self.resources.ResourceReading(8 * self.resources.GIB, 7 * self.resources.GIB,
            self.resources.MIB, 128 * self.resources.GIB, 100 * self.resources.GIB)
        self.policy = self.resources.ResourcePolicy(self.directory, hardware_tier="ultra-workstation",
            ram_reserve_bytes=self.resources.MIB, disk_reserve_bytes=self.resources.MIB,
            shared_resource_owner_id="fixture/connected-media", shared_storage_pool_bytes=32 * self.resources.MIB,
            shared_ledger=self.quota, reading_provider=lambda: reading)
        self.policy.execution_device = "cpu"

    def cleanup(self):
        gc.collect()
        F.UltraNativeConnectedTests.cleanup(self)
        self.assertEqual(self.quota.status()["ramEscrowBytes"], 0)

    def backend(self, identity):
        hooks = F.T.ResourceHooks(lambda size, purpose: self.policy.reserve_ram(size, purpose), lambda lease: lease.release())
        value = C.UltraNativeConstruction(identity, resources=hooks, seed=17,
            metadata_budget_bytes=2 * 1024 * 1024, auxiliary_budget_bytes=131072)
        self.backends.append(value)
        return value

    def test_actual_connected_train_media_uses_global_native_scope_without_legacy_selector_alias(self):
        import numpy as np
        from PIL import Image
        B = importlib.import_module(F.PACKAGE + ".brain")
        forest = self.forest()
        brain = object.__new__(B.AdaptiveBrain)
        for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities", "memory"):
            setattr(brain, name, getattr(forest.root, name))
        brain.config, brain.device, brain.device_backend = forest.decoder.config, torch.device("cpu"), "cpu"
        brain.brain_id, brain.resource_policy = "fixture:connected-trainer", self.policy
        brain._live_paging_cache_directory = self.directory
        brain.slow_anchors, brain.slow_importance, brain.counters = {}, {}, {"training_steps": 0}
        brain.modality_training = {"image": 0, "vision": 0, "audio": 0, "video": 0}
        brain.memory_lifecycle = SimpleNamespace(afterimage_items=[])
        brain._check_neural_learning_boundary = lambda _stage: None
        brain._media_idea = lambda _name: torch.tensor([[.2, -.4]])
        brain._admit_sensory_embedding = lambda _value, **options: {
            "assemblyId": hashlib.sha256(options["fingerprint"].encode()).hexdigest()[:24], "vector": torch.zeros(32)}
        path = self.directory / "connected-tiny-operator.png"
        Image.fromarray(np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)).save(path)
        modes = tuple((module, module.training) for module in forest.root.modules())
        global_before = torch.get_rng_state().clone()
        before = forest.modalities.ultra_regional.heads["sensory_prediction"].owner.revision
        result = brain._train_media(str(path), "image", "connected native operator", steps=1,
            content_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertTrue(result["trained"])
        self.assertEqual(result["steps"], 1)
        self.assertEqual(brain.counters["training_steps"], 1)
        self.assertEqual(brain.modality_training["image"], 1)
        self.assertGreater(forest.modalities.ultra_regional.heads["sensory_prediction"].owner.revision, before)
        self.assertTrue(torch.equal(global_before, torch.get_rng_state()))
        self.assertTrue(all(module.training is training for module, training in modes))
        self.assertTrue(all(domain.execution_status()["exclusiveKind"] is None for domain in forest.domain.domains))


if __name__ == "__main__": unittest.main()
