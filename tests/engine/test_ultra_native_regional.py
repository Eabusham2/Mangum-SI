"""Actual tiny codec/head components; no brain or decoder constructor/corpus."""
from __future__ import annotations

import gc
import importlib
from types import SimpleNamespace
import unittest

from . import test_ultra_native_training as training_fixture
from .test_ultra_native_brain_host import H

PACKAGE, torch, T, N = training_fixture.PACKAGE, training_fixture.torch, training_fixture.T, training_fixture.N

Q = importlib.import_module(PACKAGE + ".modalities")
RG = importlib.import_module(PACKAGE + ".ultra_native_regional")
LAYOUT = importlib.import_module(PACKAGE + ".ultra_native_regional_layout")


class RegionalNativeCases(unittest.TestCase):
    setUp = training_fixture.UltraNativeTrainingTests.setUp
    cleanup = training_fixture.UltraNativeTrainingTests.cleanup
    host = training_fixture.UltraNativeTrainingTests.host

    def source(self, host):
        root = torch.nn.Module()
        root.decoder = torch.nn.Module()
        root.decoder.config = SimpleNamespace(seed=41, hardware_tier="ultra-workstation", d_model=4,
            d_ff=8, n_layers=0, vocab_size=261, max_seq_len=12, gradient_checkpointing=False,
            grad_clip=1., metaplasticity=False, slow_stability_strength=.025)
        root.decoder.embedding = N.PackedAdaptiveTernaryEmbedding(261, 4)
        root.decoder._ultra_cortical_region = host.backend.construct_cortical_region(4)
        root.memory_bridge = N.PackedAdaptiveBitLinear(16, 4)
        root.idea_adapter = N.PackedAdaptiveBitLinear(4, 4)
        root.router = training_fixture.S.AssociativeSpikingRouter(4, 2)
        root.liquid = training_fixture.Liquid.LiquidController(4)
        root.memory = training_fixture.NC.construct_native_substrate(training_fixture.V.NeuralSubstrate, (16,), {"seed": 41})
        # Exercise the real Hub methods without constructing the full hub.
        # Only ONE tiny native codec + its actual shared head leaves is built.
        hub = object.__new__(Q.ModalityHub); torch.nn.Module.__init__(hub)
        kind = getattr(self, "codec_kind", "image")
        hub.config = SimpleNamespace(image_enabled=kind == "image", vision_enabled=kind == "vision",
            audio_enabled=kind == "audio", video_enabled=kind == "video")
        component = (Q.TinyVisionEncoder(4, 2) if kind == "vision" else Q.TinyImageImagination(4, 8, 2) if kind == "image" else
                     Q.TinyAudioCodec(4, 8, 2) if kind == "audio" else Q.TinyVideoImagination(4, 8, 2, 2))
        setattr(hub, kind, component)
        hub.imagination_selector = N.PackedAdaptiveBitLinear(4, 3)
        hub.ultra_regional = RG.UltraRegionalHeads(4, 2, N.ACTION_KINDS, backend=host.backend)
        component.ultra_regional = hub.ultra_regional
        root.modalities = hub
        return root

    brain = training_fixture.UltraNativeTrainingTests.brain

    def test_actual_native_leaves_consume_shared_layout_and_live_under_one_canonical_registry(self):
        brain = self.brain(); host = brain._ultra_native_host
        heads = brain.modalities.ultra_regional
        specs = LAYOUT.regional_head_layout(4, 2, len(N.ACTION_KINDS))
        self.assertEqual(len(specs), 14)
        for spec in specs:
            projection = heads.heads[spec["name"]]
            self.assertEqual(projection.owner.matrix.shape, (spec["outputFeatures"], spec["inputFeatures"]))
            self.assertEqual(projection.owner.bias_matrix.shape, (1, spec["biasColumns"]))
            self.assertIn(projection.owner, host.result.owners)
            if spec["initialLevel"] == 0:
                self.assertTrue(all(projection.owner.matrix.contact(row, column).sign == 0
                    for row in range(projection.owner.matrix.rows) for column in range(projection.owner.matrix.columns)))
        self.assertIs(brain.modalities.image.ultra_regional, heads)
        self.assertEqual(len({id(value.owner) for value in heads.heads.values()}), 14)
        host.result.registry_domain._current()

    def test_real_native_codec_encode_generate_and_eval_loss_use_shared_feedback_without_rng_or_learning_mutation(self):
        brain = self.brain(); domain = brain._ultra_native_host.result.registry_domain
        before_global, before_private = torch.get_rng_state().clone(), domain.generator.get_state().clone()
        revisions = tuple(owner.revision for owner in domain.lifetime.owners)
        target = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(1, 3, 8, 8) / 96. - 1.
        with torch.no_grad():
            embedding = brain.modalities.perception_embedding("image", target)
            output = brain.modalities.image(target, torch.ones((1, 4)))
            generated = brain.modalities.generate("image", torch.ones((1, 4)), seed=43)
            self.assertEqual(tuple(generated.shape), tuple(target.shape))
            self.assertTrue(torch.isfinite(output["loss"]))
            self.assertEqual(tuple(embedding.shape), (1, 4))
        self.assertTrue(torch.equal(before_global, torch.get_rng_state()))
        self.assertTrue(torch.equal(before_private, domain.generator.get_state()))
        self.assertEqual(revisions, tuple(owner.revision for owner in domain.lifetime.owners))
        del embedding, output, generated; gc.collect()

    def test_actual_media_loss_and_action_outcome_update_native_packed_heads_in_real_all_six_scope(self):
        brain = self.brain(); domain = brain._ultra_native_host.result.registry_domain
        heads = brain.modalities.ultra_regional
        target = torch.linspace(-.9, .9, 3 * 8 * 8).reshape(1, 3, 8, 8)
        before = {name: projection.owner.revision for name, projection in heads.heads.items()}
        before_global, private = torch.get_rng_state().clone(), domain.generator.get_state().clone()
        with T.native_training_batch(brain):
            output = brain.modalities.image(target, torch.ones((1, 4)))
            objective = heads.outcome_loss(torch.full((1, 4), .2), torch.full((1, 4), .7), torch.full((1, 4), -.4),
                action_kind=N.ACTION_KINDS[0], succeeded=True, spatial=torch.zeros((1, 4)),
                observed_spatial=torch.tensor([[.1, -.2, .0, .3]]), spatial_valid=True)
            ((output["loss"] + objective) * 100.).backward()
        self.assertTrue(any(projection.owner.revision > before[name] for name, projection in heads.heads.items()))
        self.assertGreater(heads.heads["transition"].owner.revision, before["transition"])
        self.assertGreater(heads.heads["action_gate"].owner.revision, before["action_gate"])
        self.assertTrue(torch.equal(before_global, torch.get_rng_state()))
        self.assertFalse(torch.equal(private, domain.generator.get_state()))
        del output, objective; gc.collect()

    def test_spatial_activity_uses_positions_and_observed_prediction_never_asserts_verification(self):
        brain = self.brain(); heads = brain.modalities.ultra_regional
        with torch.no_grad():
            # All four native positions are processed; a one-cell translation
            # changes actual coordinate/channel interactions, not a label.
            latent = torch.zeros((1, 2, 2, 2)); latent[0, 0, 0, 0] = 1.
            left = heads.spatial_embedding("image", latent, torch.zeros((1, 4)))
            latent = latent.roll(1, dims=-1)
            right = heads.spatial_embedding("image", latent, torch.zeros((1, 4)))
            prediction = heads.predict(torch.full((1, 4), .2), torch.full((1, 4), .1), simulated=True)
            self.assertFalse(torch.equal(left, right))
            self.assertFalse(prediction["verified"])
            self.assertTrue(prediction["simulated"])
            self.assertTrue(torch.isfinite(left).all() and torch.isfinite(right).all())
        del left, right, prediction; gc.collect()


if __name__ == "__main__": unittest.main()
