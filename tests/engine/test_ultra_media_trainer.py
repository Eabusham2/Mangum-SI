"""Actual media trainer body with one tiny PNG and native operator owners.

Only fast-assembly bookkeeping is inert; real decoding, native codec losses,
the existing trainer method and all-six logical learning transaction execute.
No brain/model constructor or training folder/corpus is used.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace
import unittest

from . import test_ultra_native_regional as F


class NativeMediaTrainerCases(unittest.TestCase):
    setUp = F.RegionalNativeCases.setUp
    cleanup = F.RegionalNativeCases.cleanup
    host = F.RegionalNativeCases.host
    source = F.RegionalNativeCases.source
    brain = F.RegionalNativeCases.brain

    def test_actual_train_media_uses_native_scope_private_noise_and_registered_feedback_heads(self):
        import numpy as np
        from PIL import Image
        brain = self.brain()
        for key, value in {"vsa_dim": 16, "image_size": 8, "audio_samples": 8, "video_frames": 2,
                "image_enabled": True, "vision_enabled": False, "audio_enabled": False, "video_enabled": False,
                "learning_rate": .001}.items(): setattr(brain.config, key, value)
        brain.modality_training = {"image": 0, "vision": 0, "audio": 0, "video": 0}
        brain.memory_lifecycle = SimpleNamespace(afterimage_items=[])
        brain._media_idea = lambda _name: F.torch.tensor([[.2, -.4, .5, .1]])
        brain._admit_sensory_embedding = lambda _value, **options: {
            "assemblyId": hashlib.sha256(options["fingerprint"].encode()).hexdigest()[:24], "vector": F.torch.zeros(16)}
        source = self.directory / "one-inert-native-operator.png"
        Image.fromarray(np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)).save(source)
        checksum = hashlib.sha256(source.read_bytes()).hexdigest()
        domain = brain._ultra_native_host.result.registry_domain
        private, global_before = domain.generator.get_state().clone(), F.torch.get_rng_state().clone()
        before = {name: head.owner.revision for name, head in brain.modalities.ultra_regional.heads.items()}
        metrics = brain._train_media(str(source), "image", "native operator fixture", steps=1, content_sha256=checksum)
        self.assertTrue(metrics["trained"])
        self.assertEqual(metrics["steps"], 1)
        self.assertEqual(metrics["coverage"]["processedUnits"], 1)
        self.assertEqual(brain.modality_training["image"], 1)
        self.assertEqual(brain.counters["training_steps"], 1)
        self.assertTrue(any(head.owner.revision > before[name] for name, head in brain.modalities.ultra_regional.heads.items()))
        self.assertTrue(F.torch.equal(F.torch.get_rng_state(), global_before))
        self.assertFalse(F.torch.equal(domain.generator.get_state(), private))
        self.assertIsNone(domain.execution_status()["exclusiveKind"])

    def test_actual_vision_only_trainer_uses_lower_maps_and_same_registered_feedback_without_fake_negatives(self):
        import numpy as np
        from PIL import Image
        self.codec_kind = "vision"
        brain = self.brain()
        for key, value in {"vsa_dim": 16, "image_size": 8, "audio_samples": 8, "video_frames": 2,
                "image_enabled": False, "vision_enabled": True, "audio_enabled": False, "video_enabled": False,
                "learning_rate": .001}.items(): setattr(brain.config, key, value)
        brain.engine_path = self.directory
        brain.modality_training = {"image": 0, "vision": 0, "audio": 0, "video": 0}
        brain.memory_lifecycle = SimpleNamespace(afterimage_items=[])
        brain._media_idea = lambda _name: F.torch.tensor([[.2, -.4, .5, .1]])
        brain._admit_sensory_embedding = lambda _value, **options: {
            "assemblyId": hashlib.sha256(options["fingerprint"].encode()).hexdigest()[:24], "vector": F.torch.zeros(16)}
        source = self.directory / "one-inert-vision-operator.png"
        Image.fromarray(np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)).save(source)
        domain = brain._ultra_native_host.result.registry_domain
        global_before = F.torch.get_rng_state().clone()
        heads = brain.modalities.ultra_regional.heads
        before = {name: head.owner.revision for name, head in heads.items()}
        result = brain._train_media(str(source), "image", "native vision operator", steps=1,
            content_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(result["steps"], 1)
        self.assertEqual(brain.modality_training["vision"], 1)
        self.assertEqual(brain.modality_training["image"], 0)
        self.assertGreater(heads["vision_spatial"].owner.revision, before["vision_spatial"])
        self.assertEqual(result["coverage"]["visionContrastive"]["selectedImages"], 0)
        self.assertTrue(F.torch.equal(global_before, F.torch.get_rng_state()))


if __name__ == "__main__": unittest.main()
