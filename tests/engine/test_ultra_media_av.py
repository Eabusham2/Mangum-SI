"""Tiny actual audio/video trainer joins, not a brain or media-corpus run."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace
import unittest
import wave

from . import test_ultra_native_regional as F


class NativeAVCases(unittest.TestCase):
    setUp = F.RegionalNativeCases.setUp
    cleanup = F.RegionalNativeCases.cleanup
    host = F.RegionalNativeCases.host
    source = F.RegionalNativeCases.source
    brain = F.RegionalNativeCases.brain

    def configured(self, kind):
        self.codec_kind = kind
        brain = self.brain()
        for key, value in {"vsa_dim": 16, "image_size": 8, "audio_samples": 8, "video_frames": 2,
                "image_enabled": False, "vision_enabled": False, "audio_enabled": kind == "audio",
                "video_enabled": kind == "video", "learning_rate": .001}.items(): setattr(brain.config, key, value)
        brain.modality_training = {"image": 0, "vision": 0, "audio": 0, "video": 0}
        brain.memory_lifecycle = SimpleNamespace(afterimage_items=[])
        brain._media_idea = lambda _name: F.torch.tensor([[.2, -.4, .5, .1]])
        brain._admit_sensory_embedding = lambda _value, **options: {
            "assemblyId": hashlib.sha256(options["fingerprint"].encode()).hexdigest()[:24], "vector": F.torch.zeros(16)}
        return brain

    def exercise(self, brain, kind, path, checksum, target):
        domain = brain._ultra_native_host.result.registry_domain
        private, global_before = domain.generator.get_state().clone(), F.torch.get_rng_state().clone()
        heads = brain.modalities.ultra_regional.heads
        before = {name: head.owner.revision for name, head in heads.items()}
        result = brain._train_media(str(path), kind, "native " + kind + " operator", steps=1, content_sha256=checksum,
            _include_embedded_audio=False)
        self.assertTrue(result["trained"])
        self.assertEqual(result["steps"], 1)
        self.assertGreater(heads[kind + "_spatial"].owner.revision, before[kind + "_spatial"])
        self.assertTrue(F.torch.equal(global_before, F.torch.get_rng_state()))
        self.assertFalse(F.torch.equal(private, domain.generator.get_state()))
        private = domain.generator.get_state().clone()
        with F.torch.no_grad():
            embedding = brain.modalities.perception_embedding(kind, target)
            generated = brain.modalities.generate(kind, F.torch.ones((1, 4)), seed=57)
            self.assertEqual(tuple(embedding.shape), (1, 4))
            self.assertTrue(F.torch.isfinite(generated).all())
        self.assertTrue(F.torch.equal(global_before, F.torch.get_rng_state()))
        self.assertTrue(F.torch.equal(private, domain.generator.get_state()))

    def test_actual_audio_codec_teacher_prefix_and_trainer_use_same_private_native_learning_scope(self):
        brain = self.configured("audio")
        source = self.directory / "eight-inert-samples.wav"
        with wave.open(str(source), "wb") as output:
            output.setnchannels(1); output.setsampwidth(2); output.setframerate(16000)
            output.writeframes(bytes((0, 0, 255, 15, 0, 32, 255, 47, 0, 64, 255, 79, 0, 96, 255, 111)))
        target = F.torch.linspace(-.5, .5, 8).reshape(1, 1, 8)
        self.exercise(brain, "audio", source, hashlib.sha256(source.read_bytes()).hexdigest(), target)

    def test_actual_video_trainer_and_iterative_feedback_consume_two_inert_decoded_frames(self):
        brain = self.configured("video")
        frames = F.torch.linspace(-.9, .9, 3 * 2 * 8 * 8).reshape(1, 3, 2, 8, 8)
        # The framing/codec gateway is deliberately out of scope: this supplies
        # exactly two decoded operator frames, not a fabricated motion receipt.
        brain._iter_video_windows = lambda _path: iter(((frames, 2),))
        self.exercise(brain, "video", self.directory / "inert-decoded-operator.webm", "a" * 64, frames)


if __name__ == "__main__": unittest.main()
