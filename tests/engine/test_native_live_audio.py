"""Real PCM/codec traversal with a synthetic current-hub encoder, no brains."""
from __future__ import annotations

import array
import io
import math
import subprocess
import sys
import unittest
import wave
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from omni_core.native_live_audio import perceive_live_audio


class Policy:
    def __init__(self):
        self.charges, self.live, self.refuse = [], 0, False
    @contextmanager
    def reserve_ram(self, amount, purpose):
        if self.refuse: raise MemoryError("synthetic current allocation refusal")
        self.charges.append((amount, purpose)); self.live += 1
        try: yield
        finally: self.live -= 1
    def check_active_pressure(self, _purpose): pass


class Hub(nn.Module):
    def __init__(self):
        super().__init__(); self.calls = []
    def perception_embedding(self, modality, tensor):
        assert modality == "audio"
        self.calls.append(tensor.detach().clone())
        # Explicitly synthetic latent. This is not a speech-quality claim.
        return torch.tensor([[1., float(tensor.mean()), float(tensor.abs().mean()) + .1, .2]])


def pcm(values, width=4):
    samples = array.array("f" if width == 4 else "h", values)
    if sys.byteorder != "little": samples.byteswap()
    return samples.tobytes()


def wav(values, rate, channels=1, width=2):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(channels); stream.setsampwidth(width); stream.setframerate(rate)
        stream.writeframes(b"".join(int(value).to_bytes(width, "little", signed=width != 1) for value in values))
    return output.getvalue()


def fixture(tier="workstation"):
    brain = SimpleNamespace(config=SimpleNamespace(audio_enabled=True, audio_samples=64, idea_dim=4,
        vsa_dim=8, hardware_tier=tier), device=torch.device("cpu"), resource_policy=Policy(), modalities=Hub(),
        memory=SimpleNamespace(space=SimpleNamespace(symbol=lambda _label: torch.ones(8))))
    brain._idea_model_vector = lambda value: value[:4].reshape(1, 4)
    return brain


class LiveAudioCases(unittest.TestCase):
    def test_qualified_wav24_windows_match_literal_samples_and_coverage(self):
        from omni_core import native_live_audio as audio
        if not audio._PCM24_READY:
            self.skipTest("no reviewed PCM24 native profile")
        words = (-8388608, -8388607, -1, 0, 1, 8388606, 8388607)
        for window, channels in ((2048, 2), (1024, 6)):
            with self.subTest(window=window, channels=channels):
                carrier = fixture()
                carrier.config.audio_samples = window
                frames = window * 2 + 3
                payload = wav([words[index % len(words)] for index in range(frames * channels)],
                    48000, channels=channels, width=3)
                def read():
                    receipt = {"modelSamples": 0, "decodedWindows": 0}
                    samples = list(audio._pcm_windows(carrier, payload, "audio/wav", {}, receipt, lambda: False))
                    self.assertEqual(carrier.resource_policy.live, 0)
                    return [(tensor.view(torch.uint8), timestamp) for tensor, timestamp in samples], receipt
                with patch.object(audio, "_PCM24_READY", False):
                    expected, expected_receipt = read()
                actual, actual_receipt = read()
                self.assertEqual(actual_receipt, expected_receipt)
                self.assertEqual(actual_receipt["sourceSampleFrames"], frames)
                self.assertEqual(len(actual), len(expected))
                for (values, stamp), (literal, original_stamp) in zip(actual, expected):
                    self.assertEqual(stamp, original_stamp)
                    self.assertTrue(torch.equal(values, literal))

    def test_pcm_complete_windows_tail_and_modes_for_each_architecture(self):
        original = torch.linspace(-.9, .9, 137)
        for tier in ("basic", "workstation", "ultra-workstation"):
            with self.subTest(tier=tier):
                brain = fixture(tier)
                output, receipt = perceive_live_audio(brain, pcm(original.tolist()), "audio/pcm-f32le",
                    {"sampleRate": 16000, "channels": 1})
                self.assertEqual(output.shape, (1, 4))
                self.assertEqual(receipt["sourceSampleFrames"], 137)
                self.assertEqual(receipt["modelSamples"], 137)
                self.assertEqual(receipt["decodedWindows"], 3)
                self.assertTrue(torch.equal(torch.cat([value.flatten() for value in brain.modalities.calls])[:137], original))
                self.assertEqual(brain.modalities.calls[-1].flatten()[9:].abs().sum(), 0)
                self.assertTrue(receipt["wholeInputTraversed"])
                self.assertTrue(receipt["nativeSensory"])
                self.assertFalse(receipt["transcriptUsed"])
                self.assertFalse(receipt["rawSourceRetained"])
                self.assertTrue(brain.modalities.training)
                self.assertEqual(brain.resource_policy.live, 0)

    def test_changing_only_beyond_old_first_window_changes_current_latent(self):
        first, second = [0.] * 137, [0.] * 64 + [.8] * 73
        a, _ = perceive_live_audio(fixture(), pcm(first), "audio/pcm-f32le", {"sampleRate": 16000})
        b, _ = perceive_live_audio(fixture(), pcm(second), "audio/pcm-f32le", {"sampleRate": 16000})
        self.assertFalse(torch.allclose(a, b))

    def test_wav_uses_measured_rate_and_all_stereo_frames_not_settings(self):
        signal = [int(math.sin(index / 7.) * 20000) for index in range(411)]
        payload = wav([sample for value in signal for sample in (value, value)], 48000, channels=2)
        brain = fixture()
        _output, receipt = perceive_live_audio(brain, payload, "audio/wav", {"sampleRate": 8000, "channels": 1})
        self.assertEqual(receipt["sourceSampleRate"], 48000)
        self.assertEqual(receipt["sourceSampleFrames"], 411)
        self.assertEqual(receipt["modelSampleRate"], 16000)
        self.assertEqual(receipt["modelSamples"], 137)
        self.assertEqual(receipt["decodedWindows"], 3)

    def test_short_pcm_rate_normalizes_and_partial_channel_frames_are_refused(self):
        brain = fixture()
        _output, receipt = perceive_live_audio(brain, pcm([2000] * 130, 2), "audio/pcm-s16le",
            {"sampleRate": 8000, "channels": 2})
        self.assertEqual(receipt["sourceSampleFrames"], 65)
        self.assertEqual(receipt["modelSamples"], 130)
        with self.assertRaisesRegex(ValueError, "channel frame"):
            perceive_live_audio(brain, b"\0\0", "audio/pcm-s16le", {"sampleRate": 16000, "channels": 2})

    def test_invalid_source_cancel_disabled_and_rcc_never_claim_success(self):
        for payload, mime, settings in ((pcm([float("nan")]), "audio/pcm-f32le", {"sampleRate": 16000}),
                (pcm([1.]), "audio/pcm-f32le", {}), (b"not webm", "audio/webm", {})):
            brain = fixture()
            with self.assertRaises(ValueError): perceive_live_audio(brain, payload, mime, settings)
            self.assertEqual(brain.modalities.calls, [])
            self.assertEqual(brain.resource_policy.live, 0)
            self.assertTrue(brain.modalities.training)
        brain = fixture()
        with self.assertRaises(InterruptedError):
            perceive_live_audio(brain, pcm([1.]), "audio/pcm-f32le", {"sampleRate": 16000}, cancelled=lambda: True)
        brain.resource_policy.refuse = True
        with self.assertRaises(MemoryError):
            perceive_live_audio(brain, pcm([1.]), "audio/pcm-f32le", {"sampleRate": 16000})
        brain.config.audio_enabled = False
        with self.assertRaisesRegex(ValueError, "disabled"):
            perceive_live_audio(brain, pcm([1.]), "audio/pcm-f32le", {"sampleRate": 16000})
        self.assertEqual(brain.modalities.calls, [])

    def test_cancel_after_first_forward_retains_no_partial_receipt_and_restores_mode(self):
        brain = fixture()
        with self.assertRaises(InterruptedError):
            perceive_live_audio(brain, pcm([.2] * 193), "audio/pcm-f32le", {"sampleRate": 16000},
                cancelled=lambda: bool(brain.modalities.calls))
        self.assertEqual(len(brain.modalities.calls), 1)
        self.assertTrue(brain.modalities.training)
        self.assertEqual(brain.resource_policy.live, 0)

    def test_real_webm_codec_stream_traverses_beyond_old_ten_second_limit(self):
        try:
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("declared imageio-ffmpeg test dependency unavailable")
        executable = imageio_ffmpeg.get_ffmpeg_exe()
        # Tiny mono codec input, no neural model or media renderer. Eleven
        # seconds proves the previous -t 10 clipping boundary is absent.
        raw = wav([1200] * (16000 * 11 + 17), 16000)
        encoded = subprocess.run([executable, "-nostdin", "-v", "error", "-f", "wav", "-i", "pipe:0",
            "-c:a", "libopus", "-f", "webm", "pipe:1"], input=raw, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=True).stdout
        brain = fixture()
        brain.config.audio_samples = 4096
        @contextmanager
        def runtime(purpose):
            self.assertEqual(purpose, "decode-live-audio")
            yield executable
        brain._video_runtime_executable = runtime
        _output, receipt = perceive_live_audio(brain, encoded, "audio/webm;codecs=opus", {})
        self.assertEqual(receipt["modelSamples"], 16000 * 11 + 17)
        self.assertGreater(receipt["modelSamples"], 16000 * 10)
        self.assertTrue(receipt["wholeInputTraversed"])
        self.assertEqual(brain.resource_policy.live, 0)


if __name__ == "__main__": unittest.main()
