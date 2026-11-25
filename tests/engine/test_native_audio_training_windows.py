"""Actual source-window methods and codecs on inert owners, never a brain/learner."""
from contextlib import contextmanager
import io
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace, MethodType
import unittest
from unittest.mock import patch
import wave

import torch
from omni_core.brain import AdaptiveBrain
from omni_core.ingestion_contract import MediaDecodeError, NoAudioTrackError
from omni_core.native_live_audio import _pcm_windows


class Policy:
    def __init__(self): self.live = 0
    @contextmanager
    def reserve_ram(self, _bytes, _purpose):
        self.live += 1
        try: yield
        finally: self.live -= 1
    def check_active_pressure(self, _purpose): pass


def owner():
    result = SimpleNamespace(config=SimpleNamespace(audio_samples=64), device=torch.device("cpu"), resource_policy=Policy())
    result._pcm_mono_values = AdaptiveBrain._pcm_mono_values
    result._bounded_audio_target = MethodType(AdaptiveBrain._bounded_audio_target, result)
    result._iter_audio_windows = MethodType(AdaptiveBrain._iter_audio_windows, result)
    return result


def waveform(rate=48000, channels=2, frames=411, width=2):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(channels); stream.setsampwidth(width); stream.setframerate(rate)
        signal = [int(math.sin(index / 9.) * ((1 << (width * 8 - 1)) - 1) * .5) for index in range(frames)]
        stream.writeframes(b"".join(value.to_bytes(width, "little", signed=True) for value in signal for _ in range(channels)))
    return output.getvalue()


class NativeAudioTrainingWindowCases(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix="omni-audio-source-window-"); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_wav_48k_stereo_matches_the_same_16k_live_route_and_keeps_tail(self):
        payload = waveform(); path = self.root / "source.wav"; path.write_bytes(payload)
        brain = owner(); windows = list(brain._iter_audio_windows(str(path)))
        self.assertEqual([count for _tensor, count in windows], [64, 64, 9])
        actual = torch.cat([tensor.flatten()[:count] for tensor, count in windows])
        receipt = {"decodedWindows": 0, "modelSamples": 0}
        live = list(_pcm_windows(brain, payload, "audio/wav", {}, receipt, lambda: False))
        expected = torch.cat([tensor.flatten()[:round(duration * 16000)] for tensor, duration in live])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(receipt["sourceSampleFrames"], 411); self.assertEqual(actual.numel(), 137)
        self.assertEqual(brain.resource_policy.live, 0)

    def test_24bit_wav_is_decoded_by_the_shared_native_pcm_route(self):
        path = self.root / "24-bit.wav"; path.write_bytes(waveform(rate=16000, channels=1, frames=137, width=3))
        brain = owner(); windows = list(brain._iter_audio_windows(str(path)))
        self.assertEqual([count for _tensor, count in windows], [64, 64, 9])
        self.assertTrue(all(bool(torch.isfinite(tensor).all()) for tensor, _count in windows))
        self.assertEqual(brain.resource_policy.live, 0)

    def test_soundfile_source_rate_is_normalized_instead_of_played_at_native_rate(self):
        import soundfile
        path = self.root / "source.flac"
        values = torch.sin(torch.arange(411, dtype=torch.float32) / 9).numpy() * .5
        soundfile.write(path, values, 48000)
        brain = owner(); windows = list(brain._iter_audio_windows(str(path)))
        self.assertEqual([count for _tensor, count in windows], [64, 64, 9])
        self.assertEqual(brain.resource_policy.live, 0)

    def test_ffmpeg_fallback_also_returns_complete_16k_windows(self):
        import imageio_ffmpeg
        path = self.root / "source.data"; path.write_bytes(waveform())
        brain = owner()
        @contextmanager
        def executable(_purpose): yield imageio_ffmpeg.get_ffmpeg_exe()
        brain._video_runtime_executable = executable
        with patch.dict(sys.modules, {"soundfile": None}):
            windows = list(brain._iter_audio_windows(str(path)))
        self.assertEqual([count for _tensor, count in windows], [64, 64, 9])
        self.assertEqual(brain.resource_policy.live, 0)

    def test_source_truncation_and_cancel_do_not_claim_a_complete_stream(self):
        payload = waveform(); path = self.root / "truncated.wav"; path.write_bytes(payload[:-12])
        brain = owner()
        with self.assertRaises(MediaDecodeError): list(brain._iter_audio_windows(str(path)))
        self.assertEqual(brain.resource_policy.live, 0)
        path.write_bytes(payload); brain._learning_cancel_check = lambda: True
        with self.assertRaises(InterruptedError): list(brain._iter_audio_windows(str(path)))
        self.assertEqual(brain.resource_policy.live, 0)

    def test_verified_absent_audio_handles_both_codec_diagnostics_but_not_decoder_failure(self):
        brain = owner()
        @contextmanager
        def executable(_purpose): yield "inert-codec"
        brain._video_runtime_executable = executable
        for text in ("Stream map '0:a:0' matches no streams.",
                "Stream map '' matches no streams.\nFailed to set value '0:a:0' for option 'map': Invalid argument"):
            with patch("omni_core.brain.subprocess.run", return_value=SimpleNamespace(returncode=1, stderr=text.encode())):
                with self.assertRaises(NoAudioTrackError): AdaptiveBrain._assert_embedded_audio_track(brain, "owned-video")
        with patch("omni_core.brain.subprocess.run", return_value=SimpleNamespace(returncode=1, stderr=b"Invalid data found when processing input")):
            with self.assertRaisesRegex(RuntimeError, "inspection failed"):
                AdaptiveBrain._assert_embedded_audio_track(brain, "owned-video")


if __name__ == "__main__": unittest.main()
