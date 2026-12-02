"""Real optional Zig sample ABI and the existing Torch PCM24 path; no brain."""
import gc
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from omni_core import native_live_audio as audio
from omni_core.acceleration import acceleration_scope


class ZigPcm24Tests(unittest.TestCase):
    def test_native_library_is_opened_only_once_on_first_eligible_on_request(self):
        raw = bytes.fromhex("000080ffff7fffffff000000010000") * 64
        with acceleration_scope(False):
            expected = audio._pcm_values(raw, 3, 1)
        with (patch.object(audio, "_ZIG_PCM24", audio._ZIG_PCM24_UNCHECKED),
              patch.object(audio, "_PCM24_READY", True),
              patch.object(audio, "_pcm24_modes_clear", return_value=True),
              patch.object(audio, "_native_pcm24", return_value=None) as mapped):
            with acceleration_scope(False):
                self.assertTrue(torch.equal(audio._pcm_values(raw, 3, 1), expected))
            audio._pcm_values(raw[:15], 3, 1)
            mapped.assert_not_called()
            gc.collect()
            self.assertTrue(torch.equal(audio._pcm_values(raw, 3, 1), expected))
            self.assertTrue(torch.equal(audio._pcm_values(raw, 3, 1), expected))
            mapped.assert_called_once_with()

    def test_acceleration_off_keeps_literal_pcm_samples_and_skips_native_decoder(self):
        raw = bytes.fromhex("000080ffff7fffffff000000010000") * 64
        with patch.object(audio, "_PCM24_READY", False):
            expected = audio._pcm_values(raw, 3, 1)
        with acceleration_scope(False), patch.object(audio, "_PCM24_READY", True), \
                patch.object(audio, "_load_zig_pcm24", side_effect=AssertionError("Off must use the original decoder")):
            actual = audio._pcm_values(raw, 3, 1)
        self.assertTrue(torch.equal(expected.view(torch.int32), actual.view(torch.int32)))

    @unittest.skipUnless(audio._PCM24_READY and shutil.which("zig"), "requires the measured arm64 Zig worker")
    def test_built_sample_converter_is_bitwise_exact_and_reachable(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="omni-pcm24-proof-") as directory:
            target = Path(directory) / "_native_zig_pcm24.so"
            subprocess.run([sys.executable, str(root / "scripts/build-native-zig-pcm24.py"),
                 "--output", str(target)], check=True, capture_output=True, timeout=45)
            port = audio._native_pcm24(target.parent)
            self.assertIsNotNone(port)
            self.assertIsNone(port(b"\0\0"))
            self.assertIsNone(port(bytearray(768)))
            rng = random.Random(19)
            boundaries = bytes.fromhex("000080ffff7fffffff000000010000")
            for frames, channels in ((256, 1), (1024, 1), (1024, 3), (2048, 8), (16384, 1)):
                with self.subTest(frames=frames, channels=channels):
                    raw = boundaries + rng.randbytes(3 * frames * channels - len(boundaries))
                    with patch.object(audio, "_load_zig_pcm24", return_value=None):
                        expected = audio._pcm_values(raw, 3, channels)
                    decode = Mock(wraps=port)
                    with patch.object(audio, "_load_zig_pcm24", return_value=decode):
                        gc.collect()
                        actual = audio._pcm_values(raw, 3, channels)
                    decode.assert_called_once_with(raw)
                    self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
            with patch.object(audio, "_load_zig_pcm24", side_effect=AssertionError("must keep original small path")):
                self.assertEqual(audio._pcm_values(boundaries, 3, 1).numel(), 5)
            receipt = target.with_suffix(".json")
            stamp = json.loads(receipt.read_bytes())
            stamp["sha256"] = "0" * 64
            receipt.write_text(json.dumps(stamp), encoding="utf-8")
            with patch.object(audio.importlib.util, "spec_from_file_location", side_effect=AssertionError("unverified import")):
                self.assertIsNone(audio._native_pcm24(target.parent))
