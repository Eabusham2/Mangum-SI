"""Real PCM/codec traversal with a synthetic current-hub encoder, no brains."""
from __future__ import annotations

import array
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import unittest
import wave
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from codec_gateway import CodecOwner, CodecRuntimeGateway
from omni_core import native_live_audio as audio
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


@contextmanager
def windows_pipe_backend():
    """Run real child pipes; on POSIX only substitute the Win32 pipe calls."""
    if os.name == "nt":
        yield
        return
    import fcntl
    import select
    import termios

    def closed_pipe():
        error = OSError("fixture child pipe closed")
        error.winerror = 109
        return error

    def nowait(fd, mode, maximum, timeout):
        assert (mode, maximum, timeout) == (1, None, None)
        os.set_blocking(fd, False)

    def write(fd, block):
        # Win32 can reject an oversized NOWAIT write with success/zero even
        # when its pipe is empty. An all-or-nothing pipe avoids hiding this.
        if len(block) > 991:
            return 0, 0
        try:
            return os.write(fd, block), 0
        except BlockingIOError:
            return 0, 0
        except BrokenPipeError as error:
            raise closed_pipe() from error

    def peek(fd):
        if not select.select([fd], [], [], 0)[0]:
            return 0, 0
        available = array.array("i", [0])
        fcntl.ioctl(fd, termios.FIONREAD, available, True)
        if not available[0]:
            raise closed_pipe()
        return available[0], 0

    def read(fd, count):
        return os.read(fd, min(count, 83)), 0  # Exercise a sample split across two reads.

    api = SimpleNamespace(SetNamedPipeHandleState=nowait, WriteFile=write, PeekNamedPipe=peek,
        ReadFile=read, ERROR_BROKEN_PIPE=109, ERROR_NO_DATA=232)
    with (patch.object(audio, "os", SimpleNamespace(name="nt", sys=sys)),
          patch.dict(sys.modules, {"_winapi": api, "msvcrt": SimpleNamespace(get_osfhandle=lambda fd: fd)})):
        yield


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

    def test_active_windows_and_posix_real_webm_is_whole_bounded_and_uses_only_the_leased_codec(self):
        from omni_core.mini_connected_live_visual import _observe_audio

        try:
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("declared imageio-ffmpeg test dependency unavailable")
        # Use only the wheel binary, never PATH or IMAGEIO_FFMPEG_EXE. The
        # test-only receipt lets the production gateway verify and lease it.
        binaries = list((Path(imageio_ffmpeg.__file__).resolve().parent / "binaries").glob("ffmpeg-*"))
        if not binaries:
            self.skipTest("imageio-ffmpeg has no bundled fixture executable")
        self.assertEqual(len(binaries), 1, "expected the locked imageio-ffmpeg wheel binary")
        machine = sysconfig.get_platform() if sys.platform == "win32" else platform.machine().lower()
        arch = {"win-amd64": "x64", "win-arm64": "arm64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine)
        if arch is None:
            self.skipTest(f"no verified codec fixture for {machine}")
        target = f"{sys.platform}-{arch}"
        scratch = tempfile.TemporaryDirectory(prefix="omni-audio-codec-")
        self.addCleanup(scratch.cleanup)
        cache = Path(scratch.name).resolve()
        artifact_hash = hashlib.sha256(b"omni-encoded-audio-test-fixture").hexdigest()
        directory = cache / f"{target}-{artifact_hash}"
        directory.mkdir()
        executable = directory / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
        shutil.copy2(binaries[0], executable)
        digest = hashlib.sha256()
        with executable.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        binary = {"sha256": digest.hexdigest(), "sizeBytes": executable.stat().st_size}
        (directory / "receipt.json").write_text(json.dumps({"schemaVersion": 1,
            "artifactSha256": artifact_hash, "artifact": {"target": target, "binary": binary}}), encoding="utf-8")
        configuration = {"executablePath": str(executable), "artifactSha256": artifact_hash,
            "binarySha256": binary["sha256"], "binarySizeBytes": binary["sizeBytes"], "target": target}
        notifications = []
        gateway = CodecRuntimeGateway(lambda *event: notifications.append(event),
            environment={"OMNI_VIDEO_RUNTIME_CACHE_ROOT": str(cache)})
        gateway.configure(configuration)

        frames = 12003  # One 750 ms recorder clip, with a nonempty final window.
        raw = wav([1200] * 4096 + [-1800] * 4096 + [2700] * (frames - 8192), 16000)
        command = [str(executable), "-nostdin", "-v", "error"]
        encoded = subprocess.run([*command, "-f", "wav", "-i", "pipe:0",
            "-c:a", "libopus", "-b:a", "128k", "-f", "webm", "pipe:1"], input=raw, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=10, check=True).stdout
        self.assertGreater(len(encoded), 4096)
        expected = subprocess.run([*command, "-i", "pipe:0", "-ac", "1", "-ar", "16000",
            "-f", "f32le", "pipe:1"], input=encoded, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=10, check=True).stdout
        self.assertEqual(len(expected), 4 * frames)

        witnessed = []
        brain = fixture()
        brain.config.audio_samples = 4096
        brain._video_runtime_executable = lambda purpose: gateway.lease("fixture-audio", purpose)

        def used_codec(path):
            witnessed.append(gateway.used_verified_capture_configuration(brain_id="fixture-audio", executable=path))

        # On Windows this is the production Win32 pipe path: do not install
        # the POSIX-only stand-ins or patch the native OS adapter.
        transports = [(sys.platform, nullcontext())]
        if os.name == "posix":
            transports.append(("simulated-win32", windows_pipe_backend()))
        for backend, transport in transports:
            with self.subTest(backend=backend), transport:
                def observe(request, maximum):
                    deadline = time.monotonic() + 5
                    stopped = lambda: time.monotonic() >= deadline
                    owner = CodecOwner(request, "fixture-audio", stream_id="mic-session")
                    with gateway.pinned_scope(owner, stopped, configuration):
                        return _observe_audio(brain, encoded, "audio/webm", {"durationMs": 750}, stopped,
                            used_codec=used_codec, max_model_samples=maximum, active_pipe=True)

                _, receipt = observe("short-clip", frames)
                values = torch.cat([window.flatten() for window in brain.modalities.calls])
                self.assertEqual(values[:frames].numpy().tobytes(), expected)
                self.assertEqual(values[frames:].abs().sum().item(), 0)
                self.assertEqual((receipt["modelSamples"], receipt["decodedWindows"], receipt["tailSamples"]), (12003, 3, 3811))
                self.assertEqual(receipt["sourceSha256"], hashlib.sha256(encoded).hexdigest())
                self.assertEqual(witnessed, [configuration])
                self.assertEqual(gateway.leases, {})
                witnessed.clear()
                brain.modalities.calls.clear()
                with self.assertRaisesRegex(ValueError, "no partial clip was accepted"):
                    observe("over-limit-clip", 8192)
                self.assertEqual(len(brain.modalities.calls), 2)
                self.assertEqual(witnessed, [])
                self.assertEqual(gateway.leases, {})
                brain.modalities.calls.clear()
        self.assertEqual(notifications, [])
        self.assertTrue(brain.modalities.training)
        self.assertEqual(brain.resource_policy.live, 0)

    def test_active_windows_recorder_admission_demands_same_session_witness_and_unchanged_pin(self):
        from omni_core import mini_connected_live_visual as capture

        notifications = []
        gateway = CodecRuntimeGateway(lambda *event: notifications.append(event), environment={},
            verify=lambda configuration, **_options: configuration)
        configuration = {"executablePath": "managed-ffmpeg.exe", "artifactSha256": "a" * 64,
            "binarySha256": "b" * 64, "binarySizeBytes": 1, "target": "win32-x64"}
        gateway.configure(configuration)
        owner = SimpleNamespace(worker=SimpleNamespace(_codec_gateway=gateway), audio_clip_ms=750, recorder_codecs={})
        with patch.object(capture, "os", SimpleNamespace(name="nt")):
            self.assertIsNone(capture.admitted_mini_recorder(owner))
            with gateway.scope(CodecOwner("idle-clip-request", "brain", stream_id="mic-session"), lambda: False):
                with gateway.lease("brain", "decode-live-audio") as executable:
                    owner.recorder_codecs["audio/webm"] = gateway.used_verified_capture_configuration(brain_id="brain", executable=executable)
            self.assertEqual(capture.admitted_mini_recorder(owner), {"mimeTypes": ["audio/webm"], "durationMs": 750,
                "artifactSha256": "a" * 64, "binarySha256": "b" * 64})
            gateway.configure({**configuration, "binarySha256": "c" * 64})
            self.assertIsNone(capture.admitted_mini_recorder(owner))
        self.assertEqual(notifications, [])
        self.assertEqual(gateway.leases, {})

    def test_active_windows_retires_a_child_that_stalls_both_pipes_at_deadline(self):
        brain = fixture()
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        receipt = {"modelSamples": 0, "decodedWindows": 0}
        try:
            with windows_pipe_backend():
                began = time.monotonic()
                with self.assertRaises(InterruptedError):
                    list(audio._active_encoded_pipe(brain, process, b"a" * (1024 * 1024), receipt,
                        lambda: time.monotonic() >= began + .25))
                self.assertLess(time.monotonic() - began, 3)
            self.assertEqual(receipt, {"modelSamples": 0, "decodedWindows": 0})
            self.assertIsNotNone(process.poll())
            self.assertTrue(process.stdin.closed and process.stdout.closed)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=3)
            process.stdin.close()
            process.stdout.close()

    def test_active_windows_rejects_a_child_closing_input_before_full_clip(self):
        brain = fixture()
        process = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        receipt = {"modelSamples": 0, "decodedWindows": 0}
        try:
            with windows_pipe_backend():
                deadline = time.monotonic() + 3
                with self.assertRaisesRegex(ValueError, "did not consume its complete capture"):
                    list(audio._active_encoded_pipe(brain, process, b"a" * (1024 * 1024), receipt,
                        lambda: time.monotonic() >= deadline))
            self.assertEqual(receipt, {"modelSamples": 0, "decodedWindows": 0})
            self.assertIsNotNone(process.poll())
            self.assertTrue(process.stdin.closed and process.stdout.closed)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=3)
            process.stdin.close()
            process.stdout.close()


if __name__ == "__main__": unittest.main()
