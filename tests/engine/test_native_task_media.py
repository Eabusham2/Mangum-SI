"""Owned attachment/codec fixtures and a synthetic sensory hub, no brains."""
from __future__ import annotations

import copy
import hashlib
import io
from pathlib import Path
import sqlite3
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
import wave
from contextlib import contextmanager

import torch
from torch import nn
from PIL import Image

from omni_core.chat_tool_observation import ChatToolObservationInbox
from omni_core.native_task_media import encode_task_media, selected_task_media_output, validate_task_media
from omni_core.ultra_inherited_tool_timing import observation_identity
from omni_core.web_image_observation import canonical, digest


class Policy:
    def __init__(self): self.live, self.refuse = 0, False
    @contextmanager
    def reserve_ram(self, _bytes, _purpose):
        if self.refuse: raise MemoryError("synthetic resource admission refusal")
        self.live += 1
        try: yield
        finally: self.live -= 1
    def check_active_pressure(self, _purpose): pass


class Hub(nn.Module):
    def __init__(self): super().__init__(); self.calls = []
    def perception_embedding(self, kind, tensor, **options):
        self.calls.append((kind, tensor.detach().clone(), options))
        return torch.tensor([[1., float(tensor.mean()) + .3, float(tensor.abs().mean()) + .2, .4]])


def wave_bytes(frames=137, rate=16000):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setnchannels(1); writer.setsampwidth(2); writer.setframerate(rate)
        writer.writeframes(b"\x10\x20" * frames)
    return stream.getvalue()


class NativeTaskMediaCases(unittest.TestCase):
    def fixture(self, kind="image", mime="image/png", payload=None, *, inherited=False, original_turn="file-turn"):
        temporary = tempfile.TemporaryDirectory(prefix="omni-task-media-contract-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name); blobs = root / "attachments" / "blobs"; blobs.mkdir(parents=True)
        if payload is None:
            stream = io.BytesIO(); Image.new("RGB", (4, 4), (30, 180, 70)).save(stream, format="PNG"); payload = stream.getvalue()
        sha = hashlib.sha256(payload).hexdigest(); path = blobs / (sha + ".data"); path.write_bytes(payload)
        owner, action_turn, event = "current-brain", "current-action-turn", "action-event"
        source = {"kind": "local-file", "selectedAt": "2026-11-08T14:00:00Z"}
        state, binding = ("retired", None) if inherited else ("bound", original_turn)
        public = {"format": "omni-chat-task-attachment", "version": 1, "id": "retained-file", "brainId": owner,
            "displayName": "Media fixture", "kind": kind, "mimeType": mime, "contentSha256": sha, "bytes": len(payload),
            "state": state, "turnId": binding, "createdAt": "2026-11-08T14:00:00Z", "updatedAt": "2026-11-08T14:00:01Z"}
        attachment = {"brainId": owner, "turnId": original_turn, "attachmentId": public["id"], "displayName": public["displayName"],
            "kind": kind, "mimeType": mime, "contentSha256": sha, "manifestSha256": digest(public), "bytes": len(payload),
            "relativePath": "attachments/blobs/" + sha + ".data"}
        selected = {"format": "omni-task-media-selection", "version": 1, "brainId": owner, "turnId": action_turn,
            "actionEventId": event, "attachment": attachment,
            "observation": {"state": "pending-native-perception", "rawSourceTextInjected": False, "parametersChanged": False}}
        if inherited:
            selected["inheritedTask"] = {"executionId": "12345678-1234-4234-8234-123456789abc", "reviewSha256": "b" * 64,
                "originalBinding": {"brainId": "original-brain", "turnId": original_turn, "attachmentId": "original-file",
                    "manifestSha256": "c" * 64, "sourceSha256": digest(source)}, "custody": "retired"}
        selected["selectionSha256"] = digest(selected)
        database = sqlite3.connect(root / "attachments" / "registry.sqlite3")
        database.executescript("""CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);
            CREATE TABLE attachments(id TEXT PRIMARY KEY,brain_id TEXT,request_id TEXT,content_sha256 TEXT,manifest_sha256 TEXT,bytes INTEGER,
                mime_type TEXT,kind TEXT,display_name TEXT,source_json TEXT,source_sha256 TEXT,state TEXT,turn_id TEXT,created_at TEXT,updated_at TEXT);""")
        database.execute("INSERT INTO meta VALUES('brainId',?)", (owner,)); database.execute("INSERT INTO meta VALUES('format','omni-chat-task-attachments-1')")
        database.execute("INSERT INTO attachments VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (public["id"], owner, "stage-request", sha, attachment["manifestSha256"],
            len(payload), mime, kind, public["displayName"], canonical(source), digest(source), state, binding, public["createdAt"], public["updatedAt"]))
        database.commit(); database.close()
        brain = SimpleNamespace(brain_id=owner, storage_path=root, resource_policy=Policy(), modalities=Hub(), device=torch.device("cpu"),
            config=SimpleNamespace(image_enabled=True, vision_enabled=True, audio_enabled=True, video_enabled=True,
                image_size=4, video_frames=3, audio_samples=64, idea_dim=4, vsa_dim=8),
            memory=SimpleNamespace(space=SimpleNamespace(symbol=lambda _key: torch.ones(8), bind=lambda a, b: a * b, permute=lambda a, b: a.roll(b))))
        brain._sensory_substrate_vector = lambda embedding, *_args: embedding.flatten().repeat(2)
        brain.learn_experience = lambda *_args, **_kwargs: self.fail("inspect is not permission for a lesson")
        return brain, selected, path

    def observation(self, selected, *, failed=False):
        payload = {"outputPresent": True, "output": selected}
        if failed: payload.update(executionState="failed", dispatchStarted=True, executionError="synthetic failure")
        text = canonical(payload)
        observation = {"format": "omni-chat-tool-observation-v1", "brainId": selected["brainId"], "turnId": selected["turnId"],
            "neuralActionId": "a" * 32, "actionEventId": selected["actionEventId"], "executionId": "12345678-1234-4234-8234-123456789abc",
            "toolId": "task.attachments", "action": "inspect", "completedAt": "2026-11-08T14:00:02Z", "payloadJson": text,
            "payloadSha256": hashlib.sha256(text.encode()).hexdigest()}
        observation["observationId"] = observation_identity(observation)
        inbox = ChatToolObservationInbox(selected["brainId"], selected["turnId"], lambda _bytes: True)
        inbox.register(observation["neuralActionId"], {"kind": "tool", "toolId": "task.attachments", "action": "inspect"})
        self.assertTrue(inbox.offer(observation)["accepted"])
        retained, = inbox.drain(); self.addCleanup(retained.release)
        return retained

    def mini_regions(self, brain, *, enabled=True):
        """Original-region boundaries only: real codec/registry, synthetic heads."""
        brain._mini_connected_mount = SimpleNamespace(retiring=False, require_owner=lambda: None)
        calls = []
        regions, memories = [], []
        for index in range(2):
            name = f"mini-region-{index}"
            def lift(part, index=index):
                calls.append((index, tuple(part.shape)))
                return part.repeat(1, 2)
            bridge = nn.Identity()
            bridge.transpose_projection = lift
            regions.append(SimpleNamespace(identity=SimpleNamespace(region_id=name), memory_bridge=bridge,
                config=SimpleNamespace(vision_enabled=False, image_enabled=enabled or index == 0, audio_enabled=True, video_enabled=True),
                modalities=Hub()))
            memories.append((name, SimpleNamespace(space=SimpleNamespace(dimensions=4, symbol=lambda _key: torch.ones(4),
                bind=lambda a, b: a * b, permute=lambda a, b: a.roll(b)))))
        brain._mini_connected_cortex = SimpleNamespace(widths=(2, 2), _require=lambda: tuple(regions))
        brain.memory.iter_memories = lambda: iter(memories)
        brain._sensory_substrate_vector = lambda *_args: self.fail("joined Mini media must use each of its original regional bridges")
        return calls

    def test_connected_mini_attachment_uses_original_regions_and_exact_liquid_columns(self):
        from omni_core.brain import AdaptiveBrain
        brain, selected, path = self.fixture("audio", "audio/wav", wave_bytes(137))
        calls = self.mini_regions(brain)
        brain.config.liquid_dynamics = True
        brain.liquid_state = torch.zeros(1, 4)
        brain._controller_liquid_activity = lambda _: torch.full((1, 4), .5)
        brain._idea_model_vector = lambda cue: cue.reshape(1, -1)[:, :4]
        brain.idea_adapter = lambda value: value
        brain.memory.vector_for_text = lambda *_args: self.fail("media cannot substitute an encoded descriptor")
        def liquid(cue, *, state, elapsed):
            self.assertTrue(torch.equal(state, torch.full((1, 4), .5)))
            self.assertEqual(elapsed, 1.)
            return torch.ones_like(cue), {"retention": torch.tensor([[.25, .75]])}
        brain.liquid = liquid
        retained = self.observation(selected)
        callback = AdaptiveBrain._generation_observation_callback(brain, lambda: [retained])
        result = callback(torch.zeros(1, 4), 2)
        self.assertTrue(torch.equal(result["memoryBias"], torch.tensor([[.25, .25, .75, .75]])))
        binding, = result["observationBindings"]
        receipt = binding["taskMediaPerception"]
        self.assertEqual(receipt["modelSamples"], 137)
        self.assertFalse(receipt["parametersChanged"] or receipt["rawSourceTextInjected"])
        self.assertEqual(calls, [(0, (1, 2)), (1, (1, 2))] * 3)
        self.assertEqual(path.read_bytes(), wave_bytes(137))

    def test_connected_mini_task_image_requires_all_original_perception_regions(self):
        brain, selected, _path = self.fixture()
        calls = self.mini_regions(brain, enabled=False)
        with self.assertRaisesRegex(ValueError, "original.*regions"):
            with encode_task_media(brain, selected): pass
        self.assertEqual(calls, [])
        self.assertEqual(brain.modalities.calls, [])

    def test_connected_mini_task_video_retains_real_frames_and_embedded_audio_without_learning(self):
        brain, selected, path = self.video_fixture(audio=True)
        calls = self.mini_regions(brain)
        original = path.read_bytes()
        with encode_task_media(brain, selected) as (_cue, receipt):
            self.assertEqual(receipt["sourceFrames"], 5)
            self.assertEqual(receipt["decodedWindows"], 2)
            self.assertTrue(receipt["embeddedAudio"]["perceived"])
            self.assertEqual(receipt["temporalPadding"], "none")
            self.assertFalse(receipt["parametersChanged"])
        self.assertEqual(calls[:4], [(0, (1, 2)), (1, (1, 2))] * 2)
        self.assertTrue(all(kind == "audio" for kind, _tensor, _opt in brain.modalities.calls[2:]))
        self.assertEqual(path.read_bytes(), original)

    def test_registered_inspect_only_preserves_current_action_and_original_file_turn(self):
        _brain, selected, _path = self.fixture(original_turn="prior-warm-file-turn")
        retained = self.observation(selected)
        self.assertEqual(selected_task_media_output(retained), selected)
        self.assertNotEqual(selected["turnId"], selected["attachment"]["turnId"])
        with self.assertRaisesRegex(TypeError, "retained observation"):
            selected_task_media_output(dict(retained))
        retained["actionEventId"] = "different-action"
        with self.assertRaisesRegex(ValueError, "actual native action"):
            selected_task_media_output(retained)
        self.assertIsNone(selected_task_media_output(self.observation(selected, failed=True)))
        self.assertIsNone(selected_task_media_output({"toolId": "task.attachments", "action": "read"}))

    def test_actual_generation_callback_uses_current_native_media_not_descriptor_text(self):
        from omni_core.brain import AdaptiveBrain
        brain, selected, _path = self.fixture("audio", "audio/wav", wave_bytes(137))
        brain.config.liquid_dynamics = False
        brain.liquid_state = torch.zeros(1, 4)
        brain._idea_model_vector = lambda vector: vector.reshape(1, -1)[:, :4]
        brain.idea_adapter = lambda value: value
        def forbidden_text(_text): self.fail("selected media must not be encoded as descriptor/base64 text")
        brain.memory.vector_for_text = forbidden_text
        retained = self.observation(selected)
        releases = []
        retained.allocation = SimpleNamespace(release=lambda: releases.append(True))
        callback = AdaptiveBrain._generation_observation_callback(brain, lambda: [retained])
        before = torch.zeros(1, 4)
        result = callback(before, 2)
        self.assertFalse(torch.equal(result["memoryBias"], before))
        binding, = result["observationBindings"]
        self.assertEqual(binding["taskMediaPerception"]["selectionSha256"], selected["selectionSha256"])
        self.assertEqual(binding["taskMediaPerception"]["modelSamples"], 137)
        self.assertTrue(binding["taskMediaPerception"]["nativeSensory"])
        self.assertFalse(binding["taskMediaPerception"]["parametersChanged"])
        self.assertEqual(releases, [True]); self.assertIsNone(retained.allocation)
        self.assertEqual(brain.resource_policy.live, 0)

    def test_real_image_and_audio_codecs_emit_native_read_only_receipts(self):
        for kind in ("image", "audio"):
            brain, selected, path = (self.fixture() if kind == "image" else self.fixture("audio", "audio/wav", wave_bytes(411, 48000)))
            original = path.read_bytes()
            with encode_task_media(brain, selected, turn_id=selected["turnId"]) as (cue, receipt):
                self.assertEqual(cue.shape, (8,)); self.assertTrue(receipt["wholeInputTraversed"] and receipt["nativeSensory"])
                self.assertFalse(receipt["rawSourceTextInjected"] or receipt["parametersChanged"])
                self.assertEqual(receipt["sourceSha256"], selected["attachment"]["contentSha256"])
                if kind == "audio":
                    self.assertEqual(receipt["sourceSampleRate"], 48000)
                    self.assertEqual(receipt["sourceSampleFrames"], 411)
                    self.assertEqual(receipt["modelSamples"], 137)
            self.assertEqual(path.read_bytes(), original)
            self.assertTrue(brain.modalities.training); self.assertEqual(brain.resource_policy.live, 0)
            self.assertTrue(all(call[0] == kind for call in brain.modalities.calls))

    def test_retired_requires_inherited_custody_and_original_binding_without_retagging(self):
        brain, selected, _path = self.fixture(inherited=True)
        with encode_task_media(brain, selected) as (_cue, receipt): self.assertTrue(receipt["nativeSensory"])
        unreviewed = copy.deepcopy(selected); del unreviewed["inheritedTask"]
        unreviewed["selectionSha256"] = digest({key: value for key, value in unreviewed.items() if key != "selectionSha256"})
        with self.assertRaisesRegex(ValueError, "custody"):
            with encode_task_media(brain, unreviewed): pass
        changed = copy.deepcopy(selected); changed["attachment"]["turnId"] = selected["turnId"]
        changed["selectionSha256"] = digest({key: value for key, value in changed.items() if key != "selectionSha256"})
        with self.assertRaisesRegex(ValueError, "original retired custody"): validate_task_media(changed)
        changed = copy.deepcopy(selected); changed["inheritedTask"] = None
        changed["selectionSha256"] = digest({key: value for key, value in changed.items() if key != "selectionSha256"})
        with self.assertRaisesRegex(ValueError, "original retired custody"): validate_task_media(changed)
        database = sqlite3.connect(brain.storage_path / "attachments" / "registry.sqlite3")
        self.assertEqual(database.execute("SELECT state,turn_id FROM attachments").fetchone(), ("retired", None)); database.close()

    def test_source_registry_scope_and_rcc_refusals_before_sensory_forward(self):
        brain, selected, path = self.fixture()
        with self.assertRaises(ValueError):
            with encode_task_media(brain, selected, turn_id="foreign-turn"): pass
        brain.resource_policy.refuse = True
        with self.assertRaises(MemoryError):
            with encode_task_media(brain, selected): pass
        brain.resource_policy.refuse = False
        payload = path.read_bytes(); path.write_bytes(b"x" * len(payload))
        with self.assertRaisesRegex(ValueError, "approved source hash"):
            with encode_task_media(brain, selected): pass
        path.write_bytes(payload)
        database = sqlite3.connect(brain.storage_path / "attachments" / "registry.sqlite3")
        database.execute("UPDATE attachments SET source_json='{}'"); database.commit(); database.close()
        with self.assertRaisesRegex(ValueError, "selected custody"):
            with encode_task_media(brain, selected): pass
        self.assertEqual(brain.modalities.calls, []); self.assertEqual(brain.resource_policy.live, 0)

    def test_symlink_and_disabled_region_and_cancel_never_produce_receipt(self):
        brain, selected, path = self.fixture()
        brain.config.image_enabled = brain.config.vision_enabled = False
        with self.assertRaisesRegex(ValueError, "disabled"):
            with encode_task_media(brain, selected): pass
        brain.config.image_enabled = True
        with self.assertRaises(InterruptedError):
            with encode_task_media(brain, selected, cancelled=lambda: True): pass
        moved = path.with_suffix(".original"); path.rename(moved); path.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            with encode_task_media(brain, selected): pass
        self.assertEqual(brain.modalities.calls, []); self.assertEqual(brain.resource_policy.live, 0)

    def video_fixture(self, *, audio=False):
        try: import imageio_ffmpeg
        except ImportError: self.skipTest("declared imageio-ffmpeg test dependency unavailable")
        executable = imageio_ffmpeg.get_ffmpeg_exe()
        raw = b"".join(bytes((index * 30, 110, 70)) * 16 for index in range(5))
        command = [executable, "-nostdin", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "4x4",
            "-framerate", "5", "-i", "pipe:0"]
        if audio: command.extend(["-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=16000:duration=1", "-c:a", "pcm_s16le", "-shortest"])
        command.extend(["-c:v", "ffv1", "-f", "matroska", "pipe:1"])
        payload = subprocess.run(command, input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
        brain, selected, path = self.fixture("video", "video/x-matroska", payload)
        brain.config.audio_samples = 4096
        @contextmanager
        def runtime(purpose):
            self.assertIn(purpose, {"decode-video", "decode-audio", "inspect-video-audio"})
            yield executable
        brain._video_runtime_executable = runtime
        return brain, selected, path

    def test_real_video_frame_windows_tail_and_verified_absent_audio(self):
        brain, selected, _path = self.video_fixture()
        with encode_task_media(brain, selected) as (_cue, receipt):
            self.assertEqual(receipt["sourceFrames"], 5); self.assertEqual(receipt["decodedWindows"], 2)
            self.assertEqual(receipt["temporalPadding"], "none")
            self.assertEqual(receipt["embeddedAudio"], {"state": "absent", "perceived": False})
        videos = [call for call in brain.modalities.calls if call[0] == "video"]
        self.assertEqual([call[1].shape[2] for call in videos], [3, 2])
        self.assertTrue(all(call[2]["live_sequence"] for call in videos))
        self.assertEqual(brain.resource_policy.live, 0)

    def test_real_video_embedded_audio_is_perceived_by_original_audio_region(self):
        brain, selected, _path = self.video_fixture(audio=True)
        with encode_task_media(brain, selected) as (_cue, receipt):
            audio = receipt["embeddedAudio"]
            self.assertEqual(audio["state"], "perceived"); self.assertTrue(audio["perceived"] and audio["wholeInputTraversed"])
            self.assertEqual(audio["modelSamples"], 16000)
        self.assertTrue(any(call[0] == "audio" for call in brain.modalities.calls))
        self.assertEqual(brain.resource_policy.live, 0); self.assertTrue(brain.modalities.training)

    def test_video_cancel_and_changed_source_retire_codec_without_partial_success(self):
        brain, selected, _path = self.video_fixture(audio=True)
        with self.assertRaises(InterruptedError):
            with encode_task_media(brain, selected, cancelled=lambda: bool(brain.modalities.calls)): pass
        self.assertEqual(len(brain.modalities.calls), 1)
        self.assertEqual(brain.resource_policy.live, 0); self.assertTrue(brain.modalities.training)
        brain, selected, path = self.video_fixture()
        original = brain.modalities.perception_embedding
        def mutate(kind, tensor, **options):
            result = original(kind, tensor, **options)
            path.write_bytes(path.read_bytes())  # Same bytes, different live identity.
            return result
        brain.modalities.perception_embedding = mutate
        with self.assertRaisesRegex(ValueError, "changed during inspection"):
            with encode_task_media(brain, selected): pass
        self.assertEqual(brain.resource_policy.live, 0); self.assertTrue(brain.modalities.training)


if __name__ == "__main__": unittest.main()
