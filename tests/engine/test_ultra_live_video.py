"""Actual sensory/worker methods and tiny video region; never a brain/model."""
from __future__ import annotations

import ast
import copy
import importlib
import hashlib
import io
import math
from pathlib import Path
import threading
import time
import types
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from PIL import Image

import test_ultra_native_construction as base

PACKAGE = base.PACKAGE
V = importlib.import_module(PACKAGE + ".ultra_live_video")
M = importlib.import_module(PACKAGE + ".modalities")
CLOCK = importlib.import_module(PACKAGE + ".ultra_live_clock")
T = base.T
ROOT = Path(__file__).resolve().parents[2]


def method(path, owner_name, name):
    if path in ("engine/omni_core/brain.py", "engine/omni_core/connected_regions.py"):
        # Production guards now import normally. Use the actual class method,
        # not an extracted substitute; constructors remain deliberately unused.
        module_name = "brain" if owner_name == "AdaptiveBrain" else "connected_regions"
        return getattr(getattr(importlib.import_module(PACKAGE + "." + module_name), owner_name), name)
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner_name)
    node = copy.deepcopy(next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name))
    node.decorator_list = []
    source = ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), node], type_ignores=[]))
    scope = {"__name__": PACKAGE + ".live_video_methods", "__package__": PACKAGE,
        "torch": torch, "F": F, "io": io, "math": math, "RpcFault": ValueError,
        "hashlib": hashlib, "time": time, "IMAGINATION_MODALITIES": {"image", "video", "audio"},
        "_iso_now": lambda: "fixture-time"}
    exec(compile(source, str(ROOT / path), "exec"), scope)
    return scope[name]


class ProbeHub:
    def __init__(self):
        self.calls = []
        self.image = types.SimpleNamespace(encode=lambda value: torch.tensor([[.2, .4]]))
    def perception_embedding(self, modality, tensor, **options):
        self.calls.append((modality, tensor.detach().clone(), options))
        return torch.tensor([[.4, .7]])


class VisualBoundary:
    _owned_ultra_live_video_windows = method("engine/omni_core/brain.py", "AdaptiveBrain", "_owned_ultra_live_video_windows")
    _owned_live_video_windows = method("engine/omni_core/brain.py", "AdaptiveBrain", "_owned_live_video_windows")
    _live_visual_embedding = method("engine/omni_core/brain.py", "AdaptiveBrain", "_live_visual_embedding")
    def __init__(self, window=None, *, tier="ultra-workstation"):
        self.brain_id = "fixture:video"
        self.config = types.SimpleNamespace(hardware_tier=tier, image_size=4, video_frames=3, working_memory_slots=2)
        if window is not None:
            if tier == "ultra-workstation": self._ultra_live_video_windows = window
            else: self._live_video_windows = window
        self.device = torch.device("cpu")
        self.modalities = ProbeHub()
        self.memory = types.SimpleNamespace(space=types.SimpleNamespace(symbol=lambda _name: torch.ones(2)))
    def _idea_model_vector(self, vector): return vector.reshape(1, -1)
    def _resource_readings(self): return {"availableMemoryBytes": 1024 * 1024}


class PacketBoundary(VisualBoundary):
    _owned_ultra_live_observation_clocks = method("engine/omni_core/brain.py", "AdaptiveBrain", "_owned_ultra_live_observation_clocks")
    _integrate_live_packet = method("engine/omni_core/brain.py", "AdaptiveBrain", "_integrate_live_packet")
    observe_live_packet = method("engine/omni_core/brain.py", "AdaptiveBrain", "observe_live_packet")
    condition_live_packet = method("engine/omni_core/brain.py", "AdaptiveBrain", "condition_live_packet")
    def __init__(self, window, clocks):
        super().__init__(window)
        self._ultra_live_observation_clocks = clocks
        self.config.liquid_dynamics = False
        self.memory.assembly_by_id = {}
        self.current_context, self.working, self.intervals = {}, [], []
        self.events = types.SimpleNamespace(append=lambda *_args: None)
        self.liquid_state = torch.ones((1, 2))
        self.router = types.SimpleNamespace(route=lambda value, **_options: (value, {"spike_rate": .2}))
    def _sensory_substrate_vector(self, value, *_args): return value
    def liquid(self, value, **_options):
        self.intervals.append(_options["elapsed"])
        return value, {"ponder_scale": torch.tensor(2.), "threshold_offset": torch.tensor(0.)}
    def _append_working_memory(self, value, **options): self.working.append((value, options))
    def idea_adapter(self, value): return value
    def _owned_activity_clock(self): return types.SimpleNamespace(now=lambda: 17.0)


class LiveVideoCases(unittest.TestCase):
    setUpClass = classmethod(lambda cls: torch.set_num_threads(1))
    setUp = base.DirectConstructionCases.setUp
    cleanup = base.DirectConstructionCases.cleanup
    backend = base.DirectConstructionCases.backend
    build = base.DirectConstructionCases.build

    def owner(self):
        owner = V.UltraLiveVideoWindows("fixture:video", max_frames=3, resources=self.ledger.hooks())
        def cleanup():
            self.ledger.probe = self.ledger.deny = self.ledger.fail_release = None
            owner.retry_cleanup(); owner.close()
        self.addCleanup(cleanup)
        return owner

    def clocks(self):
        owner = CLOCK.UltraLiveObservationClocks("fixture:video", resources=self.ledger.hooks())
        def cleanup():
            self.ledger.probe = self.ledger.deny = self.ledger.fail_release = None
            owner.retry_cleanup(); owner.close()
        self.addCleanup(cleanup)
        return owner

    @staticmethod
    def png(value):
        data = io.BytesIO()
        Image.new("RGB", (4, 4), (value, value // 2, 255 - value)).save(data, format="PNG")
        return data.getvalue()

    def visual(self, brain, sequence, value, *, session="camera"):
        return brain._live_visual_embedding(self.png(value), "video", {},
            capture_stamp=T.ObservationStamp(session, sequence, 100.0 + sequence, 1.0 + sequence / 10),
            capture_media_type="image/png")

    def test_actual_visual_path_uses_distinct_ordered_samples_and_true_partial_length(self):
        owner = self.owner(); brain = VisualBoundary(owner)
        _, first = self.visual(brain, 0, 20)
        self.assertEqual(brain.modalities.calls[-1][1].shape[2], 1)
        self.assertEqual(first["frameValidity"], [False, False, True])
        _, second = self.visual(brain, 1, 160)
        tensor = brain.modalities.calls[-1][1]
        self.assertEqual(tensor.shape, (1, 3, 2, 4, 4))
        self.assertNotEqual(float(tensor[:, :, 0].mean()), float(tensor[:, :, 1].mean()))
        self.assertEqual(second["frameSequences"], [0, 1])
        self.assertEqual(second["temporalFrames"], 2)
        self.assertEqual(second["temporalPadding"], "none")
        self.assertTrue(brain.modalities.calls[-1][2]["live_sequence"])
        self.visual(brain, 2, 60); _, last = self.visual(brain, 3, 80)
        self.assertEqual(last["frameSequences"], [1, 2, 3])

    def test_ordinary_tiers_use_distinct_real_frames_and_their_own_resource_policy(self):
        for tier in ("micro", "personal", "gpu", "workstation"):
            brain = VisualBoundary(tier=tier)
            def reserve(size, purpose):
                token = self.ledger.reserve(size, purpose)
                return types.SimpleNamespace(release=lambda: self.ledger.release(token))
            brain.resource_policy = types.SimpleNamespace(reserve_ram=reserve)
            _, first = self.visual(brain, 0, 40)
            self.addCleanup(brain._live_video_windows.close)
            self.assertEqual(first["temporalFrames"], 1)
            _, info = self.visual(brain, 1, 180)
            tensor = brain.modalities.calls[-1][1]
            self.assertFalse(torch.equal(tensor[:, :, 0], tensor[:, :, 1]))
            self.assertEqual(tensor.shape[2], 2)
            self.assertEqual(brain.modalities.calls[-1][2], {"live_sequence": True})
            self.assertEqual(info["frameSequences"], [0, 1])
            self.assertTrue(info["realFrameSequence"])
            self.assertEqual(info["temporalPadding"], "none")
            self.assertFalse(hasattr(brain, "_ultra_live_video_windows"))

    def test_ordinary_stop_and_unload_release_real_frame_sources(self):
        for tier in ("personal", "workstation"):
            owner = self.owner(); brain = VisualBoundary(owner, tier=tier)
            self.visual(brain, 0, 40)
            session = types.SimpleNamespace(brain_id=brain.brain_id, retired=threading.Event())
            host = types.SimpleNamespace(_observation_lock=threading.RLock(),
                _observation_sessions={"camera": session}, brains={brain.brain_id: brain},
                _observation_session_payload=lambda _session: {"sessionId": "camera"})
            method("engine/worker.py", "Worker", "_finish_observation")(host, {"sessionId": "camera"}, cancelled=False)
            self.assertTrue(session.retired.is_set()); self.assertFalse(owner._sessions)
            self.visual(brain, 0, 90, session="restarted")
            method("engine/omni_core/brain.py", "AdaptiveBrain", "_close_live_video_windows")(brain)
            self.assertTrue(owner._closed); self.assertFalse(owner._sessions)

    def test_capture_stop_releases_pixels_and_another_capture_starts_without_fake_history(self):
        owner = self.owner(); brain = VisualBoundary(owner)
        self.visual(brain, 0, 20)
        self.assertTrue(owner._sessions)
        owner.close_session("camera")
        self.assertFalse(owner._sessions)
        _, info = self.visual(brain, 0, 200, session="new-camera")
        self.assertEqual(info["frameSequences"], [0])
        self.assertEqual(info["temporalFrames"], 1)

    def test_admission_refusal_preserves_the_previous_real_window(self):
        owner = self.owner(); brain = VisualBoundary(owner)
        self.visual(brain, 0, 20)
        self.ledger.deny = "real recent video frame"
        with self.assertRaisesRegex(RuntimeError, "allocation refusal"):
            self.visual(brain, 1, 80)
        _, info = self.visual(brain, 1, 80)
        self.assertEqual(info["frameSequences"], [0, 1])
        self.ledger.deny = "decoding and temporal input"
        with self.assertRaisesRegex(RuntimeError, "allocation refusal"):
            self.visual(brain, 2, 160)
        _, info = self.visual(brain, 2, 160)
        self.assertEqual(info["frameSequences"], [0, 1, 2])

    def test_resource_callbacks_cannot_close_or_reenter_the_live_window(self):
        owner = self.owner(); brain = VisualBoundary(owner)
        attempted = []
        def callback(label):
            if "decoding and temporal input" not in label: return
            try: owner.close_session("camera")
            except RuntimeError: attempted.append(True)
            else: self.fail("live decode admission recursively closed its source window")
        self.ledger.probe = callback
        self.visual(brain, 0, 20)
        self.ledger.probe = None
        self.assertTrue(attempted)

    def test_exact_capture_identity_is_required_and_duplicate_is_not_readmitted(self):
        owner = self.owner(); brain = VisualBoundary(owner)
        with self.assertRaisesRegex(ValueError, "capture identity"):
            brain._live_visual_embedding(self.png(20), "video", {})
        self.visual(brain, 0, 20)
        _, info = self.visual(brain, 0, 20)
        self.assertEqual(info["frameSequences"], [0])
        with self.assertRaisesRegex(ValueError, "changed.*identity"):
            self.visual(brain, 0, 60)

    def test_actual_worker_stop_retires_capture_and_owned_window(self):
        owner = self.owner(); brain = VisualBoundary(owner)
        self.visual(brain, 0, 20)
        session = types.SimpleNamespace(brain_id=brain.brain_id, retired=threading.Event())
        host = types.SimpleNamespace(_observation_lock=threading.RLock(),
            _observation_sessions={"camera": session}, brains={brain.brain_id: brain},
            _observation_session_payload=lambda _session: {"sessionId": "camera"})
        finish = method("engine/worker.py", "Worker", "_finish_observation")
        result = finish(host, {"sessionId": "camera"}, cancelled=False)
        self.assertEqual(result["state"], "stopped")
        self.assertTrue(session.retired.is_set())
        self.assertFalse(owner._sessions)

    def test_actual_packet_and_midreply_conditioning_paths_supply_real_capture_identity(self):
        owner = self.owner(); brain = PacketBoundary(owner, self.clocks())
        first = brain.observe_live_packet(modality="video", mime_type="image/png", payload=self.png(20),
            session_id="camera", sequence=0, timestamp_ms=100., retention="working")
        second, conditioning = brain.condition_live_packet(None, modality="video", mime_type="image/png", payload=self.png(80),
            session_id="camera", sequence=1, timestamp_ms=250., retention="working")
        self.assertEqual(first["perception"]["frameSequences"], [0])
        self.assertEqual(second["perception"]["frameSequences"], [0, 1])
        self.assertEqual(second["perception"]["frameMonotonicSeconds"], [.1, .25])
        self.assertFalse(first["rawPacketStored"] or second["rawPacketStored"])
        self.assertEqual(len(brain.working), 2)
        self.assertTrue(bool(torch.isfinite(conditioning).all()))

    def test_actual_brain_close_hook_releases_transient_frames_without_snapshotting_them(self):
        owner = self.owner(); brain = VisualBoundary(owner)
        self.visual(brain, 0, 20)
        close = method("engine/omni_core/brain.py", "AdaptiveBrain", "_close_live_video_windows")
        close(brain)
        self.assertTrue(owner._closed)
        self.assertFalse(owner._sessions)
        self.assertEqual(self.ledger.held, {})
        tree = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        close_body = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "close")
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_close_live_video_windows" for node in ast.walk(close_body)))

    def test_actual_same_brain_packed_video_region_uses_temporal_and_liquid_modules(self):
        backend = self.backend()
        result = self.build(backend, lambda: M.TinyVideoImagination(2, 4, 3, channels=1))
        region = result.module
        source = torch.tensor([-.5, .5]).reshape(1, 1, 2, 1, 1).expand(1, 3, 2, 4, 4)
        calls = []
        handle = region.temporal.register_forward_hook(lambda _module, args, _result: calls.append(args[0].shape[2]))
        self.addCleanup(handle.remove)
        with torch.no_grad():
            actual = region.encode_live_sequence(source)
            expected = F.normalize(region.encoder_projection(region._evolve(region.encoder(source)).mean(dim=(2, 3, 4))), dim=-1)
            single = region.encode_live_sequence(source[:, :, :1])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(calls, [2, 2, 1])
        self.assertTrue(bool(torch.isfinite(single).all()))
        self.assertTrue(all(type(owner.matrix) is base.C.UltraConnectionMatrix for owner in result.owners))

    def test_real_live_motion_passes_evolved_encoder_maps_to_same_regional_feedback(self):
        backend = self.backend()
        result = self.build(backend, lambda: M.TinyVideoImagination(2, 4, 3, channels=1))
        region, calls = result.module, []
        source = torch.tensor([-.5, .5]).reshape(1, 1, 2, 1, 1).expand(1, 3, 2, 4, 4)
        def sensory(modality, latent, base_vector, concept=None):
            calls.append((modality, latent.detach().clone(), base_vector.detach().clone()))
            return base_vector.flip(-1)
        # Explicit feedback facade establishes the real call seam, not the
        # learned regional head's quality or its separate native-state tests.
        region.ultra_regional = types.SimpleNamespace(sensory=sensory)
        with torch.no_grad(): actual = region.encode_live_sequence(source)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "video")
        self.assertEqual(calls[0][1].shape[2], 2)
        torch.testing.assert_close(actual, calls[0][2].flip(-1), atol=0, rtol=0)

    def test_connected_regions_preserve_real_temporal_count_when_resizing_spatially(self):
        actual = method("engine/omni_core/connected_regions.py", "ConnectedModalityHub", "perception_embedding")
        hubs = [ProbeHub(), ProbeHub()]
        regions = [types.SimpleNamespace(config=types.SimpleNamespace(image_size=size), modalities=hub)
            for size, hub in zip((4, 8), hubs)]
        class ConnectedBoundary: pass
        connected = ConnectedBoundary()
        connected.widths = [2] * len(regions)
        connected.connected_decoder = types.SimpleNamespace(regions=regions, workspace_exchange=lambda value: value)
        source = torch.tensor([-.5, .5]).reshape(1, 1, 2, 1, 1).expand(1, 3, 2, 4, 4)
        actual(connected, "video", source, live_sequence=True)
        for hub in hubs:
            self.assertEqual(hub.calls[-1][1].shape[2], 2)
            self.assertTrue(hub.calls[-1][2]["live_sequence"])
            self.assertNotEqual(float(hub.calls[-1][1][:, :, 0].mean()), float(hub.calls[-1][1][:, :, 1].mean()))

    def test_real_perception_wrapper_does_not_reuse_snapshot_auto_proof_for_motion(self):
        policy = importlib.import_module(PACKAGE + ".operation_auto_policy")
        calls = []
        class Hub:
            @policy.measured_perception
            def perception(self, modality, tensor, *, live_sequence=False):
                calls.append(live_sequence)
                return tensor
        class Controller:
            def consume(self, *_args): raise AssertionError("snapshot Auto proof cannot qualify temporal motion")
        hub, controller = Hub(), Controller()
        policy.bind_operation_auto(hub, controller)
        value = torch.ones((1, 3, 1, 4, 4))
        self.assertIs(hub.perception("video", value, live_sequence=True), value)
        self.assertEqual(calls, [True])


if __name__ == "__main__": unittest.main()
