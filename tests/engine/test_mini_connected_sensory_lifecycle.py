"""Native sensory lifecycle wiring without a live Worker or brain constructor."""
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import math
from threading import Event, RLock
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from omni_core import mini_connected_lifecycle_runtime as runtime
from omni_core import mini_connected_live_visual as capture
from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.mini_connected_chat_audio import admit_mini_connected_audio_input
from omni_core.mini_connected_lifecycle_store import LifecycleScope
from omni_core.mini_connected_memory import MiniConnectedMemory
from omni_core.recent_token_activity import RecentTokenActivity
from tests.engine.test_native_audio_chat import identity, wave_bytes


class _Bridge:
    def __call__(self, idea):
        return idea

    transpose_projection = __call__


@pytest.fixture
def sensory_brain(monkeypatch, tmp_path):
    monkeypatch.delenv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", raising=False)
    monkeypatch.setattr(runtime, "require_regional_lifecycle_sources", lambda *_: None)
    ledger = NeuralConversationLedger(tmp_path / "sensory.sqlite3", "audio-brain")
    worker = SimpleNamespace(_cooperative_cancel=Event(), _observation_lock=RLock(), _observation_sessions={}, _codec_gateway=None)
    mount = SimpleNamespace(request=SimpleNamespace(worker=worker, storage=tmp_path), retiring=False,
        checkpoint=SimpleNamespace(selected_root={"architectureSha256": "c" * 64}), root_sha256="e" * 64,
        require_owner=lambda: None, require_checkpoint_authority=lambda *_: None)
    policy = SimpleNamespace(reserve_ram=lambda *_: nullcontext())
    memory = MiniConnectedMemory.__new__(MiniConnectedMemory)
    memory._policy, memory._require, memory._joint_recall_audit, memory._dimensions = policy, lambda: None, {}, (2, 2)
    regions, members, states, descriptor_regions = [], [], {}, []
    activity = RecentTokenActivity()
    spikes = ({"regionId": "region-0", "spike_rate": .2}, {"regionId": "region-1", "spike_rate": .6})
    for i, (novelty, spike) in enumerate(zip((.3, .8), spikes, strict=True)):
        def settle(state, *, memory, router, assembly_id, **measured):
            state.activity.append(measured)
            own_source = memory.assembly_by_id[assembly_id]["source"]
            assert own_source == measured["source"] or own_source == "media" and measured["source"].startswith("media-")
            state.cycle += 1
            return {"recurringAssemblyId": ""}

        scope = LifecycleScope(f"source-{i}", ("ab"[i]) * 64, 2)
        state = SimpleNamespace(cycle=0, activity=[])
        state.settle = lambda state=state, **kw: settle(state, **kw)
        states[scope] = state
        descriptor_regions.append({"sourceId": scope.source_id, "rootSha256": scope.root_sha256, "dModel": scope.width})
        leaf = SimpleNamespace(_operation=RLock(), _pending=None, learning=nullcontext, assembly_by_id={}, assembly_vectors={})

        def learn(part, *, fingerprint, kind, source, source_label, importance, child_ids=(), leaf=leaf, novelty=novelty):
            digest = sha256(f"sensory:{kind}:{fingerprint}".encode()).hexdigest()
            local = sha256(f"assembly:{digest}".encode()).hexdigest()[:24]
            created = local not in leaf.assembly_by_id
            leaf.assembly_by_id[local] = {"kind": kind, "source": source, "child_assembly_ids": list(child_ids)}
            leaf.assembly_vectors[local] = part.clone()
            return {"idea_id": local, "assembly_id": local, "vector": part, "novelty": novelty,
                "concept_ids": [], "neuron_ids": [], "assemblies_created": int(created)}

        leaf.learn_vector = learn
        region_identity = SimpleNamespace(region_id=spike["regionId"], parent_id=scope.source_id)
        region = SimpleNamespace(identity=region_identity, config=SimpleNamespace(vsa_dim=2, forgetting_rate=.05, long_term_threshold=.5),
            memory_bridge=_Bridge(), liquid_state=torch.zeros(1, 2),
            liquid=lambda idea, **_: (idea, {"ponder_scale": torch.ones(1), "threshold_offset": torch.zeros(1)}),
            router=SimpleNamespace(route=lambda part, spike=spike, **_: (part, {"spike_rate": spike["spike_rate"]})))
        regions.append(region)
        members.append(SimpleNamespace(identity=region_identity, memory=leaf, config=region.config))
    memory._members = tuple(members)
    decoder = SimpleNamespace(regions=tuple(regions), widths=(2, 2))
    cortex = SimpleNamespace(region_ids=tuple(row["regionId"] for row in spikes), widths=decoder.widths,
        _descriptor={"regions": descriptor_regions}, _require=lambda: tuple(regions))
    brain = SimpleNamespace(brain_id="audio-brain", resource_policy=policy, conversation=ledger, memory=memory,
        _mini_connected_mount=mount, _mini_connected_cortex=cortex, _mini_connected_regional_lifecycles=states,
        config=SimpleNamespace(audio_samples=4, idea_dim=4, spiking_dynamics=True, vector_symbolic_memory=False, working_memory_slots=2),
        decoder=decoder, liquid_state=torch.zeros(1, 4), messages=[], traces=[], current_context={},
        events=SimpleNamespace(append=lambda *_: None),
        working_attention_pager=SimpleNamespace(activate=lambda *_: nullcontext()),
        _check_neural_learning_boundary=lambda *_: None, _attention_epoch=lambda: 0,
        _recent_token_activity=lambda: activity, _cool_recent_dialogue=lambda: None,
        _append_replay=lambda *_, **__: None, _append_working_memory=lambda *_, **__: None)
    brain._preview_chat_experience = lambda text, cue, hits: {"idea": cue.reshape(1, -1), "spiking": {"regions": spikes},
        "training": {"loss": 0.}, "preview": True}
    commits = []

    def commit(owner, controller, operation, *, cancelled):
        assert owner is worker and controller is brain and not cancelled()
        ledger.backfill(brain.messages, brain.traces)
        commits.append((operation, tuple(value.cycle for value in states.values())))

    mount.commit_checkpoint = commit
    try:
        yield brain, tuple(states.values()), commits
    finally:
        ledger.close()


def test_typed_audio_selects_measured_regional_lifecycles_only_on_new_admission(sensory_brain):
    brain, states, commits = sensory_brain
    audio = identity()
    decoded = {"sourceBytes": audio["attachment"]["bytes"], "sourceSha256": audio["attachment"]["contentSha256"],
        "decodedWindows": 2, "modelSamples": 7, "modelSampleRate": 16000, "wholeInputTraversed": True,
        "nativeSensory": True, "transcriptUsed": False}
    cue = torch.tensor([.5, .2, .3, .4])
    receipt, message, _ = admit_mini_connected_audio_input(brain, "audio-turn", audio, cue, decoded, None, cancel_check=None)
    assert commits[0][1] == (1, 1)
    assert [row.activity[0]["prediction_error"] for row in states] == [.3, .8]
    assert [row.activity[0]["spike_rate"] for row in states] == [.2, .6]
    assert all(row.activity[0]["source"] == "conversation-audio" for row in states)
    assert message["content"] == ""
    assert admit_mini_connected_audio_input(brain, "audio-turn", audio, cue, {}, receipt, cancel_check=None)[:2] == (receipt, message)
    assert len(commits) == 1 and tuple(row.cycle for row in states) == (1, 1)


@pytest.mark.parametrize("modality,retention", [("image", "neural"), ("video", "neural"), ("audio", "neural"), ("image", "working")])
def test_capture_advances_lifecycle_only_for_each_new_neural_selection(monkeypatch, sensory_brain, modality, retention):
    brain, states, commits = sensory_brain
    mount = brain._mini_connected_mount
    worker = mount.request.worker
    session = SimpleNamespace(session_id="fixture", retired=Event(), retention=retention, capture_revision=0)
    owner = capture._MountedVisualOwner(worker, brain, mount)
    owner.width, owner.height, owner.session = 4, 4, session
    worker._observation_sessions[session.session_id] = session
    brain._mini_connected_visual_owner = owner
    monkeypatch.setattr(capture, "_mounted_graph", lambda _: (mount, brain.memory._members))
    embedding = torch.tensor([[1., 2., 3., 4.]])
    brain._live_visual_embedding = lambda *_a, **_k: (embedding, {})
    monkeypatch.setattr(capture, "_observe_audio", lambda *_a, **_k: (embedding, {}))
    if modality == "audio":
        mime, settings, payload = "audio/wav", {}, wave_bytes()
    else:
        mime, settings = "image/png", {"width": 4, "height": 4}
        with Image.new("RGB", (4, 4)) as frame, BytesIO() as buffer:
            frame.save(buffer, "PNG")
            payload = buffer.getvalue()
    params = {"brainId": brain.brain_id, "storagePath": owner.storage, "sessionId": session.session_id,
        "modality": modality, "mimeType": mime, "dataBase64": "", "packetSha256": sha256(payload).hexdigest(),
        "sequence": 0, "timestampMs": 1, "settings": settings, "captureRevision": 0, "permissionSha256": "f" * 64}

    def decode(_, params):
        return modality, mime, payload, settings, params["sequence"], params["timestampMs"]

    def observe(params):
        return capture.observe_mini_connected_visual(worker, brain, session, owner, params, decode, cancelled=lambda: False)

    if retention == "working":
        from omni_core import mini_connected_working_capture

        monkeypatch.setattr(mini_connected_working_capture, "advance_working_capture", lambda *_, **__: ({}, .4, .5))
        first, proof = observe(params)
        assert first["assemblyId"] is None and not proof["packetCommitted"]
        assert not commits and all(row.cycle == 0 for row in states)
        return
    first, _ = observe(params)
    assert commits[0][1] == (1, 1)
    with pytest.raises(ValueError, match="already selected"):
        observe(params)
    second, _ = observe({**params, "sequence": 1})
    assert [value for _, value in commits] == [(1, 1), (2, 2)]
    assert second["assemblyId"] == first["assemblyId"]
    assert [row.activity[1]["prediction_error"] for row in states] == [.3, .8]
    assert [row.activity[1]["spike_rate"] for row in states] == [.2, .6]


@pytest.mark.parametrize("kind,extension", [("image", "png"), ("audio", "wav"), ("video", "gif"), ("audio", "flac")])
def test_file_media_uses_whole_record_router_activity_and_loss_once(monkeypatch, sensory_brain, tmp_path, kind, extension):
    from omni_core.brain import AdaptiveBrain
    from omni_core import mini_connected_file_audio as audio, mini_connected_file_media as image, mini_connected_file_video as video

    brain, states, commits = sensory_brain
    mount = brain._mini_connected_mount
    worker = mount.request.worker
    hosts = brain.memory._members
    brain.device = torch.device("cpu")
    brain.config.image_size, brain.config.video_frames, brain.config.liquid_dynamics = 4, 2, True
    brain.working_attention_pager.device_tile_budget_bytes = 1024 * 1024
    brain._media_idea = lambda _: torch.zeros(1, 4)
    brain._decode_image = lambda path: AdaptiveBrain._decode_image(brain, path)
    brain._bounded_audio_target = lambda values: AdaptiveBrain._bounded_audio_target(brain, values)
    brain._pcm_mono_values = AdaptiveBrain._pcm_mono_values
    brain._video_window_tensor = lambda frames: AdaptiveBrain._video_window_tensor(brain, frames)
    brain._iter_audio_windows = lambda path, **kw: AdaptiveBrain._iter_audio_windows(brain, path, **kw)
    for region, host in zip(brain.decoder.regions, hosts, strict=True):
        region.modalities = object()
        region.config.audio_enabled = region.config.video_enabled = True
        host.forest = SimpleNamespace(modalities=region.modalities)
    cortex = brain._mini_connected_cortex
    cortex.memory_bridge = _Bridge()
    cortex.liquid = lambda _idea, *, state, elapsed: (state,
        {"ponder_scale": torch.tensor([[3., 5.]]), "threshold_offset": torch.tensor([[.125, .25]])})

    def route(idea, *, steps, learn, threshold_offset):
        assert learn is False and steps == 4 and threshold_offset == (.125, .25)
        return idea + .125, {"regions": ({"regionId": "region-0", "spike_rate": .2}, {"regionId": "region-1", "spike_rate": .6})}

    cortex.route = route
    loss, embedding = .4, torch.tensor([[1., 2., 3., 4.]])
    module, encode, objective = {
        "image": (image, image.ingest_mini_connected_image, "_learn_image_step"),
        "audio": (audio, audio.ingest_mini_connected_audio, "_learn_window"),
        "video": (video, video.ingest_mini_connected_video, "_learn_window"),
    }[kind]
    monkeypatch.setattr(module, "_mounted_graph", lambda _: (mount, hosts))
    monkeypatch.setattr(module, objective, lambda *_: (loss, embedding))
    path = tmp_path / f"source.{extension}"
    if extension == "wav":
        path.write_bytes(wave_bytes(count=7))
    elif extension == "flac":
        soundfile = pytest.importorskip("soundfile")
        soundfile.write(str(path), [.1, -.2, .3, -.4, .3, -.2, .1], 16000)
    else:
        with Image.new("RGB", (4, 4), "red") as first, Image.new("RGB", (4, 4), "blue") as second:
            first.save(path, **({} if kind == "image" else {"save_all": True, "append_images": [second]}))

    def ingest():
        return encode(worker, brain, path, source_name=path.name, content_sha256=sha256(path.read_bytes()).hexdigest(),
            transaction_key="a" * 64)

    result = ingest()
    assert result["modalityLoss"] == loss and commits[0][1] == (1, 1)
    for state, expected, rate in zip(states, ((1 / math.sqrt(5), 2 / math.sqrt(5)), (.6, .8)), (.2, .6), strict=True):
        assert torch.allclose(state.activity[0]["vector"], torch.tanh(torch.tensor([expected])) + .125)
        assert state.activity[0]["prediction_error"] == pytest.approx(1. - math.exp(-loss))
        assert state.activity[0]["source"] == f"media-{kind}" and state.activity[0]["spike_rate"] == rate
    assert ingest()["idempotentCompletion"] and len(commits) == 1 and tuple(row.cycle for row in states) == (1, 1)
