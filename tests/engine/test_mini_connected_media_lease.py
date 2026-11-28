from pathlib import Path
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from threading import get_ident, RLock
from types import SimpleNamespace

import pytest
import torch

from spontaneous_output import checked_output_directory
from omni_core.offload import NeuralStateResourcePause
from omni_core.persistence import EventLog
from tests.engine.test_mini_connected_app_input import connected_app
from worker import ChatSteeringState, DeferredEventLog, InlineGeneration, RpcFault, Worker


ORIGIN = {"kind": "spontaneous", "authority": "main-organic-action", "actionEventId": "native-action"}


class _MediaOwner:
    def __init__(self, **values):
        self.__dict__.update(values)


@pytest.fixture
def mounted_media(tmp_path, monkeypatch):
    worker = Worker()
    monkeypatch.setattr(worker, "notify", lambda *_args, **_kwargs: None)
    storage = tmp_path / "connected-mini-fixture"
    engine = storage / "engine"
    (engine / "artifacts").mkdir(parents=True)
    (engine / "artifacts" / "previous.png").write_bytes(b"previous user artifact")
    events, calls = [], []
    mount = SimpleNamespace(retiring=False, checkpoint=SimpleNamespace(selected_root={}), request=SimpleNamespace(
        storage=storage, lease=object(), plan=SimpleNamespace(require=lambda path: path == storage)))

    def require_authority(current_worker, current_brain, _job):
        assert worker is current_worker and worker.brains[storage.name] is current_brain

    def decode(*, owned_output_directory, **_kwargs):
        calls.append(owned_output_directory)
        directory = checked_output_directory(engine, owned_output_directory)
        target = directory / ("a" * 64 + ".png")
        target.write_bytes(b"synthetic image artifact")
        return {"path": str(target), "modality": "image", "dataUrl": "data:image/png;base64,c2FtcGxl"}

    mount.require_owner = lambda: None
    mount.require_checkpoint_authority = require_authority
    mount.worker = worker
    mount.request.worker = worker
    mount.request.thread = get_ident()
    brain = _MediaOwner(brain_id=storage.name, storage_path=storage, engine_path=engine,
        config=SimpleNamespace(hardware_tier="micro"),
        _mini_connected_mount=mount, _mini_connected_cortex=SimpleNamespace(
            _require=lambda: (SimpleNamespace(config=SimpleNamespace(image_enabled=True)),) * 2),
        resource_policy=SimpleNamespace(require_disk=lambda _bytes, _reason: None, reserve_ram=lambda *_: nullcontext()),
        events=SimpleNamespace(append=lambda *args, **kwargs: events.append((args, kwargs)),
            append_once=lambda *args, **kwargs: events.append((args, kwargs))),
        generate_modality=decode, close=lambda: None)
    worker.brains[brain.brain_id] = brain

    def rpc(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": method, "method": method, "accelerationEnabled": False,
            "params": {"brainId": brain.brain_id, "storagePath": str(storage), **params}})["result"]

    try:
        yield rpc, brain, mount, events, calls
    finally:
        worker.shutdown({}, None)


def test_connected_mini_writes_one_direct_result_to_the_owned_ephemeral_directory(mounted_media):
    rpc, brain, _, events, calls = mounted_media
    receipt = rpc("authorize_spontaneous_output", jobId="media-job", origin=ORIGIN)
    secret = receipt["leaseId"]
    assert receipt["retention"] == "ephemeral-spontaneous"
    result = rpc("generate_modality", jobId="media-job", modality="image", spontaneousOutputLeaseId=secret)
    target = Path(result["path"])
    assert target.parent == brain.engine_path / ".spontaneous-imagination" / secret
    assert target.read_bytes() == b"synthetic image artifact"
    assert "dataUrl" not in result and "dataUrl" not in events[-1][0][1]["result"]
    with pytest.raises(RpcFault, match="already consumed"):
        rpc("generate_modality", jobId="media-job", modality="image", spontaneousOutputLeaseId=secret)
    assert calls == [target.parent]
    assert [row[0][0] for row in events] == ["job-start", "job-complete"]


def test_connected_mini_refuses_changed_or_missing_custody_without_direct_fallback(mounted_media):
    rpc, brain, _, events, calls = mounted_media
    with pytest.raises(RpcFault, match="main organic job ownership"):
        rpc("authorize_spontaneous_output", jobId="media-job", origin={"kind": "spontaneous"})
    receipt = rpc("authorize_spontaneous_output", jobId="media-job", origin=ORIGIN)
    secret = receipt["leaseId"]
    for job, supplied in (("media-job", {}), ("media-job", {"spontaneousOutputLeaseId": "0" * 64}),
                          ("another-job", {"spontaneousOutputLeaseId": secret}),
                          ("media-job", {"spontaneousOutputLeaseId": secret, "inlineClaimRequired": True}),
                          ("media-job", {"spontaneousOutputLeaseId": secret, "inputPath": "/unowned/reference.png"})):
        with pytest.raises(RpcFault):
            rpc("generate_modality", jobId=job, modality="image", **supplied)
    assert not events and not calls
    result = rpc("generate_modality", jobId="different-direct-job", modality="image")
    assert Path(result["path"]).parent == brain.engine_path / "artifacts"
    assert "dataUrl" in result
    assert calls == [None]


def test_connected_mini_unload_retires_owned_media_without_touching_user_artifacts(mounted_media):
    rpc, brain, _, _, _ = mounted_media
    receipt = rpc("authorize_spontaneous_output", jobId="media-job", origin=ORIGIN)
    result = rpc("generate_modality", jobId="media-job", modality="image", spontaneousOutputLeaseId=receipt["leaseId"])
    target = Path(result["path"])
    unloaded = rpc("unload")
    assert unloaded["unloaded"] and unloaded["temporaryMediaCleanup"]["complete"]
    assert not target.parent.exists()
    assert (brain.engine_path / "artifacts" / "previous.png").read_bytes() == b"previous user artifact"


def test_connected_mini_media_lease_cannot_move_to_a_replacement_mount(mounted_media):
    rpc, brain, mount, events, calls = mounted_media
    receipt = rpc("authorize_spontaneous_output", jobId="media-job", origin=ORIGIN)
    secret = receipt["leaseId"]
    mount.request.lease = object()
    with pytest.raises(RpcFault, match="absent, changed or already consumed"):
        rpc("generate_modality", jobId="media-job", modality="image", spontaneousOutputLeaseId=secret)
    assert not events and not calls
    assert rpc("discard_spontaneous_output", jobId="media-job", leaseId=secret)["discarded"]
    assert not (brain.engine_path / ".spontaneous-imagination" / secret).exists()


def _retained_mini_file(brain, mount):
    action = "c" * 32
    params = {"jobId": "inline-job", "modality": "image", "neuralActionId": action, "inlineClaimRequired": True,
        "conceptIds": ["mini-region-0/" + "e" * 24]}
    staging = brain.engine_path / ".inline-imagination" / action
    artifacts = staging / "artifacts"
    artifacts.mkdir(parents=True)
    content = b"the original inline output"
    checksum = sha256(content).hexdigest()
    artifact = artifacts / f"{checksum}.png"
    artifact.write_bytes(content)
    result = Future()
    result.set_result({"brainId": brain.brain_id, "modality": "image", "path": str(artifact),
        "artifactSha256": checksum, "mimeType": "image/png"})
    record = InlineGeneration(brain.brain_id, action, "original-turn", Worker._inline_signature(params), staging,
        DeferredEventLog(), future=result, snapshot_started=True)
    record.mini_owner = mount.request.lease
    info = staging.stat()
    record.mini_stage_identity = (info.st_dev, info.st_ino)
    record.finished.set()
    mount.worker._inline_generations[(brain.brain_id, action)] = record
    return params, record, artifact, content


def test_connected_mini_inline_claim_moves_only_the_completed_original_artifact(mounted_media):
    rpc, brain, mount, _events, direct_calls = mounted_media
    params, record, artifact, content = _retained_mini_file(brain, mount)
    action, staging = record.action_id, record.staging_root
    with pytest.raises(RpcFault):
        rpc("generate_modality", **{**params, "prompt": "changed"})
    assert artifact.exists() and not direct_calls
    claim = rpc("generate_modality", **params)
    assert claim["neuralActionId"] == action and claim["generatedDuringChat"]
    assert Path(claim["path"]).read_bytes() == content and Path(claim["path"]).parent == brain.engine_path / "artifacts"
    with pytest.raises(RpcFault):
        rpc("generate_modality", **params)
    assert not direct_calls and not staging.exists()


@pytest.mark.parametrize("after_chat", [False, True])
def test_connected_mini_promoted_inline_receipt_survives_worker_without_a_second_render(mounted_media, after_chat, monkeypatch):
    from omni_core import mini_connected_inline_receipt as terminal
    from omni_core.ultra_inherited_imagination_files import native_tool_claim_id

    rpc, brain, mount, _events, direct_calls = mounted_media
    params, record, staged, content = _retained_mini_file(brain, mount)
    brain._attention_epoch = lambda: 0
    graph_sha = "2" * 64
    mount.checkpoint.selected_root["architectureSha256"] = graph_sha
    session = ChatSteeringState(brain.brain_id, record.stream_id, request_id="chat-request")
    session.generation_open = session.claimed = True
    session.imagination_grant = "auto"
    action = {"kind": "imagine", "toolId": "modality.imagine", "action": "generate", "arguments": params}
    session.imagination_actions[record.action_id] = action
    mount.worker._chat_steering[(brain.brain_id, record.stream_id)] = session
    execution_id = "72e818ae-81aa-4ab1-935c-cbfb5eccb01c"
    args = json.dumps({**params, "chatTurnId": record.stream_id}, separators=(",", ":"))
    argument_sha = sha256(args.encode()).hexdigest()
    binding = {"format": "omni-main-native-tool-intent", "version": 1, "brainId": brain.brain_id,
        "chatTurnId": record.stream_id, "nativeActionId": record.action_id, "actionEventId": "main-event",
        "invocationSha256": "3" * 64}
    intent = {"format": "omni-authorized-tool-intent", "formatVersion": 1, "state": "authorized-before-side-effects",
        "id": execution_id, "brainId": brain.brain_id, "requestId": "main-request", "toolId": "modality.imagine",
        "action": "generate", "argumentSha256": argument_sha, "chatTurnId": record.stream_id,
        "neuralActionId": record.action_id, "permission": "auto", "nativeEffect": binding,
        "rawArgumentValuesRetained": False}
    directory = brain.engine_path / "operational-tool-intents"
    directory.mkdir()
    original = directory / (execution_id + ".json")
    original.write_text(json.dumps(intent))
    intent_sha = sha256(original.read_bytes()).hexdigest()
    claim_id = native_tool_claim_id(brain.brain_id, record.stream_id, record.action_id)
    (directory / (claim_id + ".json")).write_text(json.dumps({**intent, "id": claim_id,
        "nativeClaim": {"format": "omni-main-native-tool-intent-claim", "version": 1,
            "executionId": execution_id, "intentSha256": intent_sha}}))
    if after_chat:
        mount.worker._chat_steering.clear()
    authorized = mount.worker._authorize_inline_imagination({"brainId": brain.brain_id, "streamId": record.stream_id,
        "neuralActionId": record.action_id, "executionId": execution_id, "requestId": "main-request", "intentPath": str(original),
        "argumentsJson": args, "argumentSha256": argument_sha})
    assert authorized["reason"] == "already-owned-auto-inline"
    if after_chat:
        commit = terminal.commit_inline_receipt
        lost_reply = True
        def lost_receipt_ack(*args):
            nonlocal lost_reply
            commit(*args)
            if lost_reply:
                lost_reply = False
                raise OSError("the already committed file receipt lost its acknowledgement")
        monkeypatch.setattr(terminal, "commit_inline_receipt", lost_receipt_ack)
        with pytest.raises(RpcFault) as unknown:
            rpc("generate_modality", **params)
        assert unknown.value.code == -32020 and record.publication_started
    result = rpc("generate_modality", **params)
    mount.worker._inline_generations.clear()  # Later Main/Worker starts without the volatile record.
    assert not staged.exists() and not direct_calls
    proof = json.loads((brain.engine_path / ".mini-connected-inline-receipts" / (execution_id + ".json")).read_bytes())
    assert proof["binding"] == binding and proof["intentSha256"] == intent_sha and proof["architectureSha256"] == graph_sha
    assert proof["jobId"] == "inline-job" and proof["artifactBytes"] == len(content)
    assert proof["artifactPath"] == "artifacts/" + Path(result["path"]).name
    assert not {"path", "dataUrl", "mediaUrl"} & set(proof["output"])
    assert (brain.engine_path / proof["artifactPath"]).read_bytes() == content
    # Re-emitting the same logical action after a crash must not start a
    # speculative render before Main returns the original file-only outcome.
    mount.worker._chat_steering[(brain.brain_id, record.stream_id)] = session
    mount.worker._active_request = ("chat", session.request_id)
    assert mount.worker._start_inline_generation(brain, record.action_id, record.stream_id, action, lambda *_: None) is None


def test_connected_mini_inline_pressure_before_promotion_keeps_the_exact_file(mounted_media):
    rpc, brain, mount, _events, direct_calls = mounted_media
    params, record, artifact, content = _retained_mini_file(brain, mount)
    admitted = False
    @contextmanager
    def reserve(_size, label):
        if "retained inline artifact verification" in label and not admitted:
            raise NeuralStateResourcePause("fixture temporary memory pressure", {"paused": True, "recoverable": True})
        yield
    brain.resource_policy.reserve_ram = reserve
    with pytest.raises(RpcFault) as paused:
        rpc("generate_modality", **params)
    assert paused.value.code == -32020 and artifact.read_bytes() == content
    assert not record.publication_started
    admitted = True
    assert Path(rpc("generate_modality", **params)["path"]).read_bytes() == content
    assert not direct_calls


def test_connected_mini_inline_post_rename_receipt_retries_without_second_file_or_audit(mounted_media, monkeypatch):
    rpc, brain, mount, _events, direct_calls = mounted_media
    params, record, artifact, content = _retained_mini_file(brain, mount)
    record.events.append("modality-generation", {"outputPath": str(artifact), "modality": "image"})
    journal = EventLog(brain.engine_path / "fixture-audit.sqlite3", brain.brain_id)
    brain.events = journal
    actual_append, actual_once = journal.append, getattr(journal, "append_once", None)
    failed_once = False
    def flaky(kind, payload, job_id=None, **kwargs):
        nonlocal failed_once
        saved = actual_once(kind, payload, job_id=job_id, **kwargs) if kwargs and actual_once else actual_append(kind, payload, job_id=job_id)
        if kind == "modality-generation" and not failed_once:
            failed_once = True
            raise OSError("original audit was written but its acknowledgement was lost")
        return saved
    monkeypatch.setattr(journal, "append", flaky)
    monkeypatch.setattr(journal, "append_once", flaky, raising=False)
    try:
        with pytest.raises((RpcFault, OSError)):
            rpc("generate_modality", **params)
        assert failed_once and (brain.brain_id, record.action_id) in mount.worker._inline_generations
        result = rpc("generate_modality", **params)
        assert Path(result["path"]).read_bytes() == content and not direct_calls
        assert [event["kind"] for event in journal.recent()].count("modality-generation") == 1
        assert [event["kind"] for event in journal.recent()].count("job-complete") == 1
        with pytest.raises(RpcFault):
            rpc("generate_modality", **params)
    finally:
        journal.close()


def test_connected_mini_inline_stop_between_hash_and_publication_retires_only_staging(mounted_media, monkeypatch):
    from omni_core import media_streaming_codec

    rpc, brain, mount, _events, direct_calls = mounted_media
    params, record, artifact, _content = _retained_mini_file(brain, mount)
    verify = media_streaming_codec.existing_media_sha256
    def stopped_after_hash(path, **kwargs):
        digest = verify(path, **kwargs)
        mount.worker._cooperative_cancel.set()
        return digest
    monkeypatch.setattr(media_streaming_codec, "existing_media_sha256", stopped_after_hash)
    with pytest.raises(RpcFault) as stopped:
        rpc("generate_modality", **params)
    assert stopped.value.code == -32800
    assert record.cancelled and record.cancellation_notified and not record.blocks_writer()
    assert not artifact.exists() and not direct_calls
    assert [entry.name for entry in (brain.engine_path / "artifacts").iterdir()] == ["previous.png"]


def test_connected_mini_inline_producer_uses_original_chosen_chat_and_one_thread(mounted_media, monkeypatch):
    rpc, brain, mount, _events, direct_calls = mounted_media
    worker, action_id, turn = mount.worker, "d" * 32, "selected-chat"
    cue = torch.tensor([[.2, -.7, .5, .3]])
    original = brain.modalities = torch.nn.Identity()
    brain.device = torch.device("cpu")
    brain.liquid_state = torch.zeros_like(cue)
    brain.config.vsa_dim = 8
    brain.counters, brain.modality_training, brain.installed_modality_packs = {}, {"image": 1}, []
    brain.resource_policy.status = lambda **_: {"memoryPressure": False}
    brain._modality_idea = lambda *_: cue
    brain._modality_idea_evidence = lambda *_: {"sameBrain": True, "activeAssemblyCount": 1}
    regions = tuple(SimpleNamespace(config=SimpleNamespace(image_enabled=True), modalities=torch.nn.Identity()) for _ in range(2))
    brain._mini_connected_cortex._require = lambda: regions
    calls, owner_thread = [], get_ident()
    def render(view, **params):
        assert view.modalities is original and torch.equal(view._modality_idea(), cue)
        assert get_ident() == owner_thread and not params["cancel_check"]()
        assert not view.modalities.training
        calls.append(params)
        payload = b"fixture native original inline artifact"
        digest = sha256(payload).hexdigest()
        directory = view.engine_path / "artifacts"
        directory.mkdir()
        artifact = directory / (digest + ".png")
        artifact.write_bytes(payload)
        return {"brainId": brain.brain_id, "modality": "image", "path": str(artifact), "mimeType": "image/png",
                "artifactSha256": digest}
    del brain.generate_modality
    monkeypatch.setattr(type(brain), "generate_modality", render, raising=False)
    action = {"actionId": action_id, "kind": "imagine", "toolId": "modality.imagine", "action": "generate",
        "arguments": {"modality": "image", "conceptIds": ["mini-region-0/" + "c" * 24]}}
    session = ChatSteeringState(brain.brain_id, turn, request_id="owned-chat")
    session.claimed = True
    session.imagination_grant = "ask"
    session.imagination_actions[action_id] = action
    worker._chat_steering[(brain.brain_id, turn)] = session
    worker._active_request = ("chat", session.request_id)
    assert worker._start_inline_generation(brain, action_id, turn, action, lambda *_: None) is None
    assert not calls
    session.imagination_grant = "auto"
    record = worker._start_inline_generation(brain, action_id, turn, action, lambda *_: None)
    assert len(calls) == 1 and original.training and record.finished.is_set()
    assert record is worker._start_inline_generation(brain, action_id, turn, action, lambda *_: None)
    assert len(calls) == 1
    assert rpc("generate_modality", jobId="inline-job", neuralActionId=action_id, inlineClaimRequired=True,
        **action["arguments"])["generatedDuringChat"] is True
    assert not direct_calls


def test_connected_mini_media_cue_uses_only_the_original_qualified_assemblies(mounted_media):
    from omni_core.mini_connected_memory import MiniConnectedMemory

    _rpc, brain, _mount, _events, _calls = mounted_media
    memory = MiniConnectedMemory.__new__(MiniConnectedMemory)
    memory._require, memory._dimensions, memory._policy = lambda: None, (2, 3), brain.resource_policy
    local = "b" * 24
    memory._members = tuple(SimpleNamespace(identity=SimpleNamespace(region_id=f"mini-region-{i}"),
        memory=SimpleNamespace(_operation=RLock(), _pending=None, assembly_vectors={local: vector}),
        config=SimpleNamespace(vsa_dim=vector.numel()))
        for i, vector in enumerate((torch.tensor([1., -.5]), torch.tensor([.2, -.7, .3]))))
    cue, count = memory._media_reference_cues(["mini-region-1/" + local])
    assert count == 1 and torch.allclose(cue, torch.tensor([0., 0., .2, -.7, .3]))
    with pytest.raises(ValueError, match="qualified"):
        memory._media_reference_cues([local])


def test_connected_mini_organic_media_readiness_needs_selected_original_training(connected_app):
    from omni_core.mini_connected_imagination import selected_mini_media_training

    _rpc, brain, _commits, _learned, stores = connected_app
    assert selected_mini_media_training(brain) == {}
    stamp = "2026-11-26T12:00:00Z"
    fingerprint = sha256(("sensory:image:" + "c" * 64 + ":record").encode()).hexdigest()
    local = sha256(("assembly:" + fingerprint).encode()).hexdigest()[:24]
    @contextmanager
    def original(reference):
        scope, _, assembly = reference.partition("/")
        if assembly != local:
            raise ValueError("not the learned association")
        yield scope, {"source": "media", "kind": "image", "fingerprint": fingerprint}
    brain.memory._owned_chat_assembly = original
    trace = {"id": "a" * 64, "kind": "connected-mini-file-image-ingestion", "created_at": stamp, "attention_epoch": 3,
        "imageIngestion": {"transactionKey": "b" * 64, "contentSha256": "c" * 64, "loss": .12,
            "regions": [{"regionId": name, "wholeRecordAssemblyId": name + "/" + local}
                for name in brain._mini_connected_cortex.region_ids]}}
    brain.traces.append(trace)
    assert selected_mini_media_training(brain) == {}  # Unselected scratch is not original evidence.
    mount = brain._mini_connected_mount
    mount.commit_checkpoint(mount.request.worker, brain, "selected-file", cancelled=lambda: False)
    assert selected_mini_media_training(brain) == {"image": 1}
