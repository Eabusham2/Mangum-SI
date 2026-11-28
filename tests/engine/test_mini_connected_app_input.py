from contextlib import contextmanager, nullcontext
from hashlib import sha256
from inspect import unwrap
import json
from types import SimpleNamespace

import pytest

from omni_core.app_chat_input import validate_native_app_chat_input
from omni_core.app_observation import EMPTY_FRONTIER
from omni_core.brain import AdaptiveBrain, ChatGenerationCancelled
from omni_core.conversation_ledger import NeuralConversationLedger
from tests.engine.test_app_chat_input import chat_proof, with_capture
from tests.engine.test_app_observation import observation
from worker import Worker


@pytest.fixture
def connected_app(tmp_path, monkeypatch):
    from omni_core import mini_connected_application_state

    storage = tmp_path / "connected-app-fixture"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    worker, brain = Worker(), AdaptiveBrain.__new__(AdaptiveBrain)
    policy = SimpleNamespace(reserve_ram=lambda *_: nullcontext(), require_disk=lambda *_: None)
    scratch = NeuralConversationLedger(engine / "fixture-live.sqlite3", storage.name)
    selected = NeuralConversationLedger(engine / "fixture-selected.sqlite3", storage.name)
    commits, learned = [], []
    region_ids = ("mini-region-0", "mini-region-1")
    brain.brain_id, brain.storage_path, brain.engine_path = storage.name, storage, engine
    brain.config = SimpleNamespace(hardware_tier="micro", max_seq_len=128, vector_symbolic_memory=False)
    brain.resource_policy, brain.conversation = policy, scratch
    brain._attention_epoch = lambda: 3
    brain.counters, brain.app_observation_frontier = {"experiences": 0}, None
    brain.messages, brain.traces, brain.accepted_chat_inputs = [], [], []
    brain.close = lambda: None
    brain._preview_chat_experience = lambda *_: {}

    def record_text(text, **kwargs):
        learned.append((text, kwargs))
        local = sha256(("assembly:" + sha256(text.encode()).hexdigest()).encode()).hexdigest()[:24]
        return tuple({"regionId": region, "assembly_id": f"{region}/{local}", "assemblies_created": 1} for region in region_ids)

    brain.memory = SimpleNamespace(_learn_admitted_app_text=record_text, _last_recall_audit={}, vector_for_text=lambda text: text,
        _observed_chat_neuron_ids=lambda _: [], _learn_admitted_chat_text=lambda *_a, **_kw: pytest.fail("App input was relearned as human"))
    brain._mini_connected_cortex = SimpleNamespace(region_ids=region_ids)

    def checkpoint(owner, controller, key, *, cancelled):
        assert owner is worker and controller is brain and not cancelled()
        scratch.backfill(brain.messages, brain.traces)
        scratch.connection.backup(selected.connection)
        commits.append(key)

    stores = SimpleNamespace(conversation_ledger=scratch, policy=policy)
    mount = SimpleNamespace(retiring=False, application_stores=stores, checkpoint=SimpleNamespace(selected_root={}),
        request=SimpleNamespace(worker=worker, storage=storage, plan=SimpleNamespace(require=lambda _: None)),
        require_owner=lambda: None, require_checkpoint_authority=lambda *_: None, commit_checkpoint=checkpoint)
    brain._mini_connected_mount = mount
    worker.brains[brain.brain_id] = brain

    @contextmanager
    def selected_ledger(controller):
        assert controller is brain and not mount.retiring
        yield selected, selected.path.stat().st_size

    monkeypatch.setattr(mini_connected_application_state, "_open_selected_completed_turn_ledger", selected_ledger)

    def rpc(method, **params):
        return worker.dispatch({"jsonrpc": "2.0", "id": method, "method": method, "accelerationEnabled": False,
            "params": {"brainId": brain.brain_id, "storagePath": str(storage), **params}})["result"]

    try:
        yield rpc, brain, commits, learned, stores
    finally:
        worker.shutdown({}, None)
        scratch.close()
        selected.close()


def test_connected_app_observation_selects_its_frontier_once_and_restores_it(connected_app):
    rpc, brain, commits, learned, stores = connected_app
    assert rpc("app_observation_frontier")["frontierSha256"] == EMPTY_FRONTIER
    first, capture = with_capture(observation(brain_id=brain.brain_id))
    result = rpc("admit_app_observation", **first)
    assert result["head"]["learning"]["source"] == "mcp-app" and not result["duplicate"]
    assert result["head"]["learning"]["experienceCountAfter"] == 1
    assert len(commits) == len(learned) == 1
    assert rpc("admit_app_observation", **first) == {**result, "duplicate": True}
    assert len(commits) == len(learned) == 1

    from omni_core.mini_connected_app_observation import restore_mini_connected_app_observation
    brain.app_observation_frontier, brain.counters["experiences"] = None, 0
    restore_mini_connected_app_observation(brain, stores)
    assert rpc("app_observation_frontier")["head"] == result["head"]
    proof = chat_proof(first, capture, result)
    assert validate_native_app_chat_input(brain, proof, "copper leaves drift") == proof["provenance"]


def test_connected_app_chat_carries_provenance_without_relearning_the_app(connected_app):
    rpc, brain, commits, learned, _stores = connected_app
    source, capture = with_capture(observation(brain_id=brain.brain_id))
    observed = rpc("admit_app_observation", **source)
    proof = chat_proof(source, capture, observed)
    text, turn = "copper leaves drift", "app-observation-1"
    provenance = validate_native_app_chat_input(brain, proof, text)
    receipt, human, _ = brain._admit_connected_mini_text_input(text, turn, input_provenance=provenance)
    assert human["input_provenance"] == receipt["inputProvenance"] == proof["provenance"]
    assert len(receipt["miniRegionalAdmissions"]) == 2 and len(learned) == 1
    assert len(commits) == 2
    assert brain._admit_connected_mini_text_input(text, turn, input_provenance=provenance)[:2] == (receipt, human)
    assert len(commits) == 2 and len(learned) == 1
    with pytest.raises(ValueError, match="source"):
        brain._admit_connected_mini_text_input(text, turn)

    brain._attention_epoch = lambda: 4
    with pytest.raises(ValueError, match="attention epoch"):
        brain._admit_connected_mini_text_input(text, turn, input_provenance=provenance)
    assert len(commits) == 2 and len(learned) == 1


def test_connected_app_superseded_media_is_not_decoded_or_relabelled_as_text(connected_app):
    rpc, brain, commits, learned, _stores = connected_app
    source = observation(brain_id=brain.brain_id, content={"type": "image", "data": "AAAA", "mimeType": "image/png"})
    with pytest.raises(ValueError, match="text/structured"):
        rpc("admit_app_observation", **source)
    assert not commits and not learned
    ack = rpc("admit_app_observation", **{**source, "disposition": "superseded"})
    assert ack["head"]["state"] == "advanced-without-observation" and ack["head"]["learning"] is None
    assert len(commits) == 1 and not learned


def test_connected_app_ordinary_chat_ack_precedes_any_generation(connected_app):
    rpc, brain, commits, learned, _stores = connected_app
    source, capture = with_capture(observation(brain_id=brain.brain_id))
    observed = rpc("admit_app_observation", **source)
    proof = chat_proof(source, capture, observed)
    brain.config.online_learning = False
    brain._activity_now = lambda: 0.
    brain.parameter_checksum = lambda: "a" * 64
    events = []
    with pytest.raises(ChatGenerationCancelled):
        unwrap(AdaptiveBrain.chat)(brain, "copper leaves drift", turn_id="app-observation-1", app_input=proof,
            stream_callback=lambda *event: events.append(event), cancel_check=lambda: bool(events))
    assert len(events) == 1
    name, receipt = events[0]
    assert name == "input-accepted" and receipt["inputProvenance"] == proof["provenance"]
    assert len(commits) == 2 and len(learned) == 1


def test_connected_app_replay_accepts_only_the_exact_attributed_ledger_row(connected_app):
    from omni_core.mini_connected_replay_queue import _validate
    from omni_core.mini_connected_replay_rekey import _Book, _rekey
    from omni_core.online_replay import initial_replay_cursor

    rpc, brain, _commits, _learned, _stores = connected_app
    source, capture = with_capture(observation(brain_id=brain.brain_id))
    observed = rpc("admit_app_observation", **source)
    text, turn = "copper leaves drift", "app-observation-1"
    provenance = chat_proof(source, capture, observed)["provenance"]
    receipt, _, _ = brain._admit_connected_mini_text_input(text, turn, input_provenance=provenance)
    digest = receipt["inputSha256"]
    job_id = sha256(f"{brain.brain_id}\0{turn}\0{digest}\0chat-slow-learning-v1".encode()).hexdigest()
    job = {"format": "omni-chat-slow-learning-job", "formatVersion": 1, "jobId": job_id, "turnId": turn,
        "inputSha256": digest, "humanMessageId": receipt["humanMessageId"], "evidenceRole": "mcp-app",
        "inputProvenance": provenance, "afterimageId": "", "replayCursor": initial_replay_cursor(),
        "completedReplayPasses": 0, "queuedAt": receipt["createdAt"], "onlineSteps": 1, "retentionEvidence": {},
        "retentionReasons": [], "fastEpisodePolicy": "source", "candidateCheckpoint": "last-atomic-neural-generation",
        **{key: .5 for key in ("priority", "replayStrength", "retentionScore", "reinforcementDrive", "unfinishedScore",
            "interference", "fadePressure", "novelty")}}
    body = {"version": 1, "brainId": brain.brain_id, "pending": [job], "completed": []}
    assert _validate(brain, body) == body
    for changed in ({**job, "evidenceRole": "human"}, {**job, "inputProvenance": {**provenance, "recordSha256": "0" * 64}}):
        with pytest.raises(ValueError):
            _validate(brain, {**body, "pending": [changed]})
    mapped, ids = _rekey(_Book(brain.conversation, 1024 * 1024, brain.resource_policy, None, 2), body, "new-owner")
    pending, = json.loads(mapped)["pending"]
    assert pending["inputProvenance"] == provenance and pending["jobId"] != job_id and ids == ((job_id, pending["jobId"]),)
