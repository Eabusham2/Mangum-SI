"""Actual WAV and ledger boundaries; synthetic original-region arithmetic only."""
from contextlib import nullcontext
from hashlib import sha256
from inspect import unwrap
from threading import RLock
from types import SimpleNamespace

import pytest
import torch

from omni_core.brain import AdaptiveBrain, ChatGenerationCancelled
from omni_core.native_audio_chat import audio_identity_sha256, encode_native_audio
from tests.engine.test_mini_connected_app_input import connected_app
from tests.engine.test_native_audio_chat import Encoder, identity, wave_bytes


def connected_audio(brain):
    payload = wave_bytes()
    audio = identity(payload)
    audio["attachment"]["brainId"] = brain.brain_id
    audio["inputSha256"] = audio_identity_sha256(audio)
    path = brain.storage_path / audio["attachment"]["relativePath"]
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    brain.device = torch.device("cpu")
    brain.config.audio_enabled, brain.config.idea_dim, brain.config.vsa_dim, brain.config.audio_samples = True, 4, 8, 64
    brain.modalities = Encoder()
    calls = []
    regions, memories = [], []
    for i in range(2):
        region_id = f"mini-region-{i}"
        def lifted(part, *, index=i):
            calls.append((index, tuple(part.shape)))
            return part.repeat(1, 2)
        regions.append(SimpleNamespace(identity=SimpleNamespace(region_id=region_id), config=SimpleNamespace(audio_enabled=True),
            memory_bridge=SimpleNamespace(transpose_projection=lifted), modalities=Encoder()))
        space = SimpleNamespace(dimensions=4, symbol=lambda _: torch.ones(4), bind=lambda a, b: a * b, permute=lambda a, offset: a.roll(offset))
        memories.append((region_id, SimpleNamespace(space=space)))
    brain._mini_connected_cortex.widths = (2, 2)
    brain._mini_connected_cortex._require = lambda: tuple(regions)
    brain.memory.iter_memories = lambda: iter(memories)
    return audio, path, calls


def test_connected_audio_uses_every_source_window_in_each_original_region(connected_app):
    _rpc, brain, _commits, learned, _stores = connected_app
    audio, path, calls = connected_audio(brain)
    with encode_native_audio(brain, audio) as (cue, receipt):
        assert cue.shape == (8,) and cue.isfinite().all()
        assert receipt["modelSamples"] == receipt["sourceSampleFrames"] == 137
        assert receipt["decodedWindows"] == 3 and receipt["transcriptUsed"] is False
    assert calls == [(0, (1, 2)), (1, (1, 2))] * 3
    assert not learned and path.read_bytes() == wave_bytes()


def test_connected_audio_chat_accepts_one_typed_real_source_and_retry_does_not_decode_it(connected_app):
    from omni_core.execution_checkpoint import ExecutionCheckpointStore
    from omni_core.mini_connected_replay_rekey import _Book

    _rpc, brain, commits, learned, _stores = connected_app
    audio, path, calls = connected_audio(brain)
    brain.config.online_learning = False
    brain._activity_now = lambda: 0.
    brain.parameter_checksum = lambda: "f" * 64
    # Stand in only for the original packed associative owners.
    local = sha256(("assembly:" + sha256(("sensory:audio-conversation:native-audio:" + audio["inputSha256"]).encode()).hexdigest()).encode()).hexdigest()[:24]
    regional = [{"regionId": name, "assemblyId": f"{name}/{local}"} for name in brain._mini_connected_cortex.region_ids]
    cues = {}
    def admit(cue, digest, *, cancelled):
        assert digest == audio["inputSha256"] and not cancelled()
        cues["owned"] = cue.clone()
        return tuple({"regionId": row["regionId"], "assembly_id": row["assemblyId"],
            "sourceParentId": f"source-{i}", "novelty": .5} for i, row in enumerate(regional))
    brain.memory._learn_admitted_chat_audio = admit
    brain.memory._accepted_chat_audio_cue = lambda rows, digest: cues["owned"] if rows == regional and digest == audio["inputSha256"] else None
    brain.memory.vector_for_text = lambda *_: pytest.fail("raw audio cannot learn or condition a fabricated text input")
    accepted = []
    def run():
        events = []
        with pytest.raises(ChatGenerationCancelled):
            unwrap(AdaptiveBrain.chat)(brain, "", turn_id="audio-turn", native_audio_input=audio, defer_slow_learning=True,
                stream_callback=lambda *event: events.append(event), cancel_check=lambda: bool(events))
        assert len(events) == 1 and events[0][0] == "input-accepted"
        accepted.append(events[0][1])
    run()
    assert len(commits) == 1 and len(calls) == 6 and not learned
    receipt = accepted[0]
    assert receipt["miniRegionalAdmissions"] == regional and "slowJobId" not in receipt
    assert receipt["nativeAudioInput"]["input"] == audio and not receipt["nativeAudioInput"]["transcriptUsed"]
    human = brain.conversation.payload_by_id("message", receipt["humanMessageId"])
    assert human["content"] == "" and human["native_audio_input"] == receipt["nativeAudioInput"]
    assert ExecutionCheckpointStore._presentation_input_sha256({"input": "", "inputReceipt": receipt}) == audio["inputSha256"]
    assert _Book(brain.conversation, 1024 * 1024, brain.resource_policy, None, 2).was_accepted(human, "audio-turn", audio["inputSha256"])
    path.unlink()  # Exact owned cue, not a second raw attachment read.
    run()
    assert accepted[0] == accepted[1] and len(commits) == 1 and len(calls) == 6


def test_retained_audio_cue_reads_the_original_packed_regional_associations():
    from omni_core.mini_connected_memory import MiniConnectedMemory

    memory = MiniConnectedMemory.__new__(MiniConnectedMemory)
    memory._require, memory._dimensions = lambda: None, (4, 4)
    memory._policy = SimpleNamespace(reserve_ram=lambda *_: nullcontext())
    memory._members = []
    digest = "c" * 64
    local = sha256(("assembly:" + sha256(("sensory:audio-conversation:native-audio:" + digest).encode()).hexdigest()).encode()).hexdigest()[:24]
    signatures = []
    for i in range(2):
        owner = SimpleNamespace(_operation=RLock(), _pending=None, assembly_vectors={}, assembly_by_id={})
        def learn(part, *, fingerprint, kind, source, source_label, importance, current=owner):
            signatures.append((fingerprint, kind, source, source_label, importance))
            current.assembly_by_id[local] = {"kind": kind, "source": source}
            current.assembly_vectors[local] = part.clone()
            return {"assembly_id": local, "assemblies_created": 1, "novelty": .6}
        owner.learn_vector = learn
        memory._members.append(SimpleNamespace(memory=owner,
            identity=SimpleNamespace(region_id=f"mini-region-{i}", parent_id=f"source-{i}"), config=SimpleNamespace(vsa_dim=4)))
    cue = torch.tensor([.5, -.5, 0., .25, .5, -.25, .5, .5])
    effects = memory._learn_admitted_chat_audio(cue, digest)
    assert signatures == [("native-audio:" + digest, "audio-conversation", "conversation-audio", "microphone", .7)] * 2
    assert tuple((row["sourceParentId"], row["novelty"]) for row in effects) == (("source-0", .6), ("source-1", .6))
    rows = [{"regionId": row["regionId"], "assemblyId": row["assembly_id"]} for row in effects]
    assert torch.equal(memory._accepted_chat_audio_cue(rows, digest), cue)
    with pytest.raises(ValueError, match="different regional owner"):
        memory._accepted_chat_audio_cue(rows[::-1], digest)
