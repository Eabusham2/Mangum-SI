import hashlib
import io
import struct
import wave

import pytest
import torch
from PIL import Image

from omni_core.brain import AdaptiveBrain
from omni_core.persistence import read_json
from tests.engine.test_mini_live_image_learning import application


def _fields(modality, sequence, mime_type, payload, settings, *, episode="", retention="neural"):
    return dict(modality=modality, mime_type=mime_type, payload=payload, session_id=f"native-{modality}",
        sequence=sequence, timestamp_ms=sequence * 25.0, settings=settings, retention=retention,
        episode_assembly_id=episode)


def _sound(sequence, *, wav=False, episode=""):
    samples = struct.pack("<97h", *((index * 701 + sequence * 257) % 25000 - 12500 for index in range(97)))
    if wav:
        with io.BytesIO() as buffer:
            with wave.open(buffer, "wb") as recording:
                recording.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                recording.writeframes(samples)
            samples = buffer.getvalue()
    return _fields("audio", sequence, "audio/wav" if wav else "audio/pcm-s16le", samples,
                   {"sampleRate": 16000, "channels": 1}, episode=episode)


def _frame(sequence, encoding="PNG", *, episode="", retention="neural"):
    pixels = bytes((index * 13 + sequence * 47) % 256 for index in range(8 * 8 * 3))
    with io.BytesIO() as stream:
        Image.frombytes("RGB", (8, 8), pixels).save(stream, format=encoding)
        payload = stream.getvalue()
    return _fields("video", sequence, "image/" + encoding.lower(), payload, {"width": 8, "height": 8},
                   episode=episode, retention=retention)


def _assert_reopens(brain, packet, identifier, prior):
    root = read_json(brain.engine_path / "brain.json")
    assert root["mutable_state"] != prior
    assert root["mini_application_checkpoint"]["generationSha256"] == root["mutable_state"]["activeGeneration"]
    sha = hashlib.sha256(packet["payload"]).hexdigest()
    modality = packet["modality"]
    fingerprint = hashlib.sha256(f"sensory:{modality}-perception:live:{modality}:{sha}".encode()).hexdigest()
    before = brain.parameter_checksum()
    cycle = brain.memory_lifecycle.cycle
    vector = brain.memory.assembly_vectors[identifier].clone()
    video_window = getattr(brain, "_mini_neural_live_video_windows", None)
    brain.close()
    if video_window is not None:
        assert video_window._closed and not video_window._sessions
    reopened = AdaptiveBrain.load(brain.storage_path, expected_brain_id=brain.brain_id)
    try:
        assert reopened.parameter_checksum() == before
        assert reopened.memory_lifecycle.cycle == cycle
        assert torch.equal(reopened.memory.assembly_vectors[identifier], vector)
        assert set(reopened.memory.assembly_by_id) == {identifier}
        assert reopened.memory.assembly_by_id[identifier]["fingerprint"] == fingerprint
        assert getattr(reopened, "_mini_neural_live_video_windows", None) is None
    finally:
        reopened.close()


def test_standalone_pcm_and_wav_continue_one_durable_same_brain_episode(application):
    brain = application
    prior = read_json(brain.engine_path / "brain.json")["mutable_state"]
    initial = _sound(2)
    first = brain.observe_live_packet(**initial)
    identifier = first["assemblyId"]
    after_first = read_json(brain.engine_path / "brain.json")["mutable_state"]
    second_source = _sound(3, wav=True, episode=identifier)
    second = brain.observe_live_packet(**second_source)
    assert after_first != prior and read_json(brain.engine_path / "brain.json")["mutable_state"] != after_first
    for result, packet in ((first, initial), (second, second_source)):
        assert result["assemblyId"] == identifier and result["memoryAdmission"] == "episode-replay-and-settling"
        detail = result["perception"]
        assert detail["nativeSensory"] and detail["wholeInputTraversed"] and not detail["transcriptUsed"]
        assert (detail["sourceSampleFrames"], detail["modelSamples"], detail["decodedWindows"]) == (97, 97, 2)
        assert result["packetSha256"] == hashlib.sha256(packet["payload"]).hexdigest() == detail["sourceSha256"]
        assert not result["rawPacketStored"] and not result["datasetCoverageCommitted"]
    selected = (brain.engine_path / "brain.json").read_bytes()
    with pytest.raises(ValueError, match="same-modality"):
        brain.observe_live_packet(**_frame(4, episode=identifier))
    assert (brain.engine_path / "brain.json").read_bytes() == selected
    _assert_reopens(brain, initial, identifier, prior)


def test_real_png_jpeg_webp_motion_windows_continue_one_durable_episode(application):
    brain = application
    prior = read_json(brain.engine_path / "brain.json")["mutable_state"]
    initial = _frame(2)
    first = brain.observe_live_packet(**initial)
    identifier = first["assemblyId"]
    second = brain.observe_live_packet(**_frame(3, "JPEG", episode=identifier))
    third = brain.observe_live_packet(**_frame(4, "WEBP", episode=identifier))
    for value, frames, mask in ((first, [2], [False, True]), (second, [2, 3], [True, True]),
                                (third, [3, 4], [True, True])):
        assert value["assemblyId"] == identifier and value["memoryAdmission"] == "episode-replay-and-settling"
        detail = value["perception"]
        assert detail["realFrameSequence"] and detail["frameSequences"] == frames
        assert detail["frameValidity"] == mask and detail["temporalFrames"] == len(frames)
        assert detail["temporalPadding"] == "none" and not value["rawPacketStored"]
    _assert_reopens(brain, initial, identifier, prior)


def test_stopped_video_and_working_video_do_not_enter_a_later_neural_window(application):
    brain = application
    root = brain.engine_path / "brain.json"
    before = root.read_bytes()
    working = brain.observe_live_packet(**_frame(1, retention="working"))
    assert working["perception"]["frameSequences"] == [1] and working["assemblyId"] is None
    stops = iter((False, True))
    with pytest.raises(InterruptedError, match="before admission"):
        brain.observe_live_packet(**_frame(2), cancelled=lambda: next(stops))
    assert not brain.memory.assemblies and root.read_bytes() == before and len(brain.events.recent()) == 1
    result = brain.observe_live_packet(**_frame(3))
    assert result["perception"]["frameSequences"] == [3]
    assert result["perception"]["frameValidity"] == [False, True]
    assert len(brain.memory.assemblies) == 1 and len(brain.events.recent()) == 2


def test_neural_video_does_not_relearn_an_already_selected_frame(application):
    brain = application
    first = brain.observe_live_packet(**_frame(2))
    root = brain.engine_path / "brain.json"
    selected = root.read_bytes()
    episode = first["assemblyId"]
    with pytest.raises(ValueError, match="sequence must increase"):
        brain.observe_live_packet(**_frame(2, episode=episode))
    assert root.read_bytes() == selected and len(brain.events.recent()) == 1
    later = brain.observe_live_packet(**_frame(3, episode=episode))
    assert later["perception"]["frameSequences"] == [2, 3]
    assert later["assemblyId"] == episode
