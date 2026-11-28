from dataclasses import replace
import hashlib
import struct
import wave

import pytest
import torch
from PIL import Image

from omni_core.brain import AdaptiveBrain, ChatGenerationCancelled
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.offload import MIB
from tests.engine.test_mini_curriculum_heads import mini_app
from tests.engine.test_mini_descriptor_boundary import descriptor


def _png(source):
    pixels = bytes((offset * 13 + 112) % 256 for offset in range(8 * 8 * 3))
    Image.frombytes("RGB", (8, 8), pixels).save(source, format="PNG")


def test_mini_trains_the_stock_image_record_in_its_own_packed_codec(mini_app, tmp_path):
    brain = mini_app
    source = tmp_path / "photo.png"
    _png(source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    owners = {owner._name: owner for owner in brain._mini_native_host.owners()}
    before = {name: owner.revision for name, owner in owners.items()}
    training_steps = brain.counters["training_steps"]
    global_rng = torch.random.get_rng_state().clone()

    result = brain._train_media(str(source), "image", "fixture photo", steps=1, content_sha256=sha)

    assert result["trained"] and 0 < result["loss"] < 100
    assert result["primarySteps"] == 1 and result["coverage"]["processedUnits"] == 1
    assert result["coverage"]["sensoryAssemblies"] == 2
    assert result["coverage"]["wholeRecordAssemblyId"] in brain.memory.assembly_by_id
    assert len(result["sensory"]["windowAssemblyIds"]) == 1
    assert result["sensory"]["forwardProjection"] == "exact-littlebit-memory-bridge-transpose"
    assert brain.counters["training_steps"] == training_steps + 1
    for name in ("modalities.image.encoder.0.owner", "modalities.vision.features.0.owner"):
        assert owners[name].revision == before[name] + 1
    for name in ("decoder.language_head", "modalities.audio.encoder.0.owner", "modalities.video.encoder.0.owner"):
        assert owners[name].revision == before[name]
    assert torch.equal(torch.random.get_rng_state(), global_rng)


@pytest.mark.parametrize(("kind", "extension", "processed"), [("audio", "wav", 24), ("video", "gif", 2)])
def test_mini_file_codec_covers_the_actual_audio_or_video_tail(mini_app, tmp_path, kind, extension, processed):
    source = tmp_path / f"source.{extension}"
    if kind == "audio":
        with wave.open(str(source), "wb") as handle:
            handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            handle.writeframes(struct.pack("<24h", *(i * 159 - 1700 for i in range(24))))
    else:
        first, second = Image.new("RGB", (8, 8), (17, 210, 25)), Image.new("RGB", (8, 8), (242, 31, 70))
        first.save(source, format="GIF", save_all=True, append_images=[second], duration=[50, 50], loop=0)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    brain = mini_app
    owners = {owner._name: owner for owner in brain._mini_native_host.owners()}
    name = f"modalities.{kind}.encoder.0.owner"
    before = owners[name].revision
    public_rng = torch.random.get_rng_state().clone()

    result = brain._train_media(str(source), kind, "fixture media", steps=1, content_sha256=sha,
        speech_text="A tiny recorded voice." if kind == "audio" else "")

    assert result["trained"] and result["coverage"]["processedUnits"] == processed
    assert result["coverage"]["sensoryAssemblies"] == 2
    assert owners[name].revision == before + 1
    if kind == "audio":
        assert result["speechPair"]["generatorSupervised"]
        assert not result["speechPair"]["intelligibilityVerified"]
    assert torch.equal(public_rng, torch.random.get_rng_state())


def test_mini_file_stop_before_publication_discards_the_native_trial(mini_app, tmp_path, monkeypatch):
    brain = mini_app
    source = tmp_path / "stopped.png"
    _png(source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    before = tuple(owner._publication for owner in brain._mini_native_host.owners())
    training_steps = brain.counters["training_steps"]
    epoch = brain.core_pager.learning_revision
    original_boundary = brain._check_neural_learning_boundary
    checked = 0

    def boundary(operation):
        nonlocal checked
        if operation == "mini-media-before-publication":
            checked += 1
            if checked == 3:
                raise ChatGenerationCancelled("the trial was stopped")
        original_boundary(operation)

    monkeypatch.setattr(brain, "_check_neural_learning_boundary", boundary)
    with pytest.raises(ChatGenerationCancelled, match="trial was stopped"):
        brain._train_media(str(source), "image", "fixture", steps=1, content_sha256=sha)
    assert checked == 3 and training_steps == brain.counters["training_steps"]
    assert brain.core_pager.learning_revision == epoch
    assert tuple(owner._publication for owner in brain._mini_native_host.owners()) == before
    assert not brain.memory.assemblies


def test_mini_ingest_reopens_the_same_trained_file_factors_and_assemblies(tmp_path):
    source = tmp_path / "image.png"
    _png(source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    identity = "mini-file-media-fixture"
    storage = tmp_path / identity
    config = replace(OmniConfig.micro(liquid_steps=4), device="cpu", storage_pool_bytes=64 * MIB,
        native_architecture=descriptor())
    brain = construct_mini_application(identity, storage, config)
    try:
        brain.save()
        before = brain.parameter_checksum()
        learned = brain.ingest(path=str(source), kind="image", name="local fixture image", expected_hash=sha)
        assert learned["mediaCoverage"]["processedUnits"] == 1
        assert learned["source"]["modality_trained"]
        assert any(item.get("imageSourceSha256") == sha for item in brain.memory_lifecycle.afterimage_items)
        next_source = tmp_path / "different.png"
        second = bytes((offset * 29 + 5) % 256 for offset in range(8 * 8 * 3))
        Image.frombytes("RGB", (8, 8), second).save(next_source, format="PNG")
        next_sha = hashlib.sha256(next_source.read_bytes()).hexdigest()
        followup = brain.ingest(path=str(next_source), kind="image", name="second local fixture image", expected_hash=next_sha)
        contrastive = followup["mediaCoverage"]["byModality"]["image"]["visionContrastive"]
        assert contrastive["appliedSteps"] == 2
        assert contrastive["negativePairs"] == 4
        checksum = brain.parameter_checksum()
        assert before != checksum
        assemblies = {row["id"] for row in brain.memory.assemblies}
        assert len(assemblies) >= 4
    finally:
        brain.close()
    cold = AdaptiveBrain.load(storage, expected_brain_id=identity)
    try:
        assert cold.parameter_checksum() == checksum
        assert {row["id"] for row in cold.memory.assemblies} == assemblies
        assert cold.config.native_architecture["formatVersion"] == 8
    finally:
        cold.close()
