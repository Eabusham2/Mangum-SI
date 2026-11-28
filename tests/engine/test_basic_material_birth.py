"""Actual Basic descriptor and Build preflight DATA, without a model constructor."""
import json

import pytest

from omni_core.basic_native_architecture import (
    basic_constructor_plan_from_shape, basic_native_architecture_sha256, validate_basic_native_architecture,
)
from omni_core.config import OmniConfig
from worker import RpcFault, Worker


_MIB = 1024 * 1024
_MATERIAL = {
    "policy": "basic-initial-material-seed-rcc-admission-v1",
    "selectionMode": "initial-learning-developmental-seed",
    "initialLearningSeedPolicy": "initial-material-volume-developmental-seed-v1",
    "initialLearningSeedPolicyVersion": 1,
    "initialLearningBakedBytes": _MIB,
    "initialLearningSelectedBytes": 0,
    "initialLearningTotalBytes": _MIB,
    "initialLearningInventoryCompleteness": "complete",
    "initialLearningWorkloadBand": 1,
    "initialLearningBandUnitBytes": _MIB,
    "initialLearningSeedBaseWidth": 64,
    "initialLearningSeedWidthPerBand": 32,
    "initialLearningBandsPerLayer": 4,
    "initialLearningSeedWorkspaceBaseRows": 8,
    "initialLearningSeedWorkspaceRowsPerBand": 4,
    "desiredBirthGeometryUsesRcc": False,
    "initialLearningSeedIsHumanExact": False,
    "semanticCapacityRequirementKnown": False,
    "futureGrowthRequirementKnown": False,
    "initialLearningSeedUncertainty": "byte-volume-engineering-heuristic-not-semantic-demand-quality-or-optimal-capacity-proof",
    "initialLearningGrowthBasis": "runtime-learning-evidence-and-explicit-evolution-not-a-fixed-final-parameter-cap",
}
_SHAPE = {"dModel": 96, "layers": 2, "feedForward": 288, "nHeads": 8, "vsaDimensions": 384,
          "routerNeurons": 128, "modalityChannels": 32, "imageSize": 32, "audioSamples": 1024,
          "videoFrames": 8, "workingMemoryItems": 48, "workspaceLatents": 12, "vocabSize": 261,
          "liquidMode": "cfc", "maxSequenceLength": 2048, "liquidSteps": 3}


def _sealed(*, sizing=None, shape=None):
    shape = dict(_SHAPE if shape is None else shape)
    recipe = {"format": "omni-main-selected-native-architecture", "formatVersion": 6,
              "architecture": "OmniCortex", "architectureChoice": "basic", "externalPretrainedWeights": False,
              "hardwareTier": "personal", "shape": shape, "constructorPlan": basic_constructor_plan_from_shape(shape),
              "sizing": dict(_MATERIAL if sizing is None else sizing), "qualityEvidence": "unmeasured-native-quality-deferred",
              "runtimeProfile": "native-basic-radix3-g128-f16-v1"}
    return {**recipe, "sha256": basic_native_architecture_sha256(recipe)}


def _config(descriptor):
    shape = descriptor["shape"]
    return OmniConfig.from_external({"hardwareTier": "personal", "workingMemoryMode": "auto",
        "workingMemorySlots": shape["workingMemoryItems"], "contextWindowTokens": shape["maxSequenceLength"]},
        native_architecture=descriptor)


def test_even_authentically_sealed_basic_cannot_replace_material_workspace_with_its_rcc_fit():
    with pytest.raises(ValueError, match="Basic.*material.*geometry"):
        validate_basic_native_architecture(_sealed(shape={**_SHAPE, "workingMemoryItems": 64, "workspaceLatents": 16}))


@pytest.mark.parametrize("change", [
    {"initialLearningBakedBytes": True},
    {"initialLearningSelectedBytes": -1, "initialLearningTotalBytes": _MIB - 1},
    {"initialLearningBakedBytes": (1 << 53) - 1, "initialLearningSelectedBytes": 1},
    {"initialLearningTotalBytes": _MIB - 1},
    {"initialLearningWorkloadBand": 0},
    {"initialLearningSeedPolicyVersion": True},
    {"desiredBirthGeometryUsesRcc": 0},
    {"initialLearningInventoryCompleteness": "unknown"},
    {"initialLearningSeedWidthPerBand": 64},
    {"policy": "legacy"},
    {"selectionMode": "ram-first-headroom-default"},
])
def test_sealed_basic_material_provenance_must_reproduce_original_inventory(change):
    with pytest.raises(ValueError, match="Basic.*material.*provenance"):
        validate_basic_native_architecture(_sealed(sizing={**_MATERIAL, **change}))


def test_valid_material_basic_keeps_operational_context_separate_from_birth_material_band():
    # 15 MiB crosses into Standard material band 4: width 192, layer 3,
    # workspace 24 and 96 items. No RAM reading or profile picks those fields.
    descriptor = _sealed(sizing={**_MATERIAL, "initialLearningSelectedBytes": 14 * _MIB,
                         "initialLearningTotalBytes": 15 * _MIB, "initialLearningWorkloadBand": 4,
                         "initialLearningInventoryCompleteness": "estimated"},
        shape={**_SHAPE, "dModel": 192, "layers": 3, "feedForward": 576, "vsaDimensions": 768,
               "modalityChannels": 48, "workspaceLatents": 24, "workingMemoryItems": 96, "maxSequenceLength": 8192})
    config = _config(descriptor)
    assert (config.d_model, config.n_layers, config.working_memory_slots, config.max_seq_len) == (192, 3, 96, 8192)
    assert config.native_architecture == descriptor


@pytest.mark.parametrize("saved_is_material,expected_is_material", [(True, True), (False, True), (True, False)])
def test_worker_pending_basic_build_refuses_a_different_sealed_birth_with_same_scalar_shape(
        tmp_path, saved_is_material, expected_is_material):
    saved = _config(_sealed(sizing=_MATERIAL if saved_is_material else {"olderFlatField": None}))
    expected = _config(_sealed(sizing={**_MATERIAL, "initialLearningSelectedBytes": 17,
        "initialLearningTotalBytes": _MIB + 17} if expected_is_material else {"olderFlatField": False}))
    # Both descriptors are independently genuine. Only the original sealed
    # material inventory differs; dimensions and all legacy identity fields match.
    assert Worker._build_config_identity(saved) == Worker._build_config_identity(expected)
    assert saved.native_architecture["sha256"] != expected.native_architecture["sha256"]
    path = tmp_path / "engine" / "brain.json"
    path.parent.mkdir()
    original = json.dumps({"config": saved.to_dict()}).encode()
    path.write_bytes(original)
    with pytest.raises(RpcFault, match="existing brain architecture.*native_architecture"):
        Worker._preflight_existing_build_config(tmp_path, expected)
    assert path.read_bytes() == original


def test_worker_accepts_the_same_material_root_and_does_not_restrict_legacy_basic_sizing(tmp_path):
    saved = _config(_sealed())
    path = tmp_path / "engine" / "brain.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"config": saved.to_dict()}), encoding="utf-8")
    Worker._preflight_existing_build_config(tmp_path, _config(_sealed()))

    old = _config(_sealed(sizing={"legacyFreeText": "other", "legacyCount": -1, "legacyOptional": None}))
    path.write_text(json.dumps({"config": old.to_dict()}), encoding="utf-8")
    Worker._preflight_existing_build_config(tmp_path, _config(_sealed(sizing={"legacyBoolean": True})))
