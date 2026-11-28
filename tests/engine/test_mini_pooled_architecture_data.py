"""Pooled Mini LittleBit format-8 descriptor tests, without neural allocation."""
from copy import deepcopy

import pytest

from omni_core.basic_native_architecture import basic_constructor_plan_from_shape, basic_native_architecture_sha256
from omni_core import mini_native_architecture as mini
from omni_core.native_architecture import validate_native_architecture


POOLED = "native-mini-littlebit-f16-pooled-v1"


def _owner(name, rows, columns, bias=False):
    return {"qualifiedName": name, "rows": rows, "columns": columns, "bias": bias}


def _sweep_plan():
    # Enough floor residual for the wide owner if considered first; the two
    # equal-cost smaller owners must win the stable sort, but only once. The
    # subsequent rank increments have a different, original-owner ordering.
    return {"owners": [_owner("wide", 500, 500, True), _owner("first-tie", 353, 351),
        _owner("swept", 320, 319), _owner("last-tie", 353, 351, True), _owner("rank-three", 3, 7, True),
        _owner("scalar.levels.owner", 1, 1111), _owner("rms.scale_delta.owner", 1, 1001),
        _owner("conv.bias_values.owner", 1, 1831, True)],
        "views": [{"kind": "scalar", "modulePath": "scalar"}, {"kind": "rms", "modulePath": "rms"},
                  {"kind": "convolution", "modulePath": "conv"}]}


def test_pool_prioritizes_cheaper_residual_paths_then_sweeps_original_order():
    plan = _sweep_plan()
    layouts = mini.mini_factor_layouts(plan, POOLED)
    assert list(layouts) == ["wide", "first-tie", "swept", "last-tie", "rank-three"]
    assert [layout.ranks for layout in layouts.values()] == [(13,), (10, 10), (14,), (10,), (3,)]
    assert sum(layout.payload_bytes for layout in layouts.values()) == 13035
    assert mini.mini_inventory(plan, POOLED) == {"referenceBitsPerWeightNumerator": 3, "referenceBitsPerWeightDenominator": 10,
        "logicalWeightCount": 604707, "referenceBudgetBytes": 22676, "packedCodeBytes": 5393, "scaleBytes": 17242,
        "codebookBytes": 0, "artifactPayloadBytes": 22635, "trainingMasterBytes": 206868, "minimumPeakTrainingWeightBytes": 229503}


def test_floor_and_explicit_payload_overrun_refuse_only_the_pooled_profile():
    plan = {"owners": [_owner("rank-three", 3, 7, True), _owner("rms.scale_delta.owner", 1, 1)],
            "views": [{"kind": "rms", "modulePath": "rms"}]}
    assert mini.mini_factor_layouts(plan)["rank-three"].ranks == (3,)
    legacy = mini.mini_inventory(plan)
    assert legacy["artifactPayloadBytes"] == 39 > legacy["referenceBudgetBytes"] == 0
    with pytest.raises(ValueError, match="(?i)pooled.*minimum|minimum.*pooled"):
        mini.mini_factor_layouts(plan, POOLED)
    with pytest.raises(ValueError, match="(?i)pooled.*minimum|minimum.*pooled"):
        mini.mini_inventory(plan, POOLED)


def _workstation(profile, sizing):
    # Exact desktop Workstation geometry for 32 configured working items and
    # the ordinary 2,048-token birth window. Only the data recipe is built.
    shape = {"dModel": 192, "layers": 6, "feedForward": 576, "nHeads": 8, "vsaDimensions": 768,
        "routerNeurons": 192, "modalityChannels": 24, "imageSize": 16, "audioSamples": 1024, "videoFrames": 4,
        "workingMemoryItems": 32, "workspaceLatents": 8, "vocabSize": 261, "liquidMode": "cfc", "maxSequenceLength": 2048, "liquidSteps": 3}
    value = {"format": "omni-main-selected-native-architecture", "formatVersion": 8, "architecture": "OmniCortex",
        "architectureChoice": "mini", "hardwareTier": "workstation", "externalPretrainedWeights": False, "runtimeProfile": profile,
        "qualityEvidence": "unmeasured-native-quality-deferred", "shape": shape, "constructorPlan": basic_constructor_plan_from_shape(shape),
        "sizing": {"referenceBitsPerWeightNumerator": 3, "referenceBitsPerWeightDenominator": 10,
            "logicalWeightCount": 6353599, "referenceBudgetBytes": 238259, "codebookBytes": 0, **sizing}}
    return {**value, "sha256": basic_native_architecture_sha256(value)}


def test_validate_both_sealed_format_eight_profiles_without_changing_legacy_bytes():
    legacy = _workstation(mini.RUNTIME_PROFILE, {"packedCodeBytes": 113277, "scaleBytes": 175780,
        "artifactPayloadBytes": 289057, "trainingMasterBytes": 3976340, "minimumPeakTrainingWeightBytes": 4265397})
    pooled = _workstation(POOLED, {"packedCodeBytes": 75751, "scaleBytes": 162462,
        "artifactPayloadBytes": 238213, "trainingMasterBytes": 2748824, "minimumPeakTrainingWeightBytes": 2987037})
    assert mini.POOLED_RUNTIME_PROFILE == POOLED
    assert legacy["sha256"] == "62892ea7ea9b9cf6af6b512ed2aa481f082d306cce2b2338821f14fb9885412f"
    assert pooled["sha256"] == "e9e0ccd7b193e29ecfdeef070bca6a7b60154b22dcea6fc8006032c909101bde"
    assert validate_native_architecture(legacy) == legacy
    assert validate_native_architecture(pooled) == pooled
    assert mini.mini_inventory(legacy["constructorPlan"]) == legacy["sizing"]
    assert mini.mini_inventory(pooled["constructorPlan"], POOLED) == pooled["sizing"]
    owner = "decoder.embedding.owner"
    assert mini.mini_factor_layouts(pooled["constructorPlan"], mini.RUNTIME_PROFILE)[owner].ranks == (16,)
    assert mini.mini_factor_layouts(pooled["constructorPlan"], POOLED)[owner].ranks == (12,)


def test_rehashing_wrong_pooled_inventory_does_not_validate():
    evidence = _workstation(POOLED, {"packedCodeBytes": 75751, "scaleBytes": 162462,
        "artifactPayloadBytes": 238213, "trainingMasterBytes": 2748824, "minimumPeakTrainingWeightBytes": 2987037})
    for key, delta in (("packedCodeBytes", -1), ("scaleBytes", 1), ("trainingMasterBytes", -4)):
        altered = deepcopy(evidence)
        altered["sizing"][key] += delta
        altered["sha256"] = basic_native_architecture_sha256(altered)
        with pytest.raises(ValueError, match="inventory"):
            validate_native_architecture(altered)
    switched = {**evidence, "runtimeProfile": mini.RUNTIME_PROFILE}
    switched["sha256"] = basic_native_architecture_sha256(switched)
    with pytest.raises(ValueError, match="inventory"):
        validate_native_architecture(switched)


@pytest.mark.parametrize(("profile", "sizing", "digest"), [
    ("native-mini-littlebit-f16-transformer-010-v1", {
        "referenceBitsPerWeightNumerator": 1, "referenceBitsPerWeightDenominator": 10, "referenceBudgetBytes": 35942,
        "packedCodeBytes": 68671, "scaleBytes": 116854, "artifactPayloadBytes": 185525, "trainingMasterBytes": 2489800,
        "minimumPeakTrainingWeightBytes": 2675325, "transformerLogicalWeightCount": 2875392, "transformerPackedBytes": 35902,
    }, "e8894d63adb4041b3efb2f39c4d906a46e64fc157aa316117cdacc8a964041af"),
    ("native-mini-littlebit-f16-transformer-055-v1", {
        "referenceBitsPerWeightNumerator": 11, "referenceBitsPerWeightDenominator": 20, "referenceBudgetBytes": 197683,
        "packedCodeBytes": 160279, "scaleBytes": 186936, "artifactPayloadBytes": 347215, "trainingMasterBytes": 5502668,
        "minimumPeakTrainingWeightBytes": 5849883, "transformerLogicalWeightCount": 2875392, "transformerPackedBytes": 197592,
    }, "6a3fce67f9ad0a677cfdf1067fc8006126c21828a12dbd918e39524d64ffbbc9"),
])
def test_alternate_workstation_descriptor_has_an_exact_scoped_inventory_and_seal(profile, sizing, digest):
    evidence = _workstation(profile, sizing)
    assert evidence["sha256"] == digest
    assert validate_native_architecture(evidence) == evidence
    bad = {**evidence, "sizing": {**evidence["sizing"], "transformerPackedBytes": sizing["transformerPackedBytes"] - 1}}
    bad["sha256"] = basic_native_architecture_sha256(bad)
    with pytest.raises(ValueError, match="inventory"):
        validate_native_architecture(bad)
