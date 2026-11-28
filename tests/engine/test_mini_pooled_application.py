"""The selected pooled profile reaches real LittleBit birth and cold restore."""
from hashlib import sha256

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.basic_native_architecture import basic_constructor_plan_from_shape
from omni_core.brain import AdaptiveBrain
from omni_core.mini_littlebit import MiniLayout, choose_layout
from omni_core.mini_paged_owner import MiniPagedProjection
from omni_core.mini_projection_birth import MiniProjectionBirthRecipe, initialize_mini_projection, projection_birth_memory
from omni_core.native_architecture import native_architecture_sha256
from omni_core.offload import MIB, ResourcePolicy
from omni_core.persistence import read_json
from tests.engine.test_mini_connected_application import _pagers
from tests.engine.test_mini_connected_sources import parents
from tests.fixtures.miniPooledWorkstationBridge import construct_pooled_mini_fixture


def test_projection_birth_prices_and_emits_the_selected_layout(tmp_path):
    policy = ResourcePolicy(tmp_path, shared_storage_pool_bytes=64 * MIB, execution_device="cpu", include_accelerator_memory=False)
    recipe = MiniProjectionBirthRecipe("decoder.embedding.owner", 261, 184, False, 0x2666, None, None, 7, 0)
    selected = MiniLayout(261, 184, (8,))
    assert choose_layout(261, 184).ranks == (15,)
    memory = projection_birth_memory(recipe, layout=selected)
    with initialize_mini_projection(recipe, layout=selected, reserve_ram=policy.reserve_ram) as streams:
        assert streams.layout == selected and len(streams.packed_weights) == selected.payload_bytes
        assert memory.stream_bytes == len(streams.packed_weights) + len(streams.masters)
        assert policy.shared_ledger.status()["ramEscrowBytes"] == memory.reservation_bytes
        assert sha256(streams.packed_weights).hexdigest() != sha256(bytes(len(streams.packed_weights))).hexdigest()
    assert policy.shared_ledger.status()["ramEscrowBytes"] == 0
    with pytest.raises(ValueError, match="layout.*geometry"):
        projection_birth_memory(recipe, layout=MiniLayout(184, 261, (8,)))


def test_selected_pooled_workstation_application_cold_reopens_its_actual_saved_factors(tmp_path, parents):
    from omni_core.bounded_tensor_io import BoundedTensorFile
    from omni_core.mini_adaptive_application import mini_born_plan
    from omni_core.mini_native_architecture import POOLED_RUNTIME_PROFILE, RUNTIME_PROFILE, mini_factor_layouts
    from omni_core.mini_native_host_checkpoint import require_mini_host_factor_extents

    shape = {"dModel": 184, "layers": 1, "feedForward": 896, "nHeads": 4, "vsaDimensions": 368, "routerNeurons": 24,
        "modalityChannels": 8, "imageSize": 8, "audioSamples": 64, "videoFrames": 2, "workingMemoryItems": 32, "workspaceLatents": 8,
        "vocabSize": 261, "liquidMode": "cfc", "maxSequenceLength": 256, "liquidSteps": 4}
    sizing = {"referenceBitsPerWeightNumerator": 3, "referenceBitsPerWeightDenominator": 10, "logicalWeightCount": 2295159,
        "referenceBudgetBytes": 86068, "packedCodeBytes": 23835, "scaleBytes": 62226, "codebookBytes": 0,
        "artifactPayloadBytes": 86061, "trainingMasterBytes": 887088, "minimumPeakTrainingWeightBytes": 973149}
    plan = basic_constructor_plan_from_shape(shape)
    descriptor = {"format": "omni-main-selected-native-architecture", "formatVersion": 8, "architecture": "OmniCortex",
        "architectureChoice": "mini", "hardwareTier": "workstation", "externalPretrainedWeights": False, "runtimeProfile": POOLED_RUNTIME_PROFILE,
        "qualityEvidence": "unmeasured-native-quality-deferred", "shape": shape, "constructorPlan": plan, "sizing": sizing}
    descriptor["sha256"] = native_architecture_sha256(descriptor)
    expected_layouts = mini_factor_layouts(plan, POOLED_RUNTIME_PROFILE)
    assert expected_layouts["decoder.embedding.owner"].ranks == (8,)
    assert choose_layout(261, 184).ranks == (15,)
    storage = tmp_path / "pooled-workstation-native-roundtrip"
    tokens = torch.tensor([[4, 9, 17]])

    def matrix_owners(brain):
        return {owner._name: owner.layout for owner in brain._mini_native_host.forest.owners() if type(owner) is MiniPagedProjection}

    def measured_bytes(brain):
        factors = brain._mini_native_host.forest.owners()
        return (sum(size for owner in factors for name, size in owner._sizes.items() if name != "_mini_fp32_masters"),
            sum(owner._sizes["_mini_fp32_masters"] for owner in factors))

    with acceleration_scope(False):
        brain = construct_pooled_mini_fixture(storage, descriptor)
        try:
            assert matrix_owners(brain) == expected_layouts
            assert measured_bytes(brain) == (86061, 887088)
            with torch.no_grad():
                logits = brain.decoder(tokens)["logits"].clone()
            actual_parameter_checksum = brain.parameter_checksum()
            brain.save()
            root_path = storage / "engine/brain.json"
            saved = read_json(root_path)
            assert saved["config"]["native_architecture"] == descriptor
            header = BoundedTensorFile(storage / "engine" / saved["files"]["core"])
            exact_plan = mini_born_plan(brain.config)
            require_mini_host_factor_extents(header, exact_plan, POOLED_RUNTIME_PROFILE)
            with pytest.raises(ValueError, match="factor extents.*runtime profile"):
                require_mini_host_factor_extents(header, exact_plan, RUNTIME_PROFILE)
            before = root_path.read_bytes()
        finally:
            brain.close()

        restored = AdaptiveBrain.load(storage, expected_brain_id=storage.name)
        try:
            assert restored.config.native_architecture == descriptor and matrix_owners(restored) == expected_layouts
            assert restored.parameter_checksum() == actual_parameter_checksum
            with torch.no_grad():
                assert torch.equal(restored.decoder(tokens)["logits"], logits)
            assert root_path.read_bytes() == before
        finally:
            restored.close()

    from omni_core.mini_connected_decoder import load_mini_connected_decoder, require_mini_connected_hosts
    from omni_core.mini_connected_links import construct_mini_connected_links
    from omni_core.mini_connected_sources import stage_mini_connected_sources

    policy = ResourcePolicy(tmp_path, hardware_tier="workstation", shared_storage_pool_bytes=128 * MIB,
        execution_device="cpu", include_accelerator_memory=False)
    stage = tmp_path / "mixed-profile-retained-sources"
    source = {"brainId": storage.name, "enginePath": storage / "engine", "rootSha256": sha256(before).hexdigest()}
    joined = stage_mini_connected_sources(stage, "mixed-profile-connected-mini", (source, parents[0][0]), policy=policy)
    weights, working = _pagers(tmp_path, "pooled-join", policy)
    decoder = None
    try:
        links = construct_mini_connected_links(stage, joined, weights)
        decoder = load_mini_connected_decoder(stage, joined, links, working, tmp_path / "pooled-join-scratch")
        pooled, legacy = require_mini_connected_hosts(decoder, links, joined)
        assert pooled.forest.decoder.embedding.owner.layout.ranks == (8,)
        assert legacy.forest.decoder.embedding.owner.layout.ranks == choose_layout(261, 32).ranks
        with acceleration_scope(False), torch.no_grad():
            assert torch.equal(pooled.forest.decoder(tokens)["logits"], logits)
        assert root_path.read_bytes() == before
    finally:
        if decoder is not None:
            decoder.close()
        working.close()
        weights.close()
