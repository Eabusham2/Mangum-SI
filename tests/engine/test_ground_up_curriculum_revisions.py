"""Metadata/host-method compatibility only; no brain or decoder is constructed.

Synthetic receipts exercise validators, not training or a real saved checkpoint.
"""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core.brain import AdaptiveBrain
from omni_core.capability_rehearsal import eligible_ground_up_rehearsal
from omni_core.ground_up import (
    GROUND_UP_ACTION_EXAMPLES,
    GROUND_UP_TOOL_NEGATIVE_EXAMPLES,
    GROUND_UP_TOOL_TRAJECTORIES,
    current_ground_up_curriculum_manifest,
    ground_up_curriculum_revision,
    ground_up_rehearsal_source_metadata,
    ground_up_training_receipt_contract,
    ground_up_v3_curriculum_manifest,
    ground_up_v4_curriculum_manifest,
    resolve_ground_up_curriculum_manifest,
    seal_ground_up_v3_training_manifest,
    seal_ground_up_v3_training_receipt,
    validate_ground_up_v3_training_manifest,
    validate_ground_up_v3_training_receipt,
)
from omni_core.model import OmniDecoder
from omni_core import full_merge


def digest(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


def receipt_for(curriculum):
    contract = ground_up_training_receipt_contract(curriculum)
    return seal_ground_up_v3_training_receipt({
        **contract,
        "recordsVisited": contract["recordsExpected"],
        "recordGroupsVisited": copy.deepcopy(contract["recordGroupsExpected"]),
        "completeCoverage": True, "parametersChanged": True, "substrateChanged": True,
        "parameterChecksumBefore": "1" * 64, "parameterChecksumAfter": "2" * 64,
        "modalityParameterChecksumBefore": "3" * 64, "modalityParameterChecksumAfter": "3" * 64,
        "imaginationSelectorChecksumBefore": "4" * 64, "imaginationSelectorChecksumAfter": "4" * 64,
        "modalityParametersChanged": False, "imaginationSelectorParametersChanged": False,
        "substrateBefore": {"neurons": 0, "assemblies": 0, "synapses": 0},
        "substrateAfter": {"neurons": 3, "assemblies": 2, "synapses": 1},
        "nativeCoreParameterTensors": 1, "changedNativeCoreParameterTensors": 1,
        "changedNativeCoreTensorNames": ["decoder.output.weight"],
    })


def manifest_for(curriculum):
    reset = {key: 0 for key in (
        "replayEntriesAfter", "workingMemoryVectorsAfter", "pagedWorkingMemoryAfter",
        "recentTokensAfter", "lifecycleScratchAfter", "lifecycleFocusAfter",
        "currentContextTokensAfter", "currentContextSensorySlotsAfter",
        "liquidStateAbsoluteSumAfter", "routerMembraneAbsoluteSumAfter",
        "routerPreTraceAbsoluteSumAfter", "routerPostTraceAbsoluteSumAfter",
    )}
    reset.update(complete=True, freshAttentionBoundaryAfter=None)
    return seal_ground_up_v3_training_manifest({
        **curriculum, "trainedAt": "2026-10-06T00:00:00Z",
        "trainingReceipt": receipt_for(curriculum),
        "randomInitialization": {"algorithm": "torch-seeded-module-initialization-v1",
            "seed": 17, "parameterChecksum": "1" * 64, "exactParameterCount": 6},
        "architectureScale": {"hardwareTier": "micro", "dimensions": 2, "layers": 1,
            "feedForward": 4, "vsaDimensions": 4, "routerNeurons": 4, "denseParameterCount": 6,
            "growthCardinalityLimit": None, "growthBoundary": "live-resource-watermark", "diskStateOffload": False},
        "modalityTraining": {"source": "selected-user-data-only", "enabledModalities": [],
            "trainedModalities": [], "trainingRecords": 0, "steps": 0,
            "parametersChanged": False, "syntheticFixture": False},
        "transientStateReset": reset,
        "toolCurriculum": {"recordsVisited": curriculum["toolTrajectories"] + curriculum["negativeToolExamples"],
            "perActionCoverage": True},
        "actionTraining": {"examples": curriculum["actionExamples"]},
        "publicCapabilityReadiness": {"phase": "initial-neural-tool-curriculum",
            "curriculumVersion": ground_up_curriculum_revision(curriculum),
            "toolTrajectoriesTrained": curriculum["toolTrajectories"],
            "negativeExamplesTrained": curriculum["negativeToolExamples"],
            "capabilityOutcomeVerified": False, "readinessProbeExecuted": False,
            "readinessProbesAreOptimizerInputs": False, "systemPrompt": False,
            "toolDescriptionProse": False, "rewardModel": False, "rlhf": False},
    })


def inert_host_receiver():
    """A namespace, not an AdaptiveBrain allocation or neural owner."""
    zero = torch.zeros(1)
    return SimpleNamespace(
        config=SimpleNamespace(seed=17, native_architecture=None, origin_kind="ground-up",
            hardware_tier="micro", d_model=2, n_layers=1, d_ff=4, vsa_dim=4, router_neurons=4,
            disk_state_offload=False, vision_enabled=False, image_enabled=False,
            audio_enabled=False, video_enabled=False),
        parameter_accounting=lambda: {"mutableDenseParameters": 6}, _trainable_modules=lambda: (),
        _named_native_core_tensors=lambda: {"decoder.output.weight": None},
        parameter_checksum=lambda: "2" * 64,
        _modality_parameter_checksum=lambda: "3" * 64,
        _imagination_selector_checksum=lambda: "4" * 64,
        memory=SimpleNamespace(neurons=dict.fromkeys(range(3)), assemblies=dict.fromkeys(range(2)), synapses={0: None}),
        _public_capability_origin_receipt_valid=AdaptiveBrain._public_capability_origin_receipt_valid,
        replay=[], working_memory=[], workspace_items=[], recent_token_context=[], fresh_attention_boundary=None,
        paged_working_memory=SimpleNamespace(count=lambda: 0),
        current_context={"tokenCount": 0, "sensorySlots": 0, "tokenHash": ""},
        memory_lifecycle=SimpleNamespace(afterimage_items=[], active_focus=[]), liquid_state=zero,
        router=SimpleNamespace(population=SimpleNamespace(membrane=zero),
            synapses=SimpleNamespace(pre_trace=zero, post_trace=zero)),
    )


class GroundUpCurriculumRevisionTests(unittest.TestCase):
    def setUp(self):
        for owner in (AdaptiveBrain, OmniDecoder):
            guard = patch.object(owner, "__init__", side_effect=AssertionError("neural constructor forbidden"))
            guard.start()
            self.addCleanup(guard.stop)

    def test_historical_metadata_retains_exact_identity_and_current_data_has_new_identity(self):
        old = ground_up_v3_curriculum_manifest()
        current = current_ground_up_curriculum_manifest()
        self.assertEqual(old["sha256"], "4ac61ceb3f207e41e8858b964473052b87c85376627fa5d3880f9ee2481e13a3")
        self.assertEqual(old["trainingReceiptContract"]["sha256"], "d77c78a9ee47793ad8e5443791f98b76b6ade8742c4f2501d9a2fe50c1c886bc")
        self.assertEqual([old[key] for key in ("actionExamples", "toolTrajectories", "negativeToolExamples", "sourceRecords")], [35, 27, 6, 68])
        prior = ground_up_v4_curriculum_manifest()
        self.assertEqual(prior["sha256"], "0bca477744d4e56b93a12dcf5ccd84ec11d83004b1ecf9899e6718df4488bfda")
        self.assertEqual([prior[key] for key in ("actionExamples", "toolTrajectories", "negativeToolExamples", "sourceRecords")], [33, 26, 6, 65])
        self.assertEqual([current[key] for key in ("actionExamples", "toolTrajectories", "negativeToolExamples", "sourceRecords")], [34, 27, 6, 67])
        self.assertNotEqual(old["sha256"], current["sha256"])
        for revision in (old, prior, current):
            self.assertEqual(revision["formatVersion"], 3)
            self.assertEqual(revision["trainingReceiptContract"]["formatVersion"], 2)
            self.assertEqual(digest({key: value for key, value in revision.items() if key != "sha256"}), revision["sha256"])
            self.assertEqual(resolve_ground_up_curriculum_manifest(revision), revision)

    def test_current_practice_revision_has_exact_record_bytes(self):
        for value, expected in (
            (GROUND_UP_ACTION_EXAMPLES, "394d22d0ee5b8340f0a8b16a554c1871973b38a6bb346f84ebf8c45da5ddd229"),
            (GROUND_UP_TOOL_TRAJECTORIES, "f94f56768683fdce5f267a24749e43a9f40733f77cda03c0718b72cb2a69b5a4"),
            (GROUND_UP_TOOL_NEGATIVE_EXAMPLES, "eb8ab55450b121c90c070da12a46432bdf319acc2cdf7096cb8cb2f98ba4c6d0"),
        ):
            self.assertEqual(digest(value), expected)

    def test_both_receipt_and_manifest_contracts_validate_with_their_own_counts(self):
        for curriculum in (ground_up_v3_curriculum_manifest(), ground_up_v4_curriculum_manifest(), current_ground_up_curriculum_manifest()):
            with self.subTest(curriculum=curriculum["id"]):
                manifest = manifest_for(curriculum)
                self.assertEqual(validate_ground_up_v3_training_manifest(manifest), manifest)
                self.assertEqual(validate_ground_up_v3_training_receipt(manifest["trainingReceipt"]), manifest["trainingReceipt"])
                self.assertEqual(AdaptiveBrain._validate_ground_up_v3_training_manifest(inert_host_receiver(), manifest), manifest)

    def test_individually_valid_mixed_nested_receipts_are_rejected_in_both_directions(self):
        old, current = ground_up_v3_curriculum_manifest(), current_ground_up_curriculum_manifest()
        for outer, inner in ((old, current), (current, old)):
            with self.subTest(outer=outer["id"]):
                receipt = receipt_for(inner)
                self.assertEqual(validate_ground_up_v3_training_receipt(receipt), receipt)
                with self.assertRaisesRegex(ValueError, "does not match its manifest"):
                    seal_ground_up_v3_training_manifest({**outer, "trainingReceipt": receipt})

    def test_unknown_identity_and_resealed_wrong_counts_or_ids_are_rejected(self):
        for curriculum in (ground_up_v3_curriculum_manifest(), current_ground_up_curriculum_manifest()):
            for field, value in (("recordsVisited", 1), ("curriculumId", "wrong"), ("curriculumSha256", "0" * 64)):
                with self.subTest(curriculum=curriculum["id"], field=field):
                    bad = seal_ground_up_v3_training_receipt({**receipt_for(curriculum), field: value})
                    with self.assertRaises(ValueError):
                        validate_ground_up_v3_training_receipt(bad)

    def test_historical_and_current_origins_remain_eligible_with_manifest_bound_public_counts(self):
        for curriculum in (ground_up_v3_curriculum_manifest(), current_ground_up_curriculum_manifest()):
            host = inert_host_receiver()
            host.ground_up_training_manifest = manifest_for(curriculum)
            host._starter_action_language_cache = object()
            host._starter_action_internal_cache = object()
            host._starter_action_target_cache = object()
            self.assertTrue(eligible_ground_up_rehearsal(host))
            public = host.ground_up_training_manifest["publicCapabilityReadiness"]
            public["curriculumVersion"] = 7
            self.assertFalse(eligible_ground_up_rehearsal(host))

    def test_supplementary_source_is_current_sixty_seven_and_origin_is_never_rewritten(self):
        old, current = ground_up_v3_curriculum_manifest(), current_ground_up_curriculum_manifest()
        before = copy.deepcopy(old)
        source = ground_up_rehearsal_source_metadata(old)
        self.assertEqual(source["curriculumId"], current["id"])
        self.assertEqual(source["curriculumSha256"], current["sha256"])
        self.assertEqual(source["originCurriculumId"], old["id"])
        self.assertEqual(source["originCurriculumSha256"], old["sha256"])
        self.assertEqual(source["recordsVisited"], 67)
        self.assertEqual(source["expectedRecords"], 67)
        self.assertEqual(source["trainingDataSha256"], digest({"actions": GROUND_UP_ACTION_EXAMPLES,
            "trajectories": GROUND_UP_TOOL_TRAJECTORIES, "negatives": GROUND_UP_TOOL_NEGATIVE_EXAMPLES}))
        self.assertEqual(old, before)
        self.assertNotIn("originCurriculumSha256", ground_up_rehearsal_source_metadata(current))
        with self.assertRaises(ValueError):
            ground_up_rehearsal_source_metadata("0" * 64)

    def test_actual_origin_validation_uses_saved_revision_counts_without_loading_a_brain(self):
        for curriculum in (ground_up_v3_curriculum_manifest(), current_ground_up_curriculum_manifest()):
            host = inert_host_receiver()
            host.engine_path = Path("/synthetic-metadata-only")
            host._ground_up_origin_is_complete = lambda _path: True
            manifest = manifest_for(curriculum)
            saved = {"config": {"origin_kind": "ground-up"}, "ground_up_training_manifest": manifest}
            with patch.object(Path, "is_file", return_value=True), patch("omni_core.brain.read_json", return_value=saved):
                self.assertTrue(AdaptiveBrain._verify_ground_up_action_origin(host))
                manifest["actionTraining"]["examples"] -= 1
                self.assertFalse(AdaptiveBrain._verify_ground_up_action_origin(host))

    def test_connected_origin_metadata_uses_each_resolved_revision_and_bound_public_receipt(self):
        for curriculum in (ground_up_v3_curriculum_manifest(), current_ground_up_curriculum_manifest()):
            manifest = seal_ground_up_v3_training_manifest({**manifest_for(curriculum), "baseFrozen": False})
            owner = "metadata-only-owner"
            saved = {"brain_id": owner, "config": {"origin_kind": "ground-up"}, "ground_up_training_manifest": manifest}
            packed = {"metadata": {
                "groundUpCurriculumSha256": curriculum["sha256"],
                "groundUpTrainingManifestSha256": manifest["contentSha256"],
                "groundUpTrainingReceiptSha256": manifest["trainingReceipt"]["contentSha256"],
                "parameterChecksum": manifest["trainingReceipt"]["parameterChecksumAfter"],
                "originKind": "ground-up", "baseFrozen": False, "brainId": owner,
            }}
            region = {"regionId": "metadata-region", "parentId": owner}
            with patch.object(full_merge, "validate_connected_descriptor", return_value={"regions": [region]}), \
                    patch.object(full_merge, "resolve_connected_input", return_value=Path("/synthetic-metadata-only")), \
                    patch.object(full_merge, "read_json", return_value=saved), \
                    patch.object(Path, "is_file", return_value=True), patch.object(Path, "is_symlink", return_value=False), \
                    patch("omni_core.ternary_packing.verify_ternary_shards", return_value=SimpleNamespace(manifest=packed)):
                result = full_merge.connected_parent_action_curriculum(
                    Path("/synthetic-metadata-only"), {}, AdaptiveBrain._public_capability_origin_receipt_valid,
                )
                self.assertIsNotNone(result)
                self.assertEqual(result["curriculum"], curriculum)
                manifest["publicCapabilityReadiness"]["curriculumVersion"] = 7
                self.assertIsNone(full_merge.connected_parent_action_curriculum(
                    Path("/synthetic-metadata-only"), {}, AdaptiveBrain._public_capability_origin_receipt_valid,
                ))


if __name__ == "__main__":
    unittest.main()
