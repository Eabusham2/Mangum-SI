"""Closed app-dispatch/metadata contracts, not a full constructor/load proof."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import test_ultra_connected_architecture as fixture


PACKAGE = fixture.PACKAGE
B = importlib.import_module(PACKAGE + ".ultra_connected_birth")
M = importlib.import_module(PACKAGE + ".ultra_connected_merge")
R = importlib.import_module(PACKAGE + ".ultra_connected_regions")
F = importlib.import_module(PACKAGE + ".full_merge")
C = importlib.import_module(PACKAGE + ".config")
I = importlib.import_module(PACKAGE + ".ultra_inherited_execution")


class ConnectedApplicationContractCases(unittest.TestCase):
    def descriptor(self):
        source = fixture.parent("left", "r-left")
        pointer = source["sourceComplete"]
        ownership = {"format": "omni-ultra-connected-ownership", "version": 2, "bridgeRegionId": "connections",
            "components": [{"regionId": "r-left", "parentIds": ["left"], "completeSha256": source["sourceMetadataSha256"],
                "runtimeSha256": "e" * 64, "nativeOwnerIds": ["original-id"], "qualifiedOwnerAddresses": [["r-left", "original-id"]]},
                {"regionId": "connections", "parentIds": ["connections"], "completeSha256": "f" * 64,
                    "runtimeSha256": "e" * 64, "nativeOwnerIds": [], "qualifiedOwnerAddresses": []}]}
        ownership["sha256"] = hashlib.sha256(json.dumps(ownership, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        body = {"format": R.FORMAT, "formatVersion": 1, "nativeOwnership": ownership,
            "regions": [{"regionId": "r-left", "parentId": "left", "parentIds": ["left"],
                "config": {"hardware_tier": "ultra-workstation"}, "sourceMetadataSha256": source["sourceMetadataSha256"], "sourceComplete": pointer}]}
        return {**body, "sha256": hashlib.sha256(R._canonical(body)).hexdigest()}

    def test_explicit_native_merge_dispatch_never_calls_legacy_tensor_parent_inspector(self):
        settings = SimpleNamespace(hardware_tier="ultra-workstation")
        with patch.object(M, "assemble_native_connected", return_value={"actual-dispatch": True}) as native, \
                patch.object(F, "_parents_from_request", side_effect=AssertionError("legacy tensor path was used")):
            self.assertEqual(F.assemble_full_merge(Path("/inert-staging"), "new", [], settings), {"actual-dispatch": True})
        native.assert_called_once()

    def test_source_wrapper_preserves_exact_complete_proof_and_rejects_native16(self):
        value = self.descriptor()
        self.assertEqual(R.validate_native_connected_regions(value), value)
        value["regions"][0]["config"]["hardware_tier"] = "workstation"
        value["sha256"] = hashlib.sha256(R._canonical({key: item for key, item in value.items() if key != "sha256"})).hexdigest()
        with self.assertRaisesRegex(ValueError, "component/source"): R.validate_native_connected_regions(value)

    def test_constructor_plan_is_one_use_and_selected_source_set_is_closed(self):
        descriptor = fixture.descriptor()
        config = SimpleNamespace(native_architecture=descriptor, hardware_tier="ultra-workstation")
        declarations = [{"brainId": name, "enginePath": "inputs/" + name + "/engine", "generationSha256": "a" * 64} for name in ("left", "right")]
        with tempfile.TemporaryDirectory(prefix="ultra-connected-plan-contract-") as directory:
            value = B.selected_connected_birth_plan("new", directory, config, declarations)
            value.require_constructor("new", directory, config)
            with self.assertRaisesRegex(ValueError, "exact.*plan"): value.require_constructor("other", directory, config)
            with self.assertRaisesRegex(ValueError, "exact.*plan"): value.require_constructor("new", directory, copy.copy(config))
            value._constructed = True
            with self.assertRaisesRegex(ValueError, "unused"): value.require_constructor("new", directory, config)
            with self.assertRaisesRegex(ValueError, "declarations differ"):
                B.selected_connected_birth_plan("new", directory, config, [*declarations, {"brainId": "extra", "enginePath": "inputs/extra/engine", "generationSha256": "a" * 64}])
        with self.assertRaisesRegex(ValueError, "exact selected-source"): B.require_connected_constructor(None, "new", "/inert", config)

    def test_connected_config_uses_declared_global_bookkeeping_shape_but_no_model_constructor(self):
        descriptor = fixture.descriptor()
        settings = C.OmniConfig(hardware_tier="ultra-workstation", native_architecture=descriptor)
        config = M.connected_config(settings)
        self.assertEqual(config.native_architecture, descriptor)
        self.assertEqual((config.d_model, config.idea_dim, config.vsa_dim, config.n_layers), (4, 4, 32, 1))
        self.assertEqual(config.max_seq_len, settings.max_seq_len)

    def test_delegated_current_record_closes_original_and_real_queue_frontier_not_status_flags(self):
        descriptor = self.descriptor()
        row = descriptor["regions"][0]
        path = "engine/ultra-connected/" + hashlib.sha256(b"r-left").hexdigest() + "/source/engine"
        body = {"format": "omni-ultra-inherited-execution-delegation", "version": 1, "rootBrainId": "joined",
            "regionId": "r-left", "sourceBrainId": "left", "originalSourceEnginePath": path,
            "sourceCompleteParent": row["sourceComplete"], "sourceMetadataSha256": row["sourceMetadataSha256"],
            "queueEntry": {"id": "1" * 64, "parentId": "left", "regionPath": ["r-left"], "sourceEnginePath": path,
                "sourceCheckpointId": "2" * 32, "sourceManifestSha256": "3" * 64, "sourceBindingId": "4" * 64,
                "originalTurnId": "turn-original", "workerStateSha256": "5" * 64}}
        value = {**body, "sha256": hashlib.sha256(I.canonical(body)).hexdigest()}
        self.assertIs(I.validate_execution_delegation(value), value)
        value["queueEntry"]["status"] = "complete"
        with self.assertRaisesRegex(ValueError, "closed"): I.validate_execution_delegation(value)
        value["queueEntry"].pop("status")
        value["queueEntry"]["sourceBindingId"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum"): I.validate_execution_delegation(value)


if __name__ == "__main__": unittest.main()
