"""Closed recursive header parser unit cases, not a merged-brain proof."""
from __future__ import annotations
import importlib
import hashlib
import json
import unittest

import test_ultra_complete_state as fixture

H = importlib.import_module(fixture.PACKAGE + ".ultra_connected_complete_header")
I = importlib.import_module(fixture.PACKAGE + ".ultra_native_identity")
S = importlib.import_module(fixture.PACKAGE + ".ultra_state_store")


class ConnectedHeaderCases(unittest.TestCase):
    def header(self):
        pointer = lambda owner: S.StatePointer(owner, "gen-" + "a" * 32, 3, "b" * 64).record()
        parent = {"format": "omni-ultra-complete-brain-state", "version": 1,
            "pointer": pointer("brain-ultra-complete:" + hashlib.sha256(b"source").hexdigest()), "metadataSha256": "c" * 64}
        ownership = {"format": "omni-ultra-connected-ownership", "version": 2, "bridgeRegionId": "connections", "components": [
            {"regionId": "left/μ", "parentIds": ["source"], "completeSha256": "d" * 64, "runtimeSha256": "e" * 64,
                "nativeOwnerIds": [], "qualifiedOwnerAddresses": []},
            {"regionId": "connections", "parentIds": ["destination"], "completeSha256": "f" * 64, "runtimeSha256": "e" * 64,
                "nativeOwnerIds": [], "qualifiedOwnerAddresses": []}]}
        ownership["sha256"] = hashlib.sha256(json.dumps(ownership, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        identity = I.native_identity("destination")
        return {"format": H.FORMAT, "version": 1, "ownership": ownership,
            "neural": {"format": fixture.C.NEURAL_COMPONENT, "version": 1, "pointer": pointer(I.native_namespace(identity))},
            "bridge": {"nativeIdentity": identity, "memory": {"format": fixture.C.MEMORY_COMPONENT, "version": 1,
                "pointer": pointer("memory"), "counts": {"neurons": 0, "assemblies": 0, "synapses": 0}}},
            "parents": [{"regionId": "left/μ", "parentIds": ["source"], "sourceBrainId": "source",
                "sourceEnginePath": H.component_engine_path("left/μ", "source"), "sourceOriginalParent": parent,
                "sourceMetadataSha256": "d" * 64, "currentBrainId": "source",
                "currentEnginePath": H.component_engine_path("left/μ", "current", parent["pointer"]["generation"]),
                "currentParent": parent, "currentMetadataSha256": "1" * 64}]}

    def test_exact_qualified_recursive_header_and_immutable_generation_paths(self):
        value = self.header()
        self.assertIs(H.validate_connected_complete_header(value), value)
        self.assertIn("/current/gen-", value["parents"][0]["currentEnginePath"])
        with self.assertRaisesRegex(ValueError, "generation"): H.component_engine_path("left", "current")
        value["parents"][0]["currentEnginePath"] = H.component_engine_path("left/μ", "source")
        with self.assertRaisesRegex(ValueError, "paths"): H.validate_connected_complete_header(value)

    def test_source_current_identity_and_ownership_hash_cannot_be_reinterpreted(self):
        value = self.header(); value["ownership"]["components"][0]["regionId"] = "different"
        with self.assertRaisesRegex(ValueError, "checksum"): H.validate_connected_complete_header(value)
        value = self.header(); value["parents"][0]["sourceMetadataSha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source parent"): H.validate_connected_complete_header(value)
        value = self.header(); value["parents"][0]["currentBrainId"] = "renamed"
        with self.assertRaisesRegex(ValueError, "another runtime"): H.validate_connected_complete_header(value)


if __name__ == "__main__": unittest.main()
