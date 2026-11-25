"""Closed proof metadata and actual bounded file custody, no model construction."""
from __future__ import annotations
import importlib
import json
import unittest
from unittest.mock import patch

import test_ultra_complete_state as fixture

P = importlib.import_module(fixture.PACKAGE + ".ultra_identity_provenance")
I = importlib.import_module(fixture.PACKAGE + ".ultra_identity_rebind")
S = importlib.import_module(fixture.PACKAGE + ".ultra_state_store")


class IdentityProofCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.sql_fixture.SqliteCases(methodName="test_allocated_gaps_do_not_get_renumbered")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.engine = self.case.root / "proof-engine"; self.engine.mkdir()
        def pointer(owner):
            return S.StatePointer(owner, "gen-" + "b" * 32, 1, "a" * 64)
        neural = fixture.C.neural_component(pointer("native-owner"))
        memory = {"format": fixture.C.MEMORY_COMPONENT, "version": 1, "pointer": pointer("memory-owner").record(),
            "counts": {"neurons": 0, "assemblies": 0, "synapses": 0}}
        compatibility = {"declaration": {"format": "metadata-only-unit-fixture", "value": 1.0}}
        compatibility["sha256"] = P._digest(compatibility["declaration"])
        diagnostic = {"format": "omni-ultra-core-delta-resume", "version": 1, "bindingId": "f" * 64}
        manifest = {"format": "metadata-only-unit-fixture", "version": 3, "ultraNative": True, "brainId": "source",
            "checkpointId": "c" * 32, "bindingId": "f" * 64,
            "binding": {"mutable": neural, "substrate": memory, "coreSha256": "d" * 64},
            "neuralState": {"format": "omni-ultra-execution-neural-binding", "version": 1,
                "neural": neural, "memory": memory, "parameterChecksum": "d" * 64},
            "ultraRuntimeCompatibility": compatibility, "journal": {"manifestSha256": P._digest(diagnostic)}}
        self.proof = {"format": P.PROOF_FORMAT, "version": 1, "sourceBrainId": "source", "checkpointId": "c" * 32,
            "manifest": manifest, "manifestSha256": P._digest(manifest),
            "diagnosticManifest": diagnostic, "diagnosticManifestSha256": P._digest(diagnostic)}
        self.reference = P.proof_reference(self.proof)
        source = {"brain_id": "source", "mutable_state": neural, "substrate": {"persistence": memory}}
        parent = pointer("brain-ultra-complete:" + P.hashlib.sha256(b"source").hexdigest())
        self.metadata = dict(source, brain_id="target", runtimeIdentityRebind=I.append_rebind(source, parent, "target"))
        self.metadata[P.FIELD] = P.append_proof(self.metadata, self.reference)
        self.path = self.engine / self.reference["path"]; self.path.parent.mkdir(parents=True)
        self.path.write_bytes(P.canonical(self.proof))
        self.resources = importlib.import_module(fixture.PACKAGE + ".ultra_host_resources").UltraHostResources(self.case.policy)
        self.addCleanup(self.resources.close)

    def test_exact_reference_ignores_unlisted_origin_files_and_detects_late_raw_mutation(self):
        ignored = self.path.parent / ("e" * 64 + ".json"); ignored.write_text("not a referenced proof")
        with P.IdentityProofBoundary(self.engine, self.metadata, resources=self.resources) as boundary:
            self.assertEqual([path for path, _identity in boundary.files], [self.path])
            self.assertTrue(boundary.validate())
            self.path.write_bytes(self.path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "changed"): boundary.validate()
        with self.assertRaisesRegex(ValueError, "seal"):
            with P.IdentityProofBoundary(self.engine, self.metadata, resources=self.resources): pass

    def test_foreign_or_duplicate_reference_and_original_manifest_tampering_refuse(self):
        foreign = dict(self.reference, sourceBrainId="unrelated")
        with self.assertRaisesRegex(ValueError, "unbound"):
            P.validate_provenance(dict(self.metadata, **{P.FIELD: {"format": P.FORMAT, "version": 1, "proofs": [foreign]}}))
        with self.assertRaisesRegex(ValueError, "repeated"):
            P.validate_provenance(dict(self.metadata, **{P.FIELD: {"format": P.FORMAT, "version": 1, "proofs": [self.reference, self.reference]}}))
        changed = json.loads(P.canonical(self.proof)); changed["manifest"]["brainId"] = "unrelated"
        with self.assertRaisesRegex(ValueError, "binding"): P.proof_reference(changed)
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            with P.IdentityProofBoundary(self.engine, self.metadata, resources=self.resources): pass


if __name__ == "__main__": unittest.main()
