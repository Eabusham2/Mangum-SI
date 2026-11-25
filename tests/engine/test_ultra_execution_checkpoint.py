"""Closed Ultra execution protocol and guards, not a trained-brain test."""
from __future__ import annotations

import copy
import hashlib
import importlib
from types import SimpleNamespace
import unittest

import torch

import test_ultra_host_activity_state as fixture

U = importlib.import_module(fixture.PACKAGE + ".ultra_execution_checkpoint")
C = importlib.import_module(fixture.PACKAGE + ".ultra_complete_state")
G = importlib.import_module(fixture.PACKAGE + ".generation_cursor")


class ExecutionProtocolCases(unittest.TestCase):
    def manifest(self):
        neural = C.neural_component(fixture.S.StatePointer("scope", "gen-" + "a" * 32, 4, "1" * 64))
        memory = {"format": C.MEMORY_COMPONENT, "version": 1,
            "pointer": fixture.S.StatePointer("memory", "gen-" + "b" * 32, 4, "2" * 64).record(),
            "counts": {"neurons": 1, "assemblies": 2, "synapses": 3}}
        declaration = {"format": "omni-ultra-exact-activity-runtime", "version": 1}
        binding = {"brainId": "fixture", "turnId": "turn-1", "mutable": neural, "substrate": memory,
            "coreSha256": "3" * 64, "attentionEpoch": 0}
        return {"version": 3, "ultraNative": True, "binding": binding,
            "neuralState": {"format": "omni-ultra-execution-neural-binding", "version": 1,
                "neural": neural, "memory": memory, "parameterChecksum": "3" * 64},
            "ultraRuntimeCompatibility": {"declaration": declaration,
                "sha256": hashlib.sha256(U.canonical(declaration)).hexdigest()}}

    def test_ultra_manifest_uses_exact_components_and_never_legacy_file_or_global_rng_aliases(self):
        value = self.manifest()
        U.validate_ultra_manifest(value)
        for field in ("globalRng", "neuralFiles", "runtimeCompatibility"):
            corrupted = copy.deepcopy(value); corrupted[field] = {}
            with self.assertRaises(ValueError): U.validate_ultra_manifest(corrupted)

    def test_missing_mismatched_or_foreign_component_schema_refuses(self):
        for change in (lambda value: value["neuralState"].update(parameterChecksum="4" * 64),
                lambda value: value["neuralState"]["neural"].update(format="legacy-placeholder"),
                lambda value: value["ultraRuntimeCompatibility"].update(sha256="0" * 64)):
            value = self.manifest(); change(value)
            with self.assertRaises(ValueError): U.validate_ultra_manifest(value)

    def test_private_rng_marker_is_exact_and_bound_to_one_brain(self):
        marker = U.private_rng_marker("fixture")
        U.require_private_rng(marker, "fixture")
        for value in (None, {}, dict(marker, brainId="other"), dict(marker, cpu="fake-global-state")):
            with self.assertRaises(ValueError): U.require_private_rng(value, "fixture")

    def test_raw_private_sampler_frontier_changes_are_detected_without_global_rng(self):
        private = torch.Generator(device="cpu"); private.manual_seed(7)
        cursor = G.NativeGenerationCursor(torch.tensor([[1, 2]]), 2, None, None, [], private.get_state(),
            None, 2, 2, 4, {"context_capacity": 8}, {})
        initial = U._fingerprint(cursor)
        cursor.rng_state[0] ^= 1
        self.assertNotEqual(U._fingerprint(cursor), initial)
        cursor.rng_state[0] ^= 1
        original = U._fingerprint(cursor)
        cursor.options["context_capacity"] = 9
        self.assertNotEqual(U._fingerprint(cursor), original)


class SourceBindingCases(unittest.TestCase):
    def binding(self):
        manifest = ExecutionProtocolCases().manifest()
        rows = {"count": 2, "highWaterId": 7, "allocationSequence": 11, "rowSha256": "5" * 64}
        return {"format": C.SOURCE_BINDING, "version": 1,
            "neural": manifest["neuralState"]["neural"], "memory": manifest["neuralState"]["memory"],
            "parameterChecksum": "3" * 64, "replay": dict(rows), "working": dict(rows)}

    def test_source_binding_preserves_cursor_source_job_fields_and_distinguishes_actual_state_protocol(self):
        binding = self.binding()
        cursor = {"formatVersion": 2, "neuralStateChecksum": "3" * 64, "commitSequence": 8,
            "jobId": "keep-exact-job", "sourceIdentity": "keep-exact-source", "byteCursor": 1234}
        brain = SimpleNamespace(ingestion_checkpoints={"a" * 64: cursor}, ingestion_joint_generation=None)
        C.bind_ingestion(brain, binding)
        self.assertEqual(cursor["jobId"], "keep-exact-job")
        self.assertEqual(cursor["sourceIdentity"], "keep-exact-source")
        self.assertEqual(cursor["byteCursor"], 1234)
        self.assertEqual(cursor["committedGeneration"], binding)
        self.assertNotIn("activeGeneration", cursor["committedGeneration"]["neural"])
        C.validate_ingestion_joint(brain, {"ingestion_joint_generation": brain.ingestion_joint_generation}, binding)
        cursor["byteCursor"] += 1
        with self.assertRaises(C.UltraCompleteStateError):
            C.validate_ingestion_joint(brain, {"ingestion_joint_generation": brain.ingestion_joint_generation}, binding)

    def test_source_binding_refuses_swapped_pointer_or_history_frontier(self):
        value = self.binding()
        C.validate_ingestion_binding(value)
        for key in ("neural", "memory"):
            corrupted = copy.deepcopy(value); corrupted[key]["pointer"]["generation"] = "../../other"
            with self.assertRaises(ValueError): C.validate_ingestion_binding(corrupted)
        value["working"]["allocationSequence"] = 0
        with self.assertRaises(C.UltraCompleteStateError): C.validate_ingestion_binding(value)


if __name__ == "__main__": unittest.main()
