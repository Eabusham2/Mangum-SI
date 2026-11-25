"""NEW closed DATA/AST controls, not genuine storage/Source retirement proof.

No Brain, Source, privately issued live registration/producer/permission,
generation, operator dialog, Worker dispatch, unlink or quota grant is created.
Only this explicit three-method cohort may run after current-source freezing.
"""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import unittest


def _attempt():
    from omni_core.ultra_inherited_imagination_files import digest, native_data_operation_id
    root, execution, original = "discard-data-root", "1" * 64, "2" * 32
    action = digest(["inherited-new-effect-1", root, execution, original])[:32]
    authorization = "12345678-1234-4234-8234-123456789abc"
    def reference(kind, identifier, sequence):
        return {"sequence": sequence, "sourceRef": "trace:ultra-inherited-imagination-" + kind + ":" + identifier,
            "sourceDigest": "3" * 64, "rowDigest": "4" * 64, "attentionEpoch": 0, "recordedAt": "synthetic-dormant-DATA-only"}
    record = {"format": "omni-ultra-inherited-imagination-attempt", "version": 1, "stage": "started",
        "rootBrainId": root, "rootExecutionId": execution, "rootTurnId": "data-turn", "rootActionId": action,
        "sourceBrainId": "data-child", "sourceTurnId": "original-data-turn", "sourceActionId": original,
        "intentSha256": "5" * 64, "choiceSha256": "6" * 64, "generationFamilySha256": "7" * 64,
        "authorizationExecutionId": authorization, "authorizationIntentSha256": "8" * 64,
        "operationId": native_data_operation_id(root, execution, action, authorization),
        "sourceIntentRef": reference("intent", original, 1), "rootIntentRef": reference("intent", action, 1)}
    return {"record": record, "sourceRef": reference("attempt", original, 2), "rootRef": reference("attempt", action, 2)}


class InheritedImaginationDiscardData(unittest.TestCase):
    def test_closed_discard_target_hash_and_counts_are_data_only(self):
        from omni_core.ultra_inherited_imagination_files import digest, validate_discard_target
        attempt = _attempt()["record"]
        target = {"format": "omni-ultra-native-media-discard-target", "version": 1,
            "brainId": attempt["rootBrainId"], "streamId": attempt["rootTurnId"], "neuralActionId": attempt["rootActionId"],
            "operationId": attempt["operationId"], "authorizationExecutionId": attempt["authorizationExecutionId"],
            "intentSha256": attempt["intentSha256"], "ownerNonce": "9" * 32, "discardNonce": "a" * 32,
            "temporaryFiles": 2, "temporaryBytes": 17, "preservedArtifactFiles": 1, "preservedArtifactBytes": 31}
        target["targetSha256"] = digest(target)
        self.assertIs(validate_discard_target(target), target)
        for name, value in (("temporaryBytes", 18), ("temporaryFiles", True), ("version", True)):
            changed = {**target, name: value}
            with self.subTest(name=name), self.assertRaises(ValueError): validate_discard_target(changed)
        for name in ("permission", "sourcePreserved", "producerExited", "discarded"):
            with self.subTest(extra=name), self.assertRaises(ValueError): validate_discard_target({**target, name: True})
        empty = {**target, "temporaryFiles": 0, "temporaryBytes": 0}
        empty["targetSha256"] = digest({key: value for key, value in empty.items() if key != "targetSha256"})
        self.assertIs(validate_discard_target(empty), empty)  # DATA census 0/0, not fake allocated bytes or a live fate.

    def test_retirement_audit_is_closed_original_data_not_a_no_backing_grant(self):
        from omni_core.ultra_inherited_imagination_files import validate_storage_data, validate_no_backing_data
        attempt = _attempt()
        row = {"format": "omni-ultra-native-media-storage-data", "version": 1,
            "operationId": attempt["record"]["operationId"], "intentSha256": attempt["record"]["intentSha256"],
            "ordinal": 0, "role": "canvas", "state": "retired", "logicalPath": "intermediates/0.activity",
            "retirement": {"format": "omni-ultra-native-media-retirement", "version": 1, "kind": "operator-discard",
                "executionId": "12345678-1234-4234-8234-123456789abd", "intentSha256": "b" * 64,
                "targetSha256": "c" * 64, "discardNonce": "d" * 32}}
        original = copy.deepcopy(row)
        self.assertIs(validate_storage_data(row, attempt), row)
        self.assertEqual(row, original)  # Original author/intent/logical address is never rewritten.
        for changed in ({**row, "state": "bound"}, {**row, "intentSha256": "e" * 64},
                {**row, "retirement": {**row["retirement"], "kind": "stopped"}},
                {**row, "retirement": {**row["retirement"], "permission": True}}):
            with self.subTest(changed=changed), self.assertRaises(ValueError): validate_storage_data(changed, attempt)
        # A no-backing record is DATA only and cannot carry the operator's
        # actual retirement/permission or substitute for a bound file fate.
        marker = {"format": "omni-ultra-native-media-no-backing", "version": 1,
            "operationId": row["operationId"], "intentSha256": row["intentSha256"], "storageDataSha256": "f" * 64,
            "entries": [{"ordinal": 0, "role": "canvas", "logicalPath": row["logicalPath"]}], "retirement": row["retirement"]}
        with self.assertRaises(ValueError): validate_no_backing_data(marker, attempt, {0: row})

    def test_actual_worker_routes_are_serial_only_and_exit_is_lexical(self):
        root = Path(__file__).resolve().parents[2]
        source = ast.parse((root / "engine" / "worker.py").read_text())
        worker = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        methods = {node.name: node for node in worker.body if isinstance(node, ast.FunctionDef)}
        controls = {node.value for node in ast.walk(methods["dispatch_control"]) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        transport = ast.parse((root / "engine" / "worker_transport.py").read_text())
        transport_strings = {node.value for node in ast.walk(transport) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        for name in ("prepare_inherited_imagination_discard", "discard_inherited_imagination_data"):
            calls = {node.func.attr for node in ast.walk(methods[name]) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
            self.assertFalse({"_get", "load", "submit", "generate_modality"} & calls)
            self.assertNotIn(name, controls); self.assertNotIn(name, transport_strings)
            registrations = [node for node in ast.walk(methods["__init__"]) if isinstance(node, ast.Dict)
                and any(isinstance(key, ast.Constant) and key.value == name for key in node.keys)]
            self.assertEqual(len(registrations), 1)
        generation = ast.parse((root / "engine" / "omni_core" / "ultra_inherited_imagination_generation.py").read_text())
        for name in ("OriginalInheritedImaginationGeneration", "DeferredInheritedImaginationGeneration"):
            kind = next(node for node in generation.body if isinstance(node, ast.ClassDef) and node.name == name)
            execution = next(node for node in kind.body if isinstance(node, ast.FunctionDef) and node.name == "execution")
            final_calls = {node.func.attr for scope in ast.walk(execution) if isinstance(scope, ast.Try)
                for statement in scope.finalbody for node in ast.walk(statement) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
            self.assertTrue({"reset", "end_producer"} <= final_calls)  # AST only, NOT actual exit/retirement authority.


if __name__ == "__main__": unittest.main()
