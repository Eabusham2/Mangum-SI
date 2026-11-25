"""NEW DATA/negative/AST guards, NOT a positive native continuation proof.

No Source, Brain/model constructor, sampler, generation, Root CAS, artifact,
physical capacity, cold issuer, or actual Worker dispatch is exercised here.
Run only in a separately authorized frozen-source/origin-audited cohort.
"""
from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest


class InheritedImaginationContinuationBoundaries(unittest.TestCase):
    def test_closed_continuation_and_attempt_remain_data_only(self):
        from omni_core.ultra_inherited_imagination_files import (
            digest, native_data_operation_id, validate_continuation_request, validate_attempt_pointer,
        )
        root, source, execution = "root-data", "child-data", "1" * 64
        source_action, authorization = "2" * 32, "12345678-1234-4234-8234-123456789abc"
        action = digest(["inherited-new-effect-1", root, execution, source_action])[:32]
        request = {"brainId": root, "storagePath": "/data-only/never-opened", "streamId": "root-turn",
            "neuralActionId": action, "authorizationExecutionId": authorization, "ownerNonce": "3" * 32, "intentSha256": "4" * 64}
        self.assertIs(validate_continuation_request(request), request)
        for extra in ("cue", "seed", "settings", "sourcePreserved", "committed", "permission"):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_continuation_request({**request, extra: True})

        def reference(kind, identifier, sequence):
            return {"sequence": sequence, "sourceRef": "trace:ultra-inherited-imagination-" + kind + ":" + identifier,
                "sourceDigest": "5" * 64, "rowDigest": "6" * 64, "attentionEpoch": 0, "recordedAt": "synthetic-data-only"}

        record = {"format": "omni-ultra-inherited-imagination-attempt", "version": 1, "stage": "started",
            "rootBrainId": root, "rootExecutionId": execution, "rootTurnId": "root-turn", "rootActionId": action,
            "sourceBrainId": source, "sourceTurnId": "original-turn", "sourceActionId": source_action,
            "intentSha256": request["intentSha256"], "choiceSha256": "7" * 64, "generationFamilySha256": "8" * 64,
            "authorizationExecutionId": authorization, "authorizationIntentSha256": "9" * 64,
            "operationId": native_data_operation_id(root, execution, action, authorization),
            "sourceIntentRef": reference("intent", source_action, 1), "rootIntentRef": reference("intent", action, 1)}
        pointer = {"record": record, "sourceRef": reference("attempt", source_action, 2), "rootRef": reference("attempt", action, 2)}
        self.assertIs(validate_attempt_pointer(pointer), pointer)
        changed = copy.deepcopy(pointer)
        changed["record"]["authorizationExecutionId"] = "12345678-1234-4234-8234-123456789abd"
        with self.assertRaises(ValueError): validate_attempt_pointer(changed)
        changed = copy.deepcopy(pointer)
        changed["record"]["effectPermission"] = True
        with self.assertRaises(ValueError): validate_attempt_pointer(changed)

    def test_serialized_shapes_cannot_issue_current_media_owners(self):
        from omni_core.ultra_inherited_imagination_deferred import (
            DeferredInheritedImaginationCue, _DeferredMediaOperation, require_deferred_media_operation,
        )
        from omni_core.ultra_inherited_imagination_generation import require_imagination_generation_permit
        from omni_core.root_result_handoff import root_result_allocation_ack
        shape = SimpleNamespace(started=False, phase="retained", sourcePreserved=True, committed=True)
        with self.assertRaises(TypeError): DeferredInheritedImaginationCue(object(), shape)
        with self.assertRaises(TypeError): _DeferredMediaOperation(object(), shape, shape, "fake-raw-id")
        with self.assertRaises(TypeError): require_deferred_media_operation(shape)
        with self.assertRaises(TypeError): require_imagination_generation_permit(shape, shape)
        self.assertIsNone(root_result_allocation_ack(SimpleNamespace(permit=None)))  # No ACK owner or positive authority.

    def test_actual_source_routes_compute_only_to_normal_serial_dispatch(self):
        project = Path(__file__).resolve().parents[2]
        tree = ast.parse((project / "engine" / "worker.py").read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        methods = {node.name: node for node in worker.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        handler = methods["continue_inherited_imagination"]
        calls = {node.func.attr for node in ast.walk(handler) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        self.assertFalse({"_get", "_job", "load", "submit"} & calls)
        control_strings = {node.value for node in ast.walk(methods["dispatch_control"]) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        self.assertNotIn("continue_inherited_imagination", control_strings)
        registered = [node for node in ast.walk(methods["__init__"]) if isinstance(node, ast.Dict)
            and any(isinstance(key, ast.Constant) and key.value == "continue_inherited_imagination" for key in node.keys)]
        self.assertEqual(len(registered), 1)
        source = ast.parse((project / "engine" / "omni_core" / "ultra_inherited_imagination_deferred.py").read_text())
        operation = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "_DeferredMediaOperation")
        generated = next(node for node in operation.body if isinstance(node, ast.FunctionDef) and node.name == "_generate")
        forward_entered = next(index for index, node in enumerate(ast.walk(generated)) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Attribute) and target.attr == "started" for target in node.targets))
        self.assertGreaterEqual(forward_entered, 0)  # Presence only: NOT a runtime ordering or neural proof.
        handoff = ast.parse((project / "engine" / "omni_core" / "root_result_handoff.py").read_text())
        helper = next(node for node in handoff.body if isinstance(node, ast.ClassDef) and node.name == "_RootResultHandoff")
        detach = next(node for node in helper.body if isinstance(node, ast.FunctionDef) and node.name == "retire_unselected_publication")
        literals = {node.value for node in ast.walk(detach) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        self.assertTrue({"not-attempted", "old", "root"} <= literals)
        attributes = {node.attr for node in ast.walk(detach) if isinstance(node, ast.Attribute)}
        self.assertTrue({"_state", "proof", "retire_old"} <= attributes)
        self.assertNotIn("release", attributes)  # OLD still routes through its actual rollback+cleanup owner.


if __name__ == "__main__":
    unittest.main()
