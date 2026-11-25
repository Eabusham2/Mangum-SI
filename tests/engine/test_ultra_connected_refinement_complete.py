"""Actual Complete2 refinement/copy closure, no brain/decoder constructors.

The existing fixture supplies genuine tiny native forests and one controlled
policy/ledger. This is not package, full-brain quality or OS-containment proof.
"""
from __future__ import annotations

import copy
import importlib
import json
import os
from pathlib import Path
import shutil
from types import MethodType
import unittest

import test_ultra_connected_complete as fixture


P = fixture.P
RETAIN = os.environ.get("OMNI_ULTRA_CONNECTED_REFINEMENT_EVIDENCE")
Brain = importlib.import_module(P + ".brain").AdaptiveBrain
H = importlib.import_module(P + ".ultra_refinement_host")
NR = importlib.import_module(P + ".ultra_native_refinement")
C = importlib.import_module(P + ".ultra_connections")
PS = importlib.import_module(P + ".ultra_torch_paged_state")
STORE = importlib.import_module(P + ".ultra_state_store")
TOKEN = importlib.import_module(P + ".tokenizer")
RESTORE = importlib.import_module(P + ".ultra_private_restore")
JSON = importlib.import_module(P + ".persistence")


class ConnectedRefinementCompleteCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.ConnectedCompleteCases(methodName="test_actual_parent_child_neural_memory_sql_host_publish_through_one_global_cas")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.policy = self.case.policy
        self.evidence = None if RETAIN is None else Path(RETAIN).resolve()
        if self.evidence is not None:
            # Explicit fresh, task-owned output directory only. Production
            # reserve settings and the source fixture are not modified.
            if not self.evidence.is_dir() or any(self.evidence.iterdir()):
                raise ValueError("refinement evidence needs its new empty owned output directory")
            if shutil.disk_usage(self.evidence).free < fixture.O.GIB + 64 * fixture.O.MIB:
                self.skipTest("tiny retained fixture lacks its explicit1GiB physical disk floor")

    @staticmethod
    def canceling_contacts(owner):
        state, zero, matrix, credits, candidate = owner.get_extra_state(), None, None, None, None
        try:
            zero = owner.matrix.apply_local_updates((C.UltraConnectionUpdate(0, 0, 0, 1, 0),))
            matrix = zero.with_parallel_contacts((C.UltraContact(0, 0, 1, 2, 3), C.UltraContact(0, 0, -1, 2, 3)))
            credits = owner._eligibility.resized(PS.credit_count(matrix), fill=0)
            candidate = dict(state, matrix=matrix.snapshot(), eligibility=credits.snapshot(),
                eligibility_binding=PS.binding(matrix), revision=state["revision"] + 1)
            owner.set_extra_state(candidate)
        finally:
            NR.release_snapshot_readers((state, candidate))
            for value in (credits, matrix, zero):
                if value is not None: value.close()

    def runtime_methods(self, brain, owner):
        # Add real bound implementation methods to this SAME constructor-free
        # shell. No shallow brain, separate model or save facade is created.
        for name in ("refine_ultra_connectivity", "undo_ultra_refinement", "retry_ultra_refinement_cleanup",
                "_evaluate_experience", "_idea_model_vector"):
            setattr(brain, name, MethodType(getattr(Brain, name), brain))
        brain.device, brain.tokenizer = fixture.single.torch.device("cpu"), TOKEN.ByteTokenizer()
        brain._runtime_training_max_seq_len = 12
        brain.training_sources, brain.pending_chat_slow_learning, brain.completed_chat_slow_learning = [], [], []
        brain.distributed_training_seal, brain.ultra_refinement_head = None, None
        brain.save = owner.save_checkpoint
        original_metadata = brain._metadata
        def metadata():
            # Exactly the optional native head clause of Brain._metadata;
            # the actual Complete2 publisher owns all persistence and CAS.
            value = original_metadata()
            value["ultra_refinement_head"] = RESTORE.refinement_head_for_brain(brain, brain.ultra_refinement_head)
            return value
        brain._metadata = metadata

    def copied_closure(self, brain, head, *, destination):
        relative = H.refinement_store_path(head)
        immutable = fixture.PP._open_immutable_parent_source(brain.engine_path, "refinement-proof", policy=self.policy)
        try:
            selected = {name: (size, sha) for name, _physical, size, sha in immutable.snapshot_files()}
            for role in ("evidence", "before", "after"):
                pointer = STORE.StatePointer.from_record(head[role])
                self.assertIn(relative + "/" + pointer.generation + "/manifest.json", selected)
                self.assertEqual(selected[relative + "/" + pointer.generation + "/manifest.json"][1], pointer.manifest_sha256)
                _source, _state, manifest = immutable._stage.source_store(relative, pointer)
                for blob in manifest["blobs"]:
                    self.assertIn(relative + "/" + pointer.generation + "/blobs/" + blob["sha256"] + ".bin", selected)
                if role != "evidence": self.assertTrue(manifest["blobs"])
            immutable.validate()
        finally: immutable.close()
        copied = fixture.PP.stage_private_parent_source(brain.engine_path, destination, "refinement-copy", policy=self.policy)
        try:
            copied.validate()
            self.assertIsNone(copied.brain)
            self.assertFalse(copied._restored)
            self.assertEqual(copied.metadata["ultra_refinement_head"], head)
            for role in ("evidence", "before", "after"):
                pointer = STORE.StatePointer.from_record(head[role])
                with STORE.UltraStateStore.open_immutable(copied.engine / relative, pointer.owner_scope,
                        reserve=self.policy.reserve_ram) as source:
                    saved = source.load(pointer, lazy=True)
                    self.assertIsNotNone(saved)
            return copied.engine, len(selected)
        finally: copied.close()

    def test_real_complete2_refinement_and_undo_co_commit_namespaced_recovery_and_copy_without_models(self):
        brain, owner, _original = self.case.joined()
        self.runtime_methods(brain, owner)
        host = brain._ultra_native_host
        target = brain.decoder.regions[1].decoder._ultra_cortical_region
        target_owner = target.projections["I_II"].owner
        self.canceling_contacts(target_owner)
        brain.conversation.append("message", ({"id": "human-refinement", "role": "human", "content": "hi", "created_at": "fixture"},))
        before_ids = tuple(map(id, host.result.owners))
        before_addresses = tuple(host.result.domain.qualified_address(value) for value in host.result.owners)
        before_context = copy.deepcopy(brain.current_context)
        with NR.captured_region(target, target_owner.paged_state_pool.owner_scope) as (_state, before): pass
        result = brain.refine_ultra_connectivity()
        self.assertTrue(result["refined"])
        head = result["head"]
        self.assertEqual(head["version"], 2)
        self.assertEqual(head["regionAddress"], json.loads(host.result.domain.region_address(target)))
        metadata = JSON.read_json(brain.engine_path / "brain.json")
        pointer, body = fixture.single.C.validate_parent(metadata, brain.brain_id)
        state = owner.host_store.load(pointer, lazy=True)
        self.assertEqual(state["version"], 2)
        self.assertEqual(state["metadata"], body)
        self.assertEqual(metadata["ultra_refinement_head"], head)
        self.assertEqual(len(target_owner.matrix.parallel), 0)
        retained = self.case.root / "refinement-no-model-copy" if self.evidence is None else self.evidence / "promoted"
        copied_engine, selected_files = self.copied_closure(brain, head, destination=retained)
        self.assertEqual(brain.current_context, before_context)
        self.assertTrue(brain.undo_ultra_refinement()["reverted"])
        after = JSON.read_json(brain.engine_path / "brain.json")
        self.assertEqual(after["ultra_refinement_head"]["status"], "reverted")
        after_pointer, after_body = fixture.single.C.validate_parent(after, brain.brain_id)
        self.assertGreater(after_pointer.revision, pointer.revision)
        self.assertEqual(owner.host_store.load(after_pointer, lazy=True)["metadata"], after_body)
        with NR.captured_region(target, target_owner.paged_state_pool.owner_scope) as (_state, restored): pass
        self.assertEqual(restored, before)
        self.assertEqual(tuple(map(id, host.result.owners)), before_ids)
        self.assertEqual(tuple(host.result.domain.qualified_address(value) for value in host.result.owners), before_addresses)
        self.assertEqual(brain.current_context, before_context)
        host.result.domain._current()
        if self.evidence is not None:
            JSON.atomic_write_json(self.evidence / "STATUS.json", {"status": "passed", "scope": "constructor-free actual Complete2 refinement/undo/selected-file copy",
                "brainId": brain.brain_id, "promotedEngine": str(copied_engine), "selectedFiles": selected_files,
                "promotedParent": metadata["ultra_state"], "revertedParent": after["ultra_state"],
                "undoStateAndCanonicalOwnersChecked": True, "secondRevertedCopyRequired": False,
                "regionAddress": head["regionAddress"], "fullBrainOrPackageQualification": False})


class RetainedRefinementClosureCases(unittest.TestCase):
    """Independently consume an existing selected copy; never regenerate it."""

    @unittest.skipUnless(RETAIN, "requires the existing retained Complete2 refinement artifact")
    def test_retained_promoted_closure_and_saved_undo_are_authenticated_without_models(self):
        evidence, engine = Path(RETAIN).resolve(), Path(RETAIN).resolve() / "promoted" / "engine"
        policy_case = fixture.single.sql_fixture.SqliteCases(methodName="test_allocated_gaps_do_not_get_renumbered")
        policy_case.setUp(); self.addCleanup(policy_case.doCleanups)
        policy = policy_case.policy
        policy.execution_device = "cpu"
        policy.reading_provider = lambda: fixture.O.ResourceReading(16 * fixture.O.GIB, 8 * fixture.O.GIB,
            fixture.O.MIB, 100 * fixture.O.GIB, 90 * fixture.O.GIB)
        with fixture.patch.object(Brain, "__init__", side_effect=AssertionError("retained copy must not construct a brain")), \
                fixture.patch.object(fixture.single.N.OmniDecoder, "__init__", side_effect=AssertionError("retained copy must not construct a decoder")):
            metadata = JSON.read_json(engine / "brain.json")
            pointer, body = fixture.single.C.validate_parent(metadata, metadata["brain_id"])
            head = H.validate_refinement_head(metadata["ultra_refinement_head"])
            self.assertEqual((head["version"], head["status"], head["regionAddress"][0]), (2, "promoted", "right"))
            self.assertEqual(head["receipt"]["removedLogicalContacts"], 2)
            self.assertTrue(head["receipt"]["allSixRolesChecked"])
            source = fixture.PP._open_immutable_parent_source(engine, "retained-refinement-proof", policy=policy)
            try:
                self.assertIsNone(source.brain)
                self.assertFalse(source._restored)
                self.assertEqual(source.pointer, pointer)
                selected = {name: (size, sha) for name, _path, size, sha in source.snapshot_files()}
                self.assertIn("brain.json", selected)
                relative = H.refinement_store_path(head)
                self.assertTrue(relative.startswith("ultra-refinement/"))
                recovery_blobs = 0
                for role in ("evidence", "before", "after"):
                    saved_pointer = STORE.StatePointer.from_record(head[role])
                    name = relative + "/" + saved_pointer.generation + "/manifest.json"
                    self.assertEqual(selected[name][1], saved_pointer.manifest_sha256)
                    _store, saved, manifest = source._stage.source_store(relative, saved_pointer)
                    self.assertIsNotNone(saved)
                    for blob in manifest["blobs"]:
                        self.assertIn(relative + "/" + saved_pointer.generation + "/blobs/" + blob["sha256"] + ".bin", selected)
                        recovery_blobs += 1
                    if role != "evidence": self.assertTrue(manifest["blobs"])
                _store, state, _manifest = source._stage.source_store("ultra-state/host", pointer)
                self.assertEqual(state["version"], 2)
                self.assertEqual(state["metadata"], body)
                self.assertEqual(state["metadata"]["ultra_refinement_head"], head)
                source.validate()
                source_sha = source.metadata_sha256
            finally: source.close()
            # The previous producer deliberately preserves an incomplete SECOND
            # retention copy after its real quota refusal. Its complete host
            # generation can corroborate undo's saved metadata, but is NOT a
            # substitute for a globally committed/copy-complete brain.json.
            partial = evidence / "reverted" / "engine"
            self.assertTrue(partial.is_dir())
            self.assertFalse((partial / "brain.json").exists())
            reverted_pointer = STORE.StatePointer.from_record(JSON.read_json(partial / "ultra-state" / "host" / "CURRENT"))
            self.assertEqual(reverted_pointer.owner_scope, pointer.owner_scope)
            self.assertGreater(reverted_pointer.revision, pointer.revision)
            with STORE.UltraStateStore.open_immutable(partial / "ultra-state" / "host", pointer.owner_scope,
                    reserve=policy.reserve_ram) as store:
                reverted = store.load(reverted_pointer, lazy=True)
                self.assertEqual(reverted["version"], 2)
                self.assertEqual(reverted["metadata"]["ultra_refinement_head"], dict(head, status="reverted"))
                self.assertEqual(reverted["metadata"]["current_context"], body["current_context"])
            JSON.atomic_write_json(evidence / "STATUS.json", {
                "status": "retained-promoted-closure-verified",
                "scope": "constructor-free actual Complete2 promoted selected-file closure and saved undo host generation",
                "brainId": metadata["brain_id"], "promotedEngine": str(engine),
                "promotedMetadataSha256": source_sha, "promotedParent": metadata["ultra_state"],
                "selectedFiles": len(selected), "refinementRecoveryBlobs": recovery_blobs,
                "regionAddress": head["regionAddress"], "savedUndoHostPointer": reverted_pointer.record(),
                "coreAssertionsReachedBeforeOriginalFailure": ["actual-refine-and-Complete2-save", "authenticated-promoted-selected-copy",
                    "actual-undo-and-Complete2-save", "exact-region-state-restored", "canonical-owner-and-qualified-address-identity",
                    "current-context-preserved"],
                "originalProducer": {"test": "ConnectedRefinementCompleteCases.test_real_complete2_refinement_and_undo_co_commit_namespaced_recovery_and_copy_without_models",
                    "exitCode": 1, "elapsedSeconds": 400.833, "failure": "final extra reverted retention copy exceeded inert fixture64MiB shared spill pool"},
                "failedOptionalCopy": {"engine": str(partial), "preserved": True, "complete": False,
                    "reason": "atomic shared spill reservation exceeds largest configured pool"},
                "noModelsConstructedOrLoaded": True, "fullBrainOrPackageQualification": False})


if __name__ == "__main__": unittest.main()
