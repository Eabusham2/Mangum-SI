"""Evidence-qualified constructor-free ACTUAL Save wrapper-body/FILE controls.

Six controls passed in the frozen CURRENT 40acef31 fixture cut; evidence is
omni-save-body-controls.lYTTfC/save-body-controls-result.json. This header-only
qualification is not a rerun or broader integration/model-readiness claim.

Calls canonical AdaptiveBrain.save.__wrapped__ on a metadata-only object;
never constructs/subclasses AdaptiveBrain, a model, Source, connected graph,
decoder or sampler. The actual outer-learning decorator and full neural
_save_checkpoint_impl are EXCLUDED: a declared metadata-only delegate stages
JSON convenience pointers and uses the real admitted atomic FILE publisher.
These controls cannot qualify Basic reconciliation, neural saving or credit.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
import os
import sys
import types
import unittest
from unittest.mock import patch

import test_root_metadata_publication as file_controls
from omni_core.brain import AdaptiveBrain
from omni_core import basic_learning as B
from omni_core import outer_learning_pipeline as L
from omni_core import persistence as P
from omni_core import root_metadata_publication as M


SAVE_BODY = AdaptiveBrain.save.__wrapped__
MARK_CODE = next(value for value in SAVE_BODY.__code__.co_consts
    if isinstance(value, types.CodeType) and value.co_name == "mark_committed")
ROLLBACK_CODE = next(value for value in SAVE_BODY.__code__.co_consts
    if isinstance(value, types.CodeType) and value.co_name == "restore_previous")


@contextmanager
def actual_calls(root):
    """Read-only canonical-frame counts; no function/guard replacement."""
    counts = {"mark": 0, "basicReconcile": 0, "noteTelemetry": 0, "attempts": []}
    previous = sys.getprofile()
    def profile(frame, event, arg):
        if event == "call":
            if frame.f_code is MARK_CODE and frame.f_locals.get("self") is root: counts["mark"] += 1
            elif frame.f_code is B.reconcile_basic_publication.__code__ and frame.f_locals.get("brain") is root:
                counts["basicReconcile"] += 1
            elif frame.f_code is L.note_learning_commit.__code__ and frame.f_locals.get("brain") is root:
                counts["noteTelemetry"] += 1
        elif event == "return" and frame.f_code is SAVE_BODY.__code__ and frame.f_locals.get("self") is root:
            attempt = frame.f_locals.get("metadata_attempt")
            if attempt is not None: counts["attempts"].append(attempt)
        if previous is not None: previous(frame, event, arg)
    sys.setprofile(profile)
    try: yield counts
    finally: sys.setprofile(previous)


class Cases(unittest.TestCase):
    # Fixture lifecycle reuse ONLY. This class does NOT inherit the ten old
    # controls, and importing that module does not rerun any of its test cases.
    sample = file_controls.Cases.sample
    tearDown = file_controls.Cases.tearDown
    _partial_setup_cleanup = file_controls.Cases._partial_setup_cleanup
    _recorded_success = file_controls.Cases._recorded_success

    def setUp(self):
        file_controls.Cases.setUp(self)
        self.assertIsNone(L._PIPELINE.get())
        self.assertIsNot(type(self.root), AdaptiveBrain)
        self.root.config = types.SimpleNamespace(hardware_tier="personal")
        self.root.memory = types.SimpleNamespace(persistence_manifest={"syntheticSubstrate": "old"})
        self.root.mutable_state_manifest = {"syntheticMutable": "old"}
        self.root._connected_regions = None
        self.root._connected_graph_states = {"syntheticGraphPointer": "old"}
        self.root._connected_recovery_required = False
        self.root._distributed_seal_stage_previous = None
        self.root._save_checkpoint_impl = self._metadata_delegate
        self.stage, self.delegate_error = "new", None
        self.delegated_marks = []
        self.before = self.pointers()

    def pointers(self):
        return copy.deepcopy({"substrate": self.root.memory.persistence_manifest,
            "mutable": self.root.mutable_state_manifest, "graph": self.root._connected_graph_states})

    def _metadata_delegate(self, *, reuse_substrate_generation=False, commit_callback=None):
        # Deliberately NOT the learned collector. No tensor/state store/graph
        # object is supplied or impersonated by these JSON pointer holders.
        self.assertFalse(reuse_substrate_generation)
        self.delegated_marks.append(commit_callback)
        self.root.memory.persistence_manifest = {"syntheticSubstrate": self.stage}
        self.root.mutable_state_manifest = {"syntheticMutable": self.stage}
        self.root._connected_graph_states = {"syntheticGraphPointer": self.stage}
        if self.delegate_error is not None: raise self.delegate_error
        metadata = {"brain_id": self.root.brain_id, "syntheticMetadataOnly": True,
            "substrate": self.root.memory.persistence_manifest, "mutable_state": self.root.mutable_state_manifest,
            "graphPointer": self.root._connected_graph_states}
        self.policy.require_disk(131072, "constructor-free metadata-only save delegate")
        with M.ordinary_root_metadata_publication(self.root, metadata, committed=commit_callback):
            P.atomic_write_json(self.engine / "brain.json", metadata)

    def staged(self):
        self.assertEqual(self.pointers(), {"substrate": {"syntheticSubstrate": self.stage},
            "mutable": {"syntheticMutable": self.stage}, "graph": {"syntheticGraphPointer": self.stage}})

    def test_actual_save_body_prepoint_failure_restores_only_json_convenience_pointers(self):
        self.delegate_error = OSError("injected metadata delegate failure before publisher")
        with actual_calls(self.root) as calls:
            with M.observe_root_metadata_publication(self.root, lambda proof: self.fail("no real selection")) as observed:
                with self.assertRaisesRegex(OSError, "before publisher"): SAVE_BODY(self.root)
                self.assertEqual(observed.fate(), "not-attempted")
                self.assertIsNone(observed.proof())
        self.assertEqual(self.pointers(), self.before)
        self.assertEqual(P.read_json(self.engine / "brain.json"), self.old)
        self.assertEqual((calls["mark"], calls["basicReconcile"], calls["noteTelemetry"]), (0, 0, 0))
        self.assertIsNone(M.root_metadata_publication_fate(calls["attempts"][0]))

    def test_actual_save_body_selected_rename_return_loss_never_restores_staged_pointers(self):
        actual, notifications = os.replace, []
        def lost(*args, **kwargs):
            actual(*args, **kwargs)
            raise OSError("injected actual rename RETURN ACK loss")
        with actual_calls(self.root) as calls:
            with M.observe_root_metadata_publication(self.root, lambda proof: notifications.append(proof.canonical_sha256)) as observed:
                with patch.object(os, "replace", lost):
                    with self.assertRaisesRegex(OSError, "rename RETURN ACK"): SAVE_BODY(self.root)
                self.assertEqual(observed.fate(), "selected")
                self.assertTrue(observed.acknowledged)
        self.staged()
        self.assertEqual(len(notifications), 1)
        self.assertEqual((calls["mark"], calls["basicReconcile"], calls["noteTelemetry"]), (1, 1, 1))

    def test_actual_save_body_selected_observer_retry_never_replays_acknowledged_mark_tails(self):
        receipts, notifications = [], []
        def consume(proof):
            notifications.append(1)
            if not receipts:
                receipts.append({"actualFileSha": proof.canonical_sha256})
                raise OSError("injected consumer receipt RETURN ACK loss")
            self.assertEqual(receipts[0]["actualFileSha"], proof.canonical_sha256)
        with actual_calls(self.root) as calls:
            with M.observe_root_metadata_publication(self.root, consume) as observed:
                with self.assertRaisesRegex(OSError, "receipt RETURN ACK"): SAVE_BODY(self.root)
            self.staged()
            self.assertFalse(observed.acknowledged)
            initial = calls["mark"], calls["basicReconcile"], calls["noteTelemetry"]
            self.assertEqual(initial, (1, 1, 1))
            observed.retry_notification()
            self.assertTrue(observed.acknowledged)
            self.assertEqual((calls["mark"], calls["basicReconcile"], calls["noteTelemetry"]), initial)
        self.staged()
        self.assertEqual((len(receipts), len(notifications)), (1, 2))

    def _unknown(self, selected):
        actual_replace, actual_stat, attempted = os.replace, M.RootMetadataPublication._stat, False
        def no_ack(*args, **kwargs):
            nonlocal attempted
            if selected: actual_replace(*args, **kwargs)
            attempted = True
            raise OSError("injected unresolved metadata replacement")
        def unreadable(proof, name):
            if attempted and name == "brain.json": raise OSError("actual selected name temporarily unreadable")
            return actual_stat(proof, name)
        with patch.object(os, "replace", no_ack), patch.object(M.RootMetadataPublication, "_stat", unreadable):
            with self.assertRaises(M.RootMetadataPublicationUncertain): SAVE_BODY(self.root)

    def test_actual_save_body_unknown_old_retains_then_runs_its_original_pointer_rollback(self):
        with actual_calls(self.root) as calls:
            with M.observe_root_metadata_publication(self.root, lambda proof: self.fail("old file cannot notify")) as observed:
                self._unknown(selected=False)
            self.staged()  # Unknown is NOT permission to restore the old pointers.
            self.assertEqual(observed.fate(), "unknown")
            self.assertFalse(observed.proof().closed)
            self.assertEqual(observed.resolve_fate(), "old")
            M.resolve_root_metadata_publications(self.root)
            self.assertEqual((calls["mark"], calls["basicReconcile"], calls["noteTelemetry"]), (0, 0, 0))
        self.assertEqual(self.pointers(), self.before)
        self.assertEqual(P.read_json(self.engine / "brain.json"), self.old)

    def test_actual_save_body_unknown_selected_reconciles_observer_without_fabricated_mark_telemetry(self):
        notifications = []
        with actual_calls(self.root) as calls:
            with M.observe_root_metadata_publication(self.root, lambda proof: notifications.append(proof.canonical_sha256)) as observed:
                self._unknown(selected=True)
            self.staged()
            self.assertEqual(observed.fate(), "unknown")
            self.assertEqual((calls["mark"], calls["basicReconcile"], calls["noteTelemetry"]), (0, 0, 0))
            self.assertEqual(observed.resolve_fate(), "selected")
            M.resolve_root_metadata_publications(self.root)
            self.assertTrue(observed.acknowledged)
            self.assertEqual(len(notifications), 1)
            self.assertEqual((calls["mark"], calls["basicReconcile"], calls["noteTelemetry"]), (0, 0, 0))
        # Explicit open boundary: this FILE-only resolver is NOT an actual
        # Basic outer-owner reconciliation or old learning-pipeline replay.
        self.assertIsNone(B.basic_domain_for_brain(self.root))
        self.staged()

    def test_actual_save_body_fresh_attempt_refuses_a_prior_selected_proof(self):
        with actual_calls(self.root) as calls:
            with M.observe_root_metadata_publication(self.root, lambda proof: None) as old:
                SAVE_BODY(self.root)
            committed = self.pointers()
            self.assertEqual(old.fate(), "selected")
            self.stage, self.delegate_error = "unpublished-second", OSError("new attempt failed before publisher")
            with M.observe_root_metadata_publication(self.root, lambda proof: self.fail("no second publisher")) as new:
                with self.assertRaisesRegex(OSError, "before publisher"): SAVE_BODY(self.root)
                self.assertEqual(new.fate(), "not-attempted")
                self.assertIsNone(new.proof())
        self.assertEqual(self.pointers(), committed)
        self.assertEqual(len(calls["attempts"]), 2)
        self.assertIsNot(calls["attempts"][0], calls["attempts"][1])
        self.assertIsNotNone(M.root_metadata_publication_fate(calls["attempts"][0]))
        self.assertIsNone(M.root_metadata_publication_fate(calls["attempts"][1]))

    def test_known_old_retirement_acks_only_original_pointer_rollback_before_file_cleanup(self):
        """Qualified FILE/RCC regression; prior six stay parked (one-case run)."""
        notifications = []
        with actual_calls(self.root) as calls:
            with M.observe_root_metadata_publication(self.root, lambda proof: notifications.append(proof)) as observed:
                self._unknown(selected=False)
            proof = observed.proof()
            self.assertEqual(observed.fate(), "unknown")
            with self.assertRaises(M.RootMetadataPublicationUncertain): observed.retire_old()
            self.assertEqual(observed.resolve_fate(), "old")
            original = proof.rollback
            self.assertIsNotNone(original)
            self.staged()
            with self.assertRaises(M.RootMetadataOldRollbackPending): proof.release()
            self.assertFalse(proof.closed)
            self.staged()
            previous = sys.getprofile()
            def lost_return(frame, event, _arg):
                if event == "return" and frame.f_code is ROLLBACK_CODE and frame.f_locals.get("self") is self.root:
                    sys.setprofile(previous)
                    raise OSError("injected original pointer rollback RETURN ACK loss")
                if previous is not None: previous(frame, event, _arg)
            sys.setprofile(lost_return)
            try:
                with self.assertRaisesRegex(OSError, "rollback RETURN ACK"): observed.retire_old()
            finally: sys.setprofile(previous)
            self.assertEqual(self.pointers(), self.before)
            self.assertIs(proof.rollback, original)
            self.assertFalse(proof.closed)
            self.assertIs(observed.retire_old(), proof)
            self.assertTrue(proof.closed)
            self.assertIsNone(proof.rollback)
            self.assertIs(observed.retire_old(), proof)  # Exact private closed-OLD cleanup receipt.
            self.assertEqual((calls["mark"], calls["basicReconcile"], calls["noteTelemetry"]), (0, 0, 0))
        self.assertEqual(notifications, [])
        self.assertEqual(self.pointers(), self.before)
        self.assertEqual(P.read_json(self.engine / "brain.json"), self.old)


if __name__ == "__main__": unittest.main()
