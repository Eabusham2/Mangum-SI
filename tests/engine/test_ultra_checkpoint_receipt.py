"""Actual checkpoint method over tiny native owners; no model/brain constructor."""
import hashlib
import importlib
import json
import unittest
from unittest.mock import patch

import test_ultra_complete_state as fixture

B = importlib.import_module(fixture.PACKAGE + ".brain")
R = importlib.import_module(fixture.PACKAGE + ".ultra_checkpoint_receipt")


class SourceBoundaryCases(unittest.TestCase):
    def test_display_name_rebind_preserves_source_digest_but_other_config_drift_does_not(self):
        helper = importlib.import_module(fixture.PACKAGE + ".ultra_checkpoint_noop")
        source = {"config": {"name": "Original", "d_model": 2, "learning_rate": .003},
            "training_sources": [{"source": "user-authored", "sha256": "a" * 64}]}
        expected = helper.source_boundary_sha256(source)
        renamed = {**source, "config": {**source["config"], "name": "Copied name"}}
        self.assertEqual(helper.source_boundary_sha256(renamed), expected)
        for field, value in (("d_model", 4), ("learning_rate", .006)):
            changed = {**renamed, "config": {**renamed["config"], field: value}}
            self.assertNotEqual(helper.source_boundary_sha256(changed), expected)
        self.assertEqual(source["config"]["name"], "Original")


class NativeCheckpointCases(unittest.TestCase):
    setUp = fixture.CompleteStateCases.setUp
    source = fixture.CompleteStateCases.source
    metadata = fixture.CompleteStateCases.metadata

    def prepare_checkpoint(self):
        self.brain._ultra_complete_state_owner = self.owner
        self.brain.save = lambda: self.owner.save_checkpoint()
        self.brain.export_packed_ternary = lambda: self.fail("native checkpoint used legacy packed export")

    def test_actual_method_emits_native_parent_receipt_without_legacy_packed_files(self):
        self.prepare_checkpoint()
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor")), \
             patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor")):
            receipt = B.AdaptiveBrain.checkpoint(self.brain, "native-checkpoint-operation")
        raw = (self.engine / "brain.json").read_bytes(); metadata = json.loads(raw)
        self.assertEqual(receipt["formatVersion"], 2)
        self.assertEqual(receipt["metadataSha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(receipt["nativeState"]["completeParent"], metadata["ultra_state"])
        self.assertEqual(receipt["nativeState"]["neural"], metadata["mutable_state"]["pointer"])
        self.assertEqual(receipt["nativeState"]["memory"], metadata["substrate"]["persistence"]["pointer"])
        self.assertEqual(receipt["parameterChecksum"], self.owner.last_receipt["parameterChecksum"])
        self.assertFalse(receipt["snapshotCreated"]); self.assertFalse(receipt["reusedCommittedParent"])
        self.assertTrue(receipt["newGenerationCreated"])
        self.assertFalse((self.engine / "packed-ternary").exists()); self.assertFalse((self.engine / "snapshots").exists())
        for key in ("substrateContentSha256", "mutableStateContentSha256", "packedManifestSha256", "packedContentSha256"):
            self.assertNotIn(key, receipt)
        del self.brain._ultra_complete_state_owner
        with self.assertRaisesRegex(RuntimeError, "actual complete commit owner"):
            R.committed_checkpoint_receipt(self.brain, "native-checkpoint-operation", receipt["createdAt"])

    def test_actual_paused_cursor_refuses_unrelated_checkpoint_without_mutating_parent(self):
        # This existing actual tiny fixture publishes an empty frontier capsule
        # and tests recovery after CURRENT/active convenience pointers disappear.
        fixture.CompleteStateCases.test_actual_empty_frontier_capsule_co_commits_with_parent_and_recovers_without_active_pointer(self)
        self.prepare_checkpoint()
        before = (self.engine / "brain.json").read_bytes()
        timestamp = self.brain.updated_at
        with self.assertRaisesRegex(ValueError, "live private invocation activity"):
            B.AdaptiveBrain.checkpoint(self.brain, "paused-checkpoint-operation")
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)
        self.assertEqual(self.brain.updated_at, timestamp)
        self.assertFalse((self.engine / "packed-ternary").exists())

    def suspended(self, *, accepted=False):
        retained = fixture.CompleteStateCases.accepted_working(self) if accepted else None
        if retained is not None:
            self.addCleanup(retained.close)
        fixture.CompleteStateCases.test_actual_empty_frontier_capsule_co_commits_with_parent_and_recovers_without_active_pointer(self)
        self.prepare_checkpoint()
        # The saved capsule is authoritative after the worker retires its
        # in-process published cursor. This fixture has zero sampled tokens.
        retained_ids = set() if retained is None else set(retained.owned_activity_ids())
        for region in self.host.result.cortical_regions:
            for activity in tuple(region._native_activity_owners):
                if id(activity) not in retained_ids:
                    activity.close()
        return retained

    def test_paused_reuse_preserves_actual_accepted_working_readouts_and_refuses_their_drift(self):
        retained = self.suspended(accepted=True)
        before = (self.engine / "brain.json").read_bytes()
        activity = retained.activity
        receipt = B.AdaptiveBrain.checkpoint(self.brain, "accepted-paused-operation")
        self.assertTrue(receipt["reusedCommittedParent"])
        self.assertIs(retained.activity, activity)
        self.assertFalse(activity._closed)
        retained.revision += 1
        with self.assertRaisesRegex(ValueError, "changed.*acceptedWorking"):
            B.AdaptiveBrain.checkpoint(self.brain, "changed-accepted-operation")
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)

    def test_unchanged_resident_paused_parent_is_reused_without_generation_or_cursor_writes(self):
        self.suspended()
        before = (self.engine / "brain.json").read_bytes()
        currents = [(store.root / "CURRENT", (store.root / "CURRENT").read_bytes())
            for store in self.owner._stores]
        generations = [(store.root, sorted(path.name for path in store.root.iterdir()))
            for store in self.owner._stores]
        timestamp = self.brain.updated_at
        with patch.object(self.owner.host_store, "save", side_effect=AssertionError("new host generation")), \
                patch.object(self.owner.neural_store, "save", side_effect=AssertionError("new neural generation")), \
                patch.object(self.owner.memory_store, "save", side_effect=AssertionError("new memory generation")):
            receipt = B.AdaptiveBrain.checkpoint(self.brain, "unchanged-paused-operation")
        self.assertTrue(receipt["reusedCommittedParent"])
        self.assertFalse(receipt["newGenerationCreated"])
        self.assertTrue(receipt["committed"])
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)
        self.assertEqual(self.brain.updated_at, timestamp)
        for path, raw in currents:
            self.assertEqual(path.read_bytes(), raw)
        for root, names in generations:
            self.assertEqual(sorted(path.name for path in root.iterdir()), names)

    def test_paused_reuse_preserves_actual_router_geometry_and_refuses_journal_drift(self):
        geometry = importlib.import_module(fixture.PACKAGE + ".ultra_native_router_geometry")
        paging = importlib.import_module(fixture.PACKAGE + ".ultra_substrate_paging")
        paging.migrate_ultra_substrate_to_paged(self.brain.memory, self.root / "grown-router-memory",
            reserve_spill=self.host.resources.reserve_spill)
        domain = self.host.result.registry_domain
        with domain.quiescent_growth():
            geometry._grow_owned_router(self.brain.router,
                tuple(getattr(self.brain, name) for name in fixture.H.MODULE_NAMES), 1)
        self.suspended()
        before = (self.engine / "brain.json").read_bytes()
        self.assertIn("ultra_router_geometry", json.loads(before))
        receipt = B.AdaptiveBrain.checkpoint(self.brain, "grown-router-paused-operation")
        self.assertTrue(receipt["reusedCommittedParent"])
        record = domain._router_geometry_history[0]
        rng_after = record.rng_after
        try:
            record.__dict__["rng_after"] = bytes([rng_after[0] ^ 1]) + rng_after[1:]
            with self.assertRaisesRegex(ValueError, "router geometry"):
                B.AdaptiveBrain.checkpoint(self.brain, "changed-router-paused-operation")
        finally:
            record.__dict__["rng_after"] = rng_after
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)

    def test_paused_reuse_checks_live_capture_clock_without_final_snapshot_callbacks(self):
        clocks_module = importlib.import_module(fixture.PACKAGE + ".ultra_live_clock")
        temporal = importlib.import_module(fixture.PACKAGE + ".ultra_temporal")
        clocks = clocks_module.UltraLiveObservationClocks(self.brain.brain_id, resources=self.host.resources.hooks())
        self.addCleanup(clocks.close)
        self.brain._ultra_live_observation_clocks = clocks
        with clocks._phase():
            camera = clocks._session("camera")
            camera.admit(temporal.ObservationStamp("camera", 0, 100., 1.))
        self.brain._metadata = lambda: {**self.metadata(), "ultra_live_observation_clocks": clocks.checkpoint_metadata()}
        self.suspended()
        before = (self.engine / "brain.json").read_bytes()
        with patch.object(clocks, "snapshot", side_effect=AssertionError("unheld live-clock snapshot")):
            receipt = B.AdaptiveBrain.checkpoint(self.brain, "clock-paused-operation")
        self.assertTrue(receipt["reusedCommittedParent"])
        camera.advance_internal(.25)
        with self.assertRaisesRegex(ValueError, "live observation clock"):
            B.AdaptiveBrain.checkpoint(self.brain, "changed-clock-paused-operation")
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)

    def test_paused_live_host_or_sql_drift_refuses_without_rebinding_saved_cursor(self):
        self.suspended()
        before = (self.engine / "brain.json").read_bytes()
        self.brain.liquid_state.add_(.5)
        with self.assertRaisesRegex(ValueError, "changed"):
            B.AdaptiveBrain.checkpoint(self.brain, "changed-paused-operation")
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)
        self.brain.liquid_state.sub_(.5)
        self.brain.replay.append(fixture.torch.tensor([.1, .2, .3]))
        with self.assertRaisesRegex(ValueError, "changed"):
            B.AdaptiveBrain.checkpoint(self.brain, "changed-sql-operation")
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)

    def test_paused_credit_drift_is_not_mistaken_for_unchanged_learned_weights(self):
        self.suspended()
        before = (self.engine / "brain.json").read_bytes()
        projection = self.host.result.owners[0]
        old = projection._eligibility
        changed = old.candidate()
        changed[0] = old[0] + 1
        projection._eligibility = changed.commit()
        old.close()
        with self.assertRaisesRegex(ValueError, "changed.*neural"):
            B.AdaptiveBrain.checkpoint(self.brain, "changed-credit-operation")
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)

    def test_late_saved_child_blob_mutation_refuses_noop_acknowledgement(self):
        self.suspended()
        helper = importlib.import_module(fixture.PACKAGE + ".ultra_checkpoint_noop")
        before = (self.engine / "brain.json").read_bytes()
        parent = json.loads(before)
        np = fixture.C.component_pointer(parent["mutable_state"], fixture.C.NEURAL_COMPONENT)
        blob = next((self.owner.neural_store.root / np.generation / "blobs").iterdir())
        original, mutated = helper._same, []
        def compare(saved, current, chunk_bytes, path="state"):
            result = original(saved, current, chunk_bytes, path)
            if path == "neural" and not mutated:
                mutated.append(True)
                raw = blob.read_bytes()
                blob.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            return result
        with patch.object(helper, "_same", compare):
            with self.assertRaisesRegex(ValueError, "changed|digest"):
                B.AdaptiveBrain.checkpoint(self.brain, "changed-file-operation")
        self.assertEqual(mutated, [True])
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)

    def test_post_commit_acknowledgement_failure_keeps_true_fate_and_retryable_lease(self):
        self.prepare_checkpoint(); self.owner.save_checkpoint()
        before = (self.engine / "brain.json").read_bytes()
        reserve = self.owner.resources.reserve_ram
        class Lease:
            def __init__(self, source): self.source, self.failed = source, False
            def release(self):
                if not self.failed:
                    self.failed = True; raise RuntimeError("injected acknowledgement release failure")
                self.source.release()
        def fail(size, purpose):
            lease = reserve(size, purpose)
            return Lease(lease) if "whole-brain admitted JSON" in purpose else lease
        with patch.object(self.owner.resources, "reserve_ram", fail):
            with self.assertRaises(R.UltraCheckpointAcknowledgementError) as raised:
                R.committed_checkpoint_receipt(self.brain, "acknowledgement-op", "2026-10-28T00:00:00Z")
        self.assertTrue(raised.exception.committed)
        self.assertEqual(raised.exception.receipt["metadataSha256"], hashlib.sha256(before).hexdigest())
        self.assertIsNotNone(raised.exception.retirement_owner)
        raised.exception.retirement_owner.close()
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)


if __name__ == "__main__": unittest.main()
