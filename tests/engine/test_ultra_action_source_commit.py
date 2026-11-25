"""Actual ingest/source cursor with tiny native outcome operators, no brain ctor.

Raw-text/episodic learning and durable brain-file writing are inert boundaries
here. The real parser, imported ingest/result methods, completion identity,
native all-six outcome update and cursor/publication ordering execute.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest

from . import test_ultra_action_outcome as F


class NativeOutcomeSourceCases(unittest.TestCase):
    setUp = F.NativeOutcomeCases.setUp
    cleanup = F.NativeOutcomeCases.cleanup
    host = F.NativeOutcomeCases.host
    source = F.NativeOutcomeCases.source
    selected = F.NativeOutcomeCases.selected
    evidence = F.NativeOutcomeCases.evidence
    revisions = staticmethod(F.NativeOutcomeCases.revisions)

    def brain(self, checkpoint_records):
        brain = F.NativeOutcomeCases.brain(self)
        brain.ingestion_checkpoints, brain.completed_ingestions, brain.training_sources = {}, [], []
        brain._ingestion_checkpoint_records = checkpoint_records
        brain.config.origin_kind = "fixture-only"
        brain.config.audio_samples, brain.config.video_frames = 8, 2
        brain._streaming_neural_storage_plan = lambda _bytes: {
            "detailedRecordAssemblies": False, "physicalBatchRecords": 1,
            "gradientAccumulation": 1, "trainingSequenceTokens": 4,
            "corpusRepresentation": "shared-semantic-field-and-local-synapses",
            "slowGradientMode": "streaming-microbatch-gradient-accumulation",
            "projectedDetailedBytes": 4096,
            "resourceStatus": {"diskPressure": False},
        }
        # This fixture's empty native memory is already same-pool paged. Do
        # not construct/migrate a complete brain merely to test source ordering.
        brain._ensure_paged_ingestion_substrate = lambda _bytes: None
        brain._experience_chunks = lambda _text: []
        brain._reading_chunk_importances = lambda _chunks: []
        brain._integrate_reading_record = lambda *_args, **_kwargs: None
        brain._can_retain_native_action_policy = lambda: False
        brain._clear_allocator_recovery_pause = lambda: None
        brain.events = SimpleNamespace(append=lambda *_args: None)
        brain.parameter_checksum = lambda: F.regional_fixture.training_fixture.F.ultra_native_checksum(tuple(brain._trainable_modules()))
        self.saves = []
        def save():
            # The actual imported method has already applied the native update
            # before either record cursor or final source is observable here.
            self.assertEqual(brain.counters["training_steps"], 1)
            self.saves.append((copy.deepcopy(brain.ingestion_checkpoints), copy.deepcopy(brain.training_sources)))
        brain.save = save
        return brain

    def exercise(self, checkpoint_records):
        brain = self.brain(checkpoint_records)
        evidence = self.evidence(brain, self.selected(brain))
        before = self.revisions(brain)
        result = brain.learn_action_result(evidence["evidence_id"], evidence["execution_id"], str(evidence["path"]),
            evidence["source_sha"], evidence["provenance"])
        self.assertTrue(result["committed"])
        self.assertNotEqual(self.revisions(brain), before)
        self.assertEqual(brain.counters["training_steps"], 1)
        self.assertEqual(len(brain.training_sources), 1)
        source = brain.training_sources[0]
        credit = source["ultraActionOutcome"]
        receipt = source["completionReceipt"]
        self.assertEqual(credit["transactionId"], receipt["transactionId"])
        self.assertEqual(credit["sourceIdentity"], receipt["sourceIdentity"])
        self.assertEqual(credit["contentSha256"], receipt["contentHash"])
        self.assertEqual(receipt["committedRecords"], 1)
        self.assertEqual(brain.ingestion_checkpoints, {})
        after = self.revisions(brain)
        brain.learn_action_result(evidence["evidence_id"], evidence["execution_id"], str(evidence["path"]),
            evidence["source_sha"], evidence["provenance"])
        self.assertEqual(self.revisions(brain), after)
        self.assertEqual(brain.counters["training_steps"], 1)
        return credit

    def test_short_source_gets_native_credit_before_final_completion_without_record_checkpoint(self):
        self.exercise(512)
        self.assertEqual(len(self.saves), 1)
        self.assertFalse(self.saves[0][0])
        self.assertIn("ultraActionOutcome", self.saves[0][1][0])

    def test_intermediate_cursor_and_final_source_share_one_native_credit(self):
        credit = self.exercise(1)
        self.assertEqual(len(self.saves), 2)
        checkpoint = next(iter(self.saves[0][0].values()))
        self.assertEqual(checkpoint["ultraOutcomeCredit"], credit)
        self.assertEqual(checkpoint["committedRecords"], 1)
        self.assertFalse(self.saves[1][0])


if __name__ == "__main__": unittest.main()
