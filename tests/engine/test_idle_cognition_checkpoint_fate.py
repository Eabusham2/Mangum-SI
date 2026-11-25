"""Exact issued cognition cap + save fate, not an autonomous cognition proof.

The pass counter/trace are an explicit inert boundary. No full brain/decoder
constructor or idle pass runs; native cases use the actual tiny six-root
forest/Store2 parent and Standard uses declared legacy pointer fixtures.
"""
from __future__ import annotations

from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from test_unbounded_generation import PACKAGE, brain_module
import test_ultra_complete_state as native


def issued_completion(brain, module, scopes):
    brain.counters["idle_cognition_cycles"] = 1
    brain.last_idle_cycle_at = brain.last_activity_decay = 12.5
    worker = types.SimpleNamespace(worker_role="neural", brains={brain.brain_id: brain},
        _active_request=("idle_cycle", "actual-idle-request"))
    request = scopes.enter_context(module.idle_request(worker, brain, "actual-idle-request"))
    module.offer_idle_steer(worker, {"format": "omni-idle-speech-steer", "version": 1, "brainId": brain.brain_id,
        "controlId": "a" * 32, "successorTurnId": "actual-successor", "inputSha256": "b" * 64,
        "target": {"kind": "active-request", "requestId": "actual-idle-request"}})
    completion = request.complete_cognition({"id": "c" * 32, "promptTokenCount": 0,
        "hiddenBehavioralPrompt": False, "fixtureOnly": True, "actualIdleCognitionClaimed": False})
    brain.__dict__[module.COGNITION_SLOT] = completion
    brain.__dict__["_completed_idle_handoffs"] = [completion.receipt]
    scopes.callback(lambda: setattr(completion, "active", False))
    return completion


class StandardCognitionCases(unittest.TestCase):
    def setUp(self):
        self.scopes = ExitStack(); self.addCleanup(self.scopes.close)
        root = Path(self.scopes.enter_context(tempfile.TemporaryDirectory(prefix="omni-standard-idle-fate-"))).resolve()
        self.I = importlib.import_module(PACKAGE + ".idle_steering")
        self.F = importlib.import_module(PACKAGE + ".standard_idle_checkpoint_fate")
        self.O = importlib.import_module(PACKAGE + ".offload")
        self.persistence = importlib.import_module(PACKAGE + ".persistence")
        self.policy = self.O.ResourcePolicy(root,
            reading_provider=lambda: self.O.ResourceReading(16 * self.O.GIB, 8 * self.O.GIB, self.O.MIB, 100 * self.O.GIB, 90 * self.O.GIB))
        self.brain = types.SimpleNamespace(brain_id="actual-brain", config=types.SimpleNamespace(hardware_tier="personal"),
            engine_path=root, resource_policy=self.policy, counters={},
            mutable_state_manifest={"fixture": "mutable"}, memory=types.SimpleNamespace(persistence_manifest={"fixture": "substrate"}))
        self.completion = issued_completion(self.brain, self.I, self.scopes)
        self.metadata = {"brain_id": self.brain.brain_id, "mutable_state": self.brain.mutable_state_manifest,
            "substrate": {"persistence": self.brain.memory.persistence_manifest}, **self.I.idle_cognition_metadata(self.brain)}
        self.path = root / "brain.json"
        self.persistence.atomic_write_json(self.path, {"old": True})
        self.scopes.callback(self.retire_fate)

    def retire_fate(self):
        value = self.brain.__dict__.get(self.F.SLOT)
        if value is not None:
            if value.state == "uncertain": value.state = "uncommitted"
            value.close()

    def lost_ack(self, path, metadata):
        self.persistence.atomic_write_json(path, metadata)
        raise OSError("lost cognition parent acknowledgement")

    def test_trace_only_completion_uses_real_atomic_candidate_without_inventing_a_speech_job(self):
        with self.assertRaisesRegex(OSError, "lost cognition") as failed:
            self.F.write_standard_idle_metadata(self.brain, self.metadata, write=self.lost_ack)
        self.assertTrue(failed.exception.committed)
        self.assertTrue(self.completion._global_committed)
        self.assertEqual(json.loads(self.path.read_text())["completed_idle_handoffs"], [self.completion.receipt])
        self.assertNotIn("jobId", self.completion.receipt)
        self.assertNotIn("idle_speech", self.metadata)
        self.assertFalse((self.brain.engine_path / "idle-speech").exists())

    def test_actual_brain_save_pointer_handler_recognizes_only_its_exact_cognition_commit(self):
        self.brain.mutable_state_manifest = {"old": "mutable"}
        self.brain.memory.persistence_manifest = {"old": "substrate"}
        def implementation(*, reuse_substrate_generation=False, commit_callback=None):
            self.brain.mutable_state_manifest = self.metadata["mutable_state"]
            self.brain.memory.persistence_manifest = self.metadata["substrate"]["persistence"]
            self.F.write_standard_idle_metadata(self.brain, self.metadata, write=self.lost_ack, commit_callback=commit_callback)
        self.brain._save_checkpoint_impl = implementation
        with self.assertRaisesRegex(OSError, "lost cognition"):
            brain_module.AdaptiveBrain.save.__wrapped__(self.brain)
        self.assertEqual(self.brain.mutable_state_manifest, self.metadata["mutable_state"])
        self.assertEqual(self.brain.memory.persistence_manifest, self.metadata["substrate"]["persistence"])
        self.assertTrue(self.completion._global_committed)

    def test_uncertain_cognition_ack_retains_actual_trace_identity_then_resolves_without_another_write(self):
        selected, reads = self.F.StandardIdleCheckpointFate.selected, []
        def unavailable(value):
            reads.append(1)
            if len(reads) > 1: raise OSError("selected file unavailable")
            return selected(value)
        with patch.object(self.F.StandardIdleCheckpointFate, "selected", unavailable):
            with self.assertRaises(self.F.StandardIdleCommitUncertain) as failed:
                self.F.write_standard_idle_metadata(self.brain, self.metadata, write=self.lost_ack)
        self.assertIsNone(failed.exception.committed)
        self.assertIsNone(failed.exception.job_id)
        self.assertEqual(failed.exception.trace_id, self.completion.trace_id)
        raw = self.path.read_bytes()
        self.assertEqual(self.F.resolve_standard_idle_fate(self.brain), {"committed": True, "resolved": True})
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertTrue(self.completion._global_committed)

    def test_counter_drift_or_serialized_completion_is_not_publication_authority(self):
        reserve, wrote = self.policy.reserve_ram, []
        def mutate(size, purpose):
            lease = reserve(size, purpose)
            if purpose.startswith("ordinary idle exact candidate"):
                self.brain.counters["idle_cognition_cycles"] += 1
            return lease
        with patch.object(self.policy, "reserve_ram", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "exact current pass"):
                self.F.write_standard_idle_metadata(self.brain, self.metadata, write=lambda *_: wrote.append(True))
        self.assertEqual(wrote, [])
        self.assertNotIn(self.F.SLOT, vars(self.brain))
        self.brain.__dict__[self.I.COGNITION_SLOT] = self.completion.receipt
        with self.assertRaisesRegex(ValueError, "foreign live source"):
            self.F.write_standard_idle_metadata(self.brain, self.metadata, write=lambda *_: wrote.append(True))
        self.assertEqual(wrote, [])


class NativeCognitionCases(unittest.TestCase):
    def setUp(self):
        self.case = native.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.scopes = ExitStack(); self.addCleanup(self.scopes.close)
        self.I = importlib.import_module(native.PACKAGE + ".idle_steering")
        self.pending = importlib.import_module(native.PACKAGE + ".ultra_complete_pending")
        self.brain, self.owner = self.case.brain, self.case.owner
        self.completion = issued_completion(self.brain, self.I, self.scopes)
        self.completion._root_commit_owner = self.owner
        self.brain._metadata = lambda: {**self.case.metadata(), **self.I.idle_cognition_metadata(self.brain)}

    def test_actual_six_root_parent_commits_trace_completion_and_restores_only_receipt_not_permission(self):
        Brain = importlib.import_module(native.PACKAGE + ".brain").AdaptiveBrain
        with patch.object(Brain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(native.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read forbidden")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG write forbidden")):
            self.owner.save_checkpoint()
        metadata = json.loads((self.case.engine / "brain.json").read_text())
        pointer, body = native.C.validate_parent(metadata, self.brain.brain_id)
        actual = self.owner.host_store.load(pointer, lazy=True)
        self.assertTrue(self.completion._global_committed)
        self.assertEqual(body["completed_idle_handoffs"], [self.completion.receipt])
        self.assertEqual(actual["metadata"]["completed_idle_handoffs"], [self.completion.receipt])
        self.assertNotIn("ultra_idle_speech", metadata)
        self.assertNotIn("ultra_execution", metadata)
        self.assertEqual(self.brain.messages, [])
        restored = types.SimpleNamespace(brain_id=self.brain.brain_id, config=self.brain.config)
        self.pending.adopt_idle_metadata(restored, body)
        self.assertEqual(restored._completed_idle_handoffs, [self.completion.receipt])
        self.assertNotIn(self.I.COGNITION_SLOT, vars(restored))
        self.assertIsNone(self.pending.idle_completion_source(restored))


if __name__ == "__main__": unittest.main()
