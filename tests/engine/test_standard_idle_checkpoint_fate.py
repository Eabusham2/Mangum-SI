"""Real Standard idle capability + bounded JSON-fate proof, no full model.

Mutable/substrate bindings are declared legacy protocol fixtures, not a
learned-parent roundtrip. These cases exercise the real atomic JSON helper,
actual idle cursor/file capability and the unbound Brain.save pointer handler.
"""
from __future__ import annotations

import importlib
import json
import os
import types
import unittest
from unittest.mock import patch

import test_idle_speech_publication as capsule
import test_idle_speech_lifecycle as lifecycle
from test_unbounded_generation import PACKAGE, brain_module

fate = importlib.import_module(PACKAGE + ".standard_idle_checkpoint_fate")
persist = importlib.import_module(PACKAGE + ".persistence")
idle = capsule.idle


class Cases(unittest.TestCase):
    retire_history = staticmethod(capsule.IdleSpeechPublicationTests.retire_history)
    drop_cursor = capsule.IdleSpeechPublicationTests.drop_cursor
    publication = capsule.IdleSpeechPublicationTests.publication

    def setUp(self):
        capsule.IdleSpeechPublicationTests.setUp(self)
        self.brain.mutable_state_manifest = self.binding["mutableState"]
        self.brain.memory = types.SimpleNamespace(persistence_manifest=self.binding["substrate"])
        self.old = {"brain_id": self.brain.brain_id, "old": True}
        self.path = self.brain.engine_path / "brain.json"
        persist.atomic_write_json(self.path, self.old)
        self.pub = self.publication()
        self.brain.__dict__[idle.STANDARD_SLOT] = self.pub
        record = self.pub.bound_record(self.brain, self.binding)
        self.metadata = {"brain_id": self.brain.brain_id, "mutable_state": self.binding["mutableState"],
            "substrate": {"persistence": self.binding["substrate"]}, "idle_speech": record,
            "name": "real unique idle job \U00010400"}
        self.scope.callback(self.retire_fate)

    def retire_fate(self):
        value = self.brain.__dict__.get(fate.SLOT)
        if value is not None:
            if value.state == "uncertain":
                # Test-owned ambiguous attempt only; no application path
                # discards or overwrites its authoritative selection.
                value.state = "uncommitted"
            value.close()

    @staticmethod
    def lost_ack(path, metadata):
        persist.atomic_write_json(path, metadata)
        raise OSError("lost atomic replacement acknowledgement")

    def test_actual_replace_then_lost_ack_marks_only_its_exact_candidate_committed(self):
        callbacks = []
        before = self.ledger.status()["ramEscrowBytes"]
        with self.assertRaisesRegex(OSError, "lost atomic replacement") as failed:
            fate.write_standard_idle_metadata(self.brain, self.metadata,
                write=self.lost_ack, commit_callback=lambda: callbacks.append("committed"))
        self.assertTrue(failed.exception.committed)
        self.assertTrue(self.pub._global_committed)
        self.assertEqual(callbacks, ["committed"])
        self.assertEqual(json.loads(self.path.read_text()), self.metadata)
        self.assertIs(self.brain._idle_speech_manifest, self.pub.record)
        self.assertNotIn(fate.SLOT, vars(self.brain))
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], before)

    def test_failure_before_replace_keeps_the_exact_old_selection_uncommitted(self):
        original = self.path.read_bytes()
        with self.assertRaisesRegex(OSError, "before replace") as failed:
            fate.write_standard_idle_metadata(self.brain, self.metadata,
                write=lambda *_: (_ for _ in ()).throw(OSError("before replace")))
        self.assertFalse(failed.exception.committed)
        self.assertFalse(self.pub._global_committed)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertNotIn(fate.SLOT, vars(self.brain))

    def test_unknown_read_retains_exact_source_then_resolves_saved_candidate_without_rewriting(self):
        selected = fate.StandardIdleCheckpointFate.selected
        calls = []
        def once(value):
            calls.append(1)
            if len(calls) > 1: raise OSError("selected metadata temporarily unavailable")
            return selected(value)
        with patch.object(fate.StandardIdleCheckpointFate, "selected", once):
            with self.assertRaises(fate.StandardIdleCommitUncertain) as failed:
                fate.write_standard_idle_metadata(self.brain, self.metadata, write=self.lost_ack)
        self.assertIsNone(failed.exception.committed)
        self.assertTrue(fate.standard_idle_fate_requires_retention(self.brain, self.pub))
        witness = self.brain.__dict__[fate.SLOT]
        self.assertIs(failed.exception.retirement_owner, witness)
        self.assertIs(witness.owner, self.pub)
        self.assertFalse(self.pub._global_committed)
        raw = self.path.read_bytes()
        self.assertEqual(fate.resolve_standard_idle_fate(self.brain), {"committed": True, "resolved": True})
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertTrue(self.pub._global_committed)
        self.assertNotIn(fate.SLOT, vars(self.brain))

    def test_unbound_brain_save_retains_staged_pointers_until_unknown_old_selection_resolves(self):
        previous_substrate, previous_mutable = {"previous": "substrate"}, {"previous": "mutable"}
        self.brain.memory.persistence_manifest = previous_substrate
        self.brain.mutable_state_manifest = previous_mutable
        selected, writes = fate.StandardIdleCheckpointFate.selected, []
        def implementation(*, reuse_substrate_generation=False, commit_callback=None):
            self.brain.memory.persistence_manifest = self.binding["substrate"]
            self.brain.mutable_state_manifest = self.binding["mutableState"]
            def fail_write(*_):
                writes.append(1)
                raise OSError("write never replaced")
            fate.write_standard_idle_metadata(self.brain, self.metadata, write=fail_write, commit_callback=commit_callback)
        self.brain._save_checkpoint_impl = implementation
        reads = []
        def unavailable(value):
            reads.append(1)
            if len(reads) > 1: raise OSError("unknown selected file")
            return selected(value)
        with patch.object(fate.StandardIdleCheckpointFate, "selected", unavailable):
            with self.assertRaises(fate.StandardIdleCommitUncertain):
                brain_module.AdaptiveBrain.save.__wrapped__(self.brain)
        self.assertEqual(writes, [1])
        self.assertEqual(self.brain.memory.persistence_manifest, self.binding["substrate"])
        self.assertEqual(self.brain.mutable_state_manifest, self.binding["mutableState"])
        self.assertTrue(fate.standard_idle_fate_requires_retention(self.brain))
        self.assertEqual(fate.resolve_standard_idle_fate(self.brain), {"committed": False, "resolved": True})
        self.assertEqual(self.brain.memory.persistence_manifest, previous_substrate)
        self.assertEqual(self.brain.mutable_state_manifest, previous_mutable)
        self.assertFalse(self.pub._global_committed)
        self.assertEqual(json.loads(self.path.read_text()), self.old)

    def test_unbound_brain_save_does_not_restore_previous_pointers_after_real_replace_lost_ack(self):
        self.brain.memory.persistence_manifest, self.brain.mutable_state_manifest = {"old": "substrate"}, {"old": "mutable"}
        def implementation(*, reuse_substrate_generation=False, commit_callback=None):
            self.brain.memory.persistence_manifest = self.binding["substrate"]
            self.brain.mutable_state_manifest = self.binding["mutableState"]
            fate.write_standard_idle_metadata(self.brain, self.metadata, write=self.lost_ack, commit_callback=commit_callback)
        self.brain._save_checkpoint_impl = implementation
        with self.assertRaisesRegex(OSError, "lost atomic replacement"):
            brain_module.AdaptiveBrain.save.__wrapped__(self.brain)
        self.assertEqual(self.brain.memory.persistence_manifest, self.binding["substrate"])
        self.assertEqual(self.brain.mutable_state_manifest, self.binding["mutableState"])
        self.assertTrue(self.pub._global_committed)
        self.assertEqual(json.loads(self.path.read_text()), self.metadata)

    def test_source_mutation_at_first_quota_refuses_before_write_and_retires_owned_scratch(self):
        original, wrote = self.policy.reserve_ram, []
        before = self.ledger.status()["ramEscrowBytes"]
        def mutate(size, purpose):
            lease = original(size, purpose)
            if purpose.startswith("ordinary idle exact candidate"):
                self.pub.record["minimumContextTokens"] += 1
            return lease
        with patch.object(self.policy, "reserve_ram", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                fate.write_standard_idle_metadata(self.brain, self.metadata, write=lambda *_: wrote.append(1))
        self.assertEqual(wrote, [])
        self.assertNotIn(fate.SLOT, vars(self.brain))
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], before)

    def test_lost_cleanup_ack_keeps_actual_committed_fate_and_finite_retry_custody(self):
        original = self.policy.reserve_ram
        released = []
        def reserve(size, purpose):
            lease = original(size, purpose)
            if not purpose.startswith("ordinary idle exact candidate"): return lease
            def release():
                lease.release()
                if not released:
                    released.append(1)
                    raise OSError("lost scratch release acknowledgement")
            return types.SimpleNamespace(release=release)
        with patch.object(self.policy, "reserve_ram", side_effect=reserve):
            with self.assertRaises(fate.StandardIdleFateCleanupError) as failed:
                fate.write_standard_idle_metadata(self.brain, self.metadata, write=persist.atomic_write_json)
        self.assertTrue(failed.exception.committed)
        self.assertTrue(self.pub._global_committed)
        witness = self.brain.__dict__[fate.SLOT]
        self.assertIs(failed.exception.retirement_owner, witness)
        self.assertEqual(fate.resolve_standard_idle_fate(self.brain), {"committed": True, "resolved": True})
        self.assertNotIn(fate.SLOT, vars(self.brain))

    def test_foreign_or_symlink_selection_is_not_false_evidence_of_an_uncommitted_write(self):
        other = self.brain.engine_path / "other.json"
        persist.atomic_write_json(other, {"not": "our candidate"})
        def replaced_by_link(path, _metadata):
            path.unlink()
            os.symlink(other.name, path)
            raise OSError("foreign selected link")
        with self.assertRaises(fate.StandardIdleCommitUncertain) as failed:
            fate.write_standard_idle_metadata(self.brain, self.metadata, write=replaced_by_link)
        self.assertIsNone(failed.exception.committed)
        self.assertTrue(fate.standard_idle_fate_requires_retention(self.brain))
        self.assertFalse(self.pub._global_committed)
        self.assertTrue(self.path.is_symlink())


class ActualCompletionCases(unittest.TestCase):
    retire_history = staticmethod(capsule.IdleSpeechPublicationTests.retire_history)
    drop_cursor = capsule.IdleSpeechPublicationTests.drop_cursor
    close_session = lifecycle.IdleSpeechLifecycleTests.close_session
    session = lifecycle.IdleSpeechLifecycleTests.session

    def setUp(self):
        lifecycle.IdleSpeechLifecycleTests.setUp(self)
        self.brain.memory = types.SimpleNamespace(persistence_manifest=self.binding["substrate"])
        self.brain.mutable_state_manifest = self.binding["mutableState"]
        self.scope.callback(self.retire_fate)

    def retire_fate(self):
        value = self.brain.__dict__.get(fate.SLOT)
        if value is not None:
            if value.state == "uncertain": value.state = "uncommitted"
            value.close()

    def publish_parent(self):
        self.saves += 1
        brain = self.brain
        pending, completing = brain.__dict__.get(idle.STANDARD_SLOT), brain.__dict__.get(idle.COMPLETION_SLOT)
        idle.require_idle_mutation_allowed(brain, operation="checkpoint-publication")
        idle.guard_complete_idle_speech(brain, pending=pending)
        metadata = {"brain_id": brain.brain_id, "mutable_state": brain.mutable_state_manifest,
            "substrate": {"persistence": brain.memory.persistence_manifest}, **idle.idle_speech_metadata(brain)}
        if pending is not None: metadata[idle.STANDARD_FIELD] = pending.bound_record(brain, self.binding)
        self.assertIsNotNone(completing)
        completing.validate()
        fate.write_standard_idle_metadata(brain, metadata, write=Cases.lost_ack)

    def test_actual_finishing_session_uses_real_atomic_candidate_once_despite_lost_ack(self):
        self.decoder.eos_after = 4
        session = self.session()
        with self.assertRaisesRegex(OSError, "lost atomic replacement") as failed:
            session.advance()
        self.assertTrue(failed.exception.committed)
        self.assertTrue(session.completion._global_committed)
        self.assertEqual(self.saves, 1)
        saved = json.loads((self.brain.engine_path / "brain.json").read_text())
        self.assertEqual(saved["completed_idle_speech"], [session.completion.receipt])
        self.assertNotIn("idle_speech", saved)
        result = session.advance()
        self.assertTrue(result["ran"])
        self.assertEqual(self.saves, 1)
        self.assertEqual(self.decoder.calls, 5)
        self.assertEqual(len(self.brain.messages), 1)
        self.assertEqual(len(self.brain.events.recent()), 1)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 1)


if __name__ == "__main__":
    unittest.main()
