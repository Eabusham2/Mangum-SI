"""Actual idle FSM + generation/codec/SQLite; no full brain constructor.

The saved legacy generation pointers are declared protocol fixtures, not a
complete learned-model parent. Native CompleteState has its separate real
six-root parent test. The decoder supplies controlled logits, not intelligence.
"""
from __future__ import annotations

import importlib
import json
import types
import unittest
from unittest.mock import patch

import test_idle_speech_publication as capsule
from test_unbounded_generation import PACKAGE, Host, brain_module, cursor_module

idle = capsule.idle
persist = importlib.import_module(PACKAGE + ".persistence")
recent = importlib.import_module(PACKAGE + ".recent_token_activity")
outer = importlib.import_module(PACKAGE + ".outer_learning_pipeline")


class IdleSpeechLifecycleTests(unittest.TestCase):
    retire_history = staticmethod(capsule.IdleSpeechPublicationTests.retire_history)
    drop_cursor = capsule.IdleSpeechPublicationTests.drop_cursor

    def setUp(self):
        capsule.IdleSpeechPublicationTests.setUp(self)
        self.drop_cursor()
        self.decoder = Host(self.pager, eos_after=520)
        brain = self.brain
        brain.decoder, brain.working_attention_pager = self.decoder, self.pager
        brain.config.max_seq_len = 16
        brain.parameter_checksum = lambda: "e" * 64
        brain.counters = {"idle_cognition_cycles": 0, "plasticity_events": 0,
            "context_token_evictions": 0, "context_token_cooling_evictions": 0}
        brain.last_idle_cycle_at = brain.last_activity_decay = brain.last_idle_visible_action_at = 0.
        brain.messages, brain.recent_token_context = [], []
        brain.recent_token_activity = recent.RecentTokenActivity()
        brain.current_context = {}
        brain.memory_lifecycle = types.SimpleNamespace(afterimage_items=[], cycle=0)
        brain.pending_chat_slow_learning = []
        brain.tokenizer = types.SimpleNamespace(human_id=259, brain_id=260, bos_id=1, eos_id=2,
            encode=lambda value: [byte + 3 for byte in value.encode("utf8")],
            decode=lambda values: bytes(value - 3 for value in values if 3 <= value < 259).decode("utf8"))
        for name in ("_append_recent_dialogue", "_bounded_completed_turn_tokens", "_recent_token_activity",
                "_recent_dialogue_snapshot", "_restore_recent_dialogue_snapshot", "_sync_recent_dialogue_counts",
                "_cool_recent_dialogue"):
            setattr(brain, name, types.MethodType(getattr(brain_module.AdaptiveBrain, name), brain))
        brain._token_sequence_hash = brain_module.AdaptiveBrain._token_sequence_hash
        brain.metrics, brain.runtime_card = lambda: {"fixture": True}, lambda: {"fixture": True}
        brain.events = persist.EventLog(self.root / "events.sqlite3", brain.brain_id)
        self.scope.callback(brain.events.close)
        self.continuation["completion"]["trace"]["createdAt"] = "2026-10-28T00:00:00+00:00"
        self.binding["attentionEpoch"] = 0
        self.saves = 0
        self.after_save = None
        brain.save = self.publish_parent
        self.scope.callback(self.close_session)

    def close_session(self):
        session = self.brain.__dict__.get(idle.LIVE_SLOT)
        if session is not None:
            # Test-owned failed frontier is retired only at fixture teardown,
            # never an application cancellation or production API shortcut.
            session.durable = True
            session.close()

    def publish_parent(self):
        brain = self.brain
        self.saves += 1
        pending = brain.__dict__.get(idle.STANDARD_SLOT)
        completing = brain.__dict__.get(idle.COMPLETION_SLOT)
        idle.require_idle_mutation_allowed(brain, operation="checkpoint-publication")
        idle.guard_complete_idle_speech(brain, pending=pending)
        metadata = {"brain_id": brain.brain_id, "mutable_state": self.binding["mutableState"],
            "substrate": {"persistence": self.binding["substrate"]}, **idle.idle_speech_metadata(brain)}
        if pending is not None:
            metadata[idle.STANDARD_FIELD] = pending.bound_record(brain, self.binding)
            with pending.read_scope(): pending.validate()
        if completing is not None: completing.validate()
        persist.atomic_write_json(brain.engine_path / "brain.json", metadata)
        if pending is not None: pending._global_committed = True
        if completing is not None: completing._global_committed = True
        idle.adopt_idle_speech_metadata(brain, metadata)
        if self.after_save is not None: self.after_save()

    def session(self):
        return idle.IdleSpeechSession(self.brain, self.continuation)

    def test_stop_preserves_partial_source_and_actual_idle_cycle_resumes_before_cooldown_without_cognition(self):
        session = self.session()
        result = session.advance(lambda: self.decoder.calls >= 5)
        self.assertFalse(result["ran"])
        self.assertTrue(result["idleSpeech"]["durable"])
        self.assertEqual(self.decoder.calls, 5)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 0)
        self.assertEqual(self.brain.messages, [])
        self.assertEqual(self.brain.events.recent(), [])
        self.assertEqual(session.cursor.generated.shape[1], 7)
        self.assertIsNone(session.cursor.token_budget)
        self.assertTrue(self.clock.paused)
        self.brain._activity_now = lambda: (_ for _ in ()).throw(AssertionError("completed cognition/cooldown must not rerun"))
        result = brain_module.AdaptiveBrain.idle_cycle(self.brain, minimum_idle_seconds=99999,
            cancel_check=lambda: False)
        self.assertTrue(result["ran"])
        self.assertEqual(self.decoder.calls, 521)
        self.assertEqual(result["trace"]["idleSpeech"]["generatedTokens"], 521)
        self.assertEqual(result["actions"][0]["arguments"]["message"], "A" * 520)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 1)
        self.assertEqual(len(self.brain.messages), 1)
        self.assertEqual(len(self.brain.events.recent()), 1)
        self.assertNotIn(idle.LIVE_SLOT, vars(self.brain))

    def test_cold_selected_capsule_decode_resumes_same_job_and_preserves_private_utf8_frontier(self):
        self.decoder.byte_ids = [byte + 3 for byte in "𐐀".encode("utf8")]
        self.decoder.eos_after = 140 * 4
        session = self.session()
        session.advance(lambda: self.decoder.calls >= 2)
        record, job_id = session.record, session.continuation["jobId"]
        pending_bytes = session.cursor.text_boundaries
        self.assertEqual(pending_bytes[0]["remaining"], 2)
        self.assertEqual(self.decoder.calls, 2)
        session.close()
        self.assertEqual(self.brain._idle_speech_manifest, record)
        result = idle.resume_idle_speech(self.brain, preempted=lambda: False)
        self.assertTrue(result["ran"])
        self.assertEqual(self.decoder.calls, 561)
        self.assertEqual(result["actions"][0]["arguments"]["message"], "𐐀" * 140)
        self.assertEqual(result["actions"][0]["arguments"]["idleJobId"], job_id)
        self.assertIsNotNone(pending_bytes)
        self.assertEqual(len(self.brain.events.recent()), 1)

    def test_completion_save_lost_ack_retries_delivery_without_second_save_or_state_application(self):
        self.decoder.eos_after = 4
        session = self.session()
        self.after_save = lambda: (_ for _ in ()).throw(OSError("lost parent acknowledgement"))
        with self.assertRaisesRegex(OSError, "lost parent acknowledgement") as failed:
            session.advance()
        self.assertTrue(failed.exception.committed)
        self.assertIs(failed.exception.retirement_owner, session)
        self.assertEqual(self.saves, 1)
        self.after_save = None
        result = session.advance()
        self.assertTrue(result["ran"])
        self.assertEqual(self.saves, 1)
        self.assertEqual(self.decoder.calls, 5)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 1)
        self.assertEqual(len(self.brain._completed_idle_speech), 1)
        self.assertEqual(len(self.brain.messages), 1)
        self.assertEqual(len(self.brain.events.recent()), 1)

    def test_recent_context_fault_restores_exact_bounded_state_and_retries_without_generation_or_duplicate_event(self):
        self.decoder.eos_after = 4
        session, append = self.session(), self.brain._append_recent_dialogue
        before = self.brain._recent_dialogue_snapshot()
        def fail_after_append(*args, **kwargs):
            append(*args, **kwargs)
            raise OSError("recent publication acknowledgement")
        self.brain._append_recent_dialogue = fail_after_append
        with self.assertRaisesRegex(OSError, "recent publication acknowledgement"):
            session.advance()
        self.assertEqual(self.brain._recent_dialogue_snapshot(), before)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 0)
        self.assertEqual(self.brain.messages, [])
        self.brain._append_recent_dialogue = append
        self.assertTrue(session.advance()["ran"])
        self.assertEqual(self.decoder.calls, 5)
        self.assertEqual(len(self.brain.messages), 1)
        self.assertEqual(len(self.brain.events.recent()), 1)

    def test_real_mutation_entries_refuse_before_learning_or_clock_changes_and_keep_the_source(self):
        session = self.session()
        session.advance(lambda: self.decoder.calls >= 3)
        original = json.loads((self.brain.engine_path / "brain.json").read_text())
        for operation in (
                lambda: brain_module.AdaptiveBrain.chat(self.brain, "actual user input"),
                lambda: brain_module.AdaptiveBrain.train(self.brain, texts=["new material"]),
                lambda: brain_module.AdaptiveBrain.ingest(self.brain, text="new material")):
            with self.assertRaises(idle.IdleSpeechConflictError) as denied: operation()
            self.assertTrue(denied.exception.data["recoverable"])
            self.assertFalse(denied.exception.data["resourceShortage"])
        self.assertEqual(json.loads((self.brain.engine_path / "brain.json").read_text()), original)
        self.assertEqual(self.decoder.calls, 3)
        self.assertIs(self.brain.__dict__[idle.LIVE_SLOT], session)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 0)

    def test_empty_receipts_do_not_add_new_source_state_to_ordinary_old_parent(self):
        idle.adopt_idle_speech_metadata(self.brain, {"brain_id": self.brain.brain_id})
        self.assertNotIn("_completed_idle_speech", vars(self.brain))

    def test_exact_snapshot_inventory_ignores_failed_attempts_and_refuses_changed_selected_bytes(self):
        session = self.session()
        session.advance(lambda: self.decoder.calls >= 3)
        parent = json.loads((self.brain.engine_path / "brain.json").read_text())
        orphan = self.brain.engine_path / "idle-speech" / session.continuation["jobId"] / ("f" * 32)
        orphan.mkdir()
        (orphan / "not-selected.txt").touch()
        entries = list(idle.idle_speech_snapshot_entries(self.brain.engine_path, parent))
        self.assertEqual({name for name, _path, _sha in entries}, set(idle.idle_speech_files(self.brain.engine_path, session.record)))
        self.assertFalse(any("not-selected" in name for name, _path, _sha in entries))
        path = entries[-1][1]
        with path.open("r+b") as stream:
            stream.seek(-1, 2); byte = stream.read(1)
            stream.seek(-1, 2); stream.write(bytes([byte[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "exact source file changed"):
            list(idle.idle_speech_snapshot_entries(self.brain.engine_path, parent))

