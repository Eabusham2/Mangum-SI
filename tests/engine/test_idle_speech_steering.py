"""Actual controlled idle frontier + JSON/SQLite handoff, no model constructor.

Learned legacy pointers remain declared protocol fixtures. Real native parent
and GPU custody have their separate tiny-owner qualifications; these cases
exercise steering, byte-preserving delivery and selected-receipt recovery.
"""
import hashlib
import importlib
import json
import types
import unittest
from unittest.mock import patch

import test_idle_speech_lifecycle as lifecycle
from test_unbounded_generation import PACKAGE, cursor_module

idle = lifecycle.idle
steering = importlib.import_module(PACKAGE + ".idle_steering")
fate = importlib.import_module(PACKAGE + ".standard_idle_checkpoint_fate")
ledger = importlib.import_module(PACKAGE + ".conversation_ledger")


class IdleSpeechSteeringCases(unittest.TestCase):
    retire_history = staticmethod(lifecycle.IdleSpeechLifecycleTests.retire_history)
    drop_cursor = lifecycle.IdleSpeechLifecycleTests.drop_cursor
    close_session = lifecycle.IdleSpeechLifecycleTests.close_session

    def setUp(self):
        lifecycle.IdleSpeechLifecycleTests.setUp(self)
        self.brain.mutable_state_manifest = self.binding["mutableState"]
        self.brain.memory = types.SimpleNamespace(persistence_manifest=self.binding["substrate"])
        self.brain.conversation = ledger.NeuralConversationLedger(self.brain.engine_path / "conversation.sqlite3", self.brain.brain_id)
        self.scope.callback(self.brain.conversation.close)
        self.events = []
        self.worker = types.SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            _active_request=("idle_cycle", "original-idle"), notify=self.notify)
        self.control = {"format": "omni-idle-speech-steer", "version": 1, "brainId": self.brain.brain_id,
            "controlId": "a" * 32, "successorTurnId": "original-human-successor", "inputSha256": "b" * 64,
            "target": {"kind": "active-request", "requestId": "original-idle"}}
        self.steer_at = None
        self.fail_stream_at = None
        self.presentation_at = None
        self.presentation_acks = []
        self.brain.save = self.publish_parent

    def publish_parent(self):
        self.saves += 1
        brain = self.brain
        pending = brain.__dict__.get(idle.STANDARD_SLOT)
        completing = brain.__dict__.get(idle.COMPLETION_SLOT)
        idle.require_idle_mutation_allowed(brain, operation="checkpoint-publication")
        idle.guard_complete_idle_speech(brain, pending=pending)
        brain.conversation.append("message", brain.messages)
        metadata = {"brain_id": brain.brain_id, "mutable_state": self.binding["mutableState"],
            "substrate": {"persistence": self.binding["substrate"]}, "files": {"conversation": "conversation.sqlite3"},
            "conversation": brain.conversation.summary(), **idle.idle_speech_metadata(brain)}
        if pending is not None:
            metadata[idle.STANDARD_FIELD] = pending.bound_record(brain, self.binding)
            with pending.read_scope(): pending.validate()
        if completing is not None: completing.validate()
        fate.write_standard_idle_metadata(brain, metadata, write=lifecycle.persist.atomic_write_json)
        idle.adopt_idle_speech_metadata(brain, metadata)
        if self.after_save is not None: self.after_save()

    def notify(self, kind, **event):
        self.events.append((kind, event))
        if kind == "idle-speech-token":
            step = event["data"]["outputTokens"]
            if self.steer_at is not None and step >= self.steer_at:
                steering.offer_idle_steer(self.worker, self.control)
            if self.fail_stream_at is not None and step >= self.fail_stream_at:
                raise OSError("lost live transport acknowledgement")
            if self.presentation_at == step:
                query = {"format": "omni-idle-speech-presentation", "version": 1,
                    "brainId": self.brain.brain_id, "requestId": self.worker._active_request[1]}
                self.presentation_acks.extend(steering.request_idle_presentation(self.worker, query) for _ in range(2))

    def status(self, **changes):
        params = {"brainId": self.brain.brain_id, "storagePath": str(self.brain.engine_path.parent),
            "successorTurnId": self.control["successorTurnId"], "inputSha256": self.control["inputSha256"], "control": self.control}
        return steering.idle_handoff_status(self.brain, {**params, **changes})

    def test_actual_live_steer_commits_same_prefix_once_and_status_recovers_without_generation(self):
        self.steer_at = 5
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            result = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request).advance()
        self.assertEqual(self.decoder.calls, 5)
        self.assertEqual(result["idleHandoff"]["status"], "steered")
        self.assertEqual(result["actions"][0]["arguments"]["message"], "A" * 5)
        self.assertEqual(self.brain.messages[0]["trace_id"], self.continuation["source"]["traceId"])
        self.assertEqual(len([row for row in self.events if row[0] == "idle-speech-token"]), 5)
        before = self.saves, self.decoder.calls
        found = self.status()
        self.assertTrue(found["found"])
        self.assertEqual(found["receipt"], result["idleHandoff"])
        self.assertEqual((self.saves, self.decoder.calls), before)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 1)

    def test_exact_cold_paused_steer_uses_no_new_forward_or_cognition_and_keeps_original_job(self):
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            session = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request)
            session.advance(lambda: self.decoder.calls >= 3)
        record = session.record
        session.close()
        self.worker._active_request = ("steer_idle_speech", "paused-handoff")
        self.control["target"] = {"kind": "paused-job", "jobId": record["jobId"], "traceId": record["source"]["traceId"],
            "checkpointId": record["checkpointId"], "bindingId": record["bindingId"]}
        with steering.idle_request(self.worker, self.brain, "paused-handoff", method="steer_idle_speech") as request:
            request.offer(self.control)
            result = idle.resume_idle_speech(self.brain, handoff=request)
        self.assertEqual(self.decoder.calls, 3)
        self.assertEqual(result["idleHandoff"]["jobId"], record["jobId"])
        self.assertEqual(result["idleHandoff"]["publishedUtf8Bytes"], 3)
        self.assertTrue(self.status()["found"])

    def test_lost_result_after_actual_parent_cas_is_reconciled_from_selected_receipt_and_prefix(self):
        self.steer_at = 2
        self.after_save = lambda: (_ for _ in ()).throw(OSError("lost committed handoff response"))
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            with self.assertRaisesRegex(OSError, "lost committed handoff") as failed:
                idle.IdleSpeechSession(self.brain, self.continuation, handoff=request).advance()
        self.assertTrue(failed.exception.committed)
        self.assertTrue(self.status()["found"])
        self.assertEqual(self.decoder.calls, 2)
        self.assertEqual(self.saves, 1)
        self.assertEqual(len(self.brain.messages), 1)

    def test_source_lookup_rejects_changed_successor_and_corrupted_indexed_prefix(self):
        self.steer_at = 2
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            idle.IdleSpeechSession(self.brain, self.continuation, handoff=request).advance()
        with self.assertRaisesRegex(ValueError, "original successor"):
            self.status(successorTurnId="another-human-turn")
        self.brain.conversation.connection.execute("UPDATE entries SET payload_json='{}' WHERE entry_key=?", ("message:" + self.continuation["jobId"],))
        self.brain.conversation.connection.commit()
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.status()

    def test_no_receipt_is_not_permission_to_reuse_equal_text_under_a_new_turn(self):
        lifecycle.persist.atomic_write_json(self.brain.engine_path / "brain.json", {"brain_id": self.brain.brain_id})
        result = self.status()
        self.assertEqual(set(result), {"format", "version", "brainId", "successorTurnId", "inputSha256", "found"})
        self.assertFalse(result["found"])

    def test_stream_ack_loss_preserves_frontier_instead_of_discarding_or_reemitting_it(self):
        self.fail_stream_at = 3
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            session = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request)
            paused = session.advance()
        self.assertFalse(paused["ran"])
        self.assertEqual(self.decoder.calls, 3)
        self.assertEqual(session.continuation["presentation"]["utf8Bytes"], 3)
        self.assertEqual(session.continuation["presentation"]["sha256"], hashlib.sha256(b"AAA").hexdigest())
        self.assertTrue(session.durable)
        self.assertEqual(session.cursor.generated.shape[1], 5)

    def test_mid_tile_steer_settles_existing_valid_prefix_not_the_input_only_fallback(self):
        forward = self.decoder._isolated_generation_logits
        def direct(window, cue):
            result = forward(window, cue)
            if self.decoder.calls == 3:
                steering.offer_idle_steer(self.worker, self.control)
                self.pager.check_cancelled()
            return result
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            with patch.object(self.decoder, "_isolated_generation_logits", side_effect=direct):
                result = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request).advance()
        self.assertEqual(self.decoder.calls, 3)
        self.assertEqual(result["actions"][0]["arguments"]["message"], "AA")
        self.assertEqual(result["idleHandoff"]["generatedTokens"], 2)
        self.assertEqual(result["idleHandoff"]["publishedUtf8Bytes"], 2)

    def test_unknown_pause_publication_and_cleanup_keep_none_fate_clock_and_no_session_guard(self):
        with self.assertRaises(cursor_module.NativeGenerationSuspended) as paused:
            self.decoder.generate(self.prompt, max_new_tokens=None, seed=12,
                suspension_check=lambda: self.decoder.calls >= 3)
        cursor, publication = paused.exception.cursor, None
        selected, checks = fate.StandardIdleCheckpointFate.selected, []
        def unavailable(value):
            checks.append(1)
            if len(checks) > 1: raise OSError("temporarily unreadable selected idle parent")
            return selected(value)
        self.clock.resume()
        try:
            with patch.object(fate.StandardIdleCheckpointFate, "selected", unavailable):
                with patch.object(idle.StandardIdleSpeechPublication, "close_sources", side_effect=OSError("lost source-close acknowledgement")):
                    with self.assertRaisesRegex(OSError, "lost source-close") as failed:
                        with idle.pending_idle_speech(self.brain, cursor, self.continuation) as publication:
                            metadata = {"brain_id": self.brain.brain_id, "mutable_state": self.binding["mutableState"],
                                "substrate": {"persistence": self.binding["substrate"]},
                                "idle_speech": publication.bound_record(self.brain, self.binding)}
                            fate.write_standard_idle_metadata(self.brain, metadata, write=lifecycle.persist.atomic_write_json)
            self.assertIsNone(failed.exception.committed)
            self.assertTrue(self.clock.paused)
            self.assertNotIn(idle.LIVE_SLOT, vars(self.brain))
            self.assertNotIn("_idle_speech_manifest", vars(self.brain))
            with self.assertRaises(idle.IdleSpeechConflictError) as blocked:
                lifecycle.outer._idle_mutation_guard(self.brain, "chat")
            self.assertTrue(blocked.exception.data["idleCommitUncertain"])
            self.assertIsNone(blocked.exception.data["committed"])
            self.assertEqual(fate.resolve_standard_idle_fate(self.brain), {"committed": True, "resolved": True})
            self.assertTrue(publication._global_committed)
        finally:
            if publication is not None: publication.close_sources()
            cursor.close()

    def test_cognition_handoff_lost_result_retries_actual_parent_only_before_idle_cognition_entry(self):
        self.brain.counters["idle_cognition_cycles"] = 1
        self.brain.last_idle_cycle_at = self.brain.last_activity_decay = 100.
        trace = self.continuation["completion"]["trace"]
        self.after_save = lambda: (_ for _ in ()).throw(OSError("lost cognition handoff result"))
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            request.offer(self.control)
            with self.assertRaisesRegex(OSError, "lost cognition handoff") as failed:
                steering.finish_idle_cognition_handoff(self.brain, trace, [], request)
        self.assertTrue(failed.exception.committed)
        self.assertEqual(self.decoder.calls, 0)
        self.assertTrue(self.status()["found"])
        self.brain._activity_now = lambda: (_ for _ in ()).throw(AssertionError("cognition must not run again"))
        result = lifecycle.brain_module.AdaptiveBrain.idle_cycle(self.brain)
        self.assertEqual(result["idleHandoff"]["format"], "omni-idle-cognition-handoff")
        self.assertEqual(result["idleHandoff"]["traceId"], trace["id"])
        self.assertNotIn("jobId", result["idleHandoff"])
        self.assertEqual(self.saves, 1)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 1)
        self.assertNotIn(steering.COGNITION_SLOT, vars(self.brain))

    def test_reopened_published_utf8_prefix_reconstructs_in_bounded_chunks_without_sampling_or_duplicate_tokens(self):
        self.decoder.byte_ids = [value + 3 for value in "€".encode("utf8")]
        self.decoder.eos_after = 5000
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            session = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request)
            session.advance(lambda: self.decoder.calls >= 4102)
        record, presentation = session.record, dict(session.continuation["presentation"])
        session.close()
        self.events.clear()
        self.worker._active_request = ("steer_idle_speech", "reopened-handoff")
        self.control["target"] = {"kind": "paused-job", "jobId": record["jobId"], "traceId": record["source"]["traceId"],
            "checkpointId": record["checkpointId"], "bindingId": record["bindingId"]}
        with steering.idle_request(self.worker, self.brain, "reopened-handoff", method="steer_idle_speech") as request:
            request.offer(self.control)
            result = idle.resume_idle_speech(self.brain, handoff=request)
        prefix = [event["data"] for kind, event in self.events if kind == "idle-speech-prefix"]
        self.assertEqual(self.decoder.calls, 4102)
        self.assertEqual(len(prefix), 3)
        self.assertTrue(prefix[-1]["complete"])
        self.assertEqual(prefix[-1]["utf8Offset"], presentation["utf8Bytes"])
        self.assertEqual({row["sequence"] for row in prefix}, {presentation["sequence"]})
        self.assertTrue(all(len(row["delta"].encode("utf8")) <= 4096 for row in prefix))
        text = "".join(row["delta"] for row in prefix)
        self.assertEqual(text, "€" * 1367)
        self.assertEqual(hashlib.sha256(text.encode("utf8")).hexdigest(), presentation["sha256"])
        self.assertEqual(result["idleHandoff"]["publishedUtf8Bytes"], 4101)
        self.assertFalse(any(kind == "idle-speech-token" for kind, _event in self.events))

    def test_natural_idle_completion_keeps_exact_published_whitespace(self):
        self.decoder.byte_ids = [ord(value) + 3 for value in " \n\t"]
        self.decoder.eos_after = 4
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            result = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request).advance()
        self.assertEqual(result["actions"][0]["arguments"]["message"], " \n\t ")
        self.assertEqual(self.brain.messages[0]["content"], " \n\t ")
        live = "".join(event["data"]["delta"] for kind, event in self.events if kind == "idle-speech-token")
        self.assertEqual(live, self.brain.messages[0]["content"])

    def test_uncertain_paused_parent_resolved_outside_session_keeps_exact_binding_for_next_steer(self):
        selected, checks = fate.StandardIdleCheckpointFate.selected, []
        def unavailable(value):
            checks.append(1)
            if len(checks) > 1: raise OSError("selected parent temporarily unreadable")
            return selected(value)
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            session = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request)
            with patch.object(fate.StandardIdleCheckpointFate, "selected", unavailable):
                with self.assertRaises(fate.StandardIdleCommitUncertain) as failed:
                    session.advance(lambda: self.decoder.calls >= 3)
        self.assertIsNone(failed.exception.committed)
        self.assertTrue(self.clock.paused)
        self.assertIsNone(session.record)
        self.assertTrue(session.retirements)
        self.assertEqual(fate.resolve_standard_idle_fate(self.brain), {"committed": True, "resolved": True})
        record = self.brain._idle_speech_manifest
        self.worker._active_request = ("steer_idle_speech", "resolved-steer")
        self.control["target"] = {"kind": "paused-job", "jobId": record["jobId"], "traceId": record["source"]["traceId"],
            "checkpointId": record["checkpointId"], "bindingId": record["bindingId"]}
        with steering.idle_request(self.worker, self.brain, "resolved-steer", method="steer_idle_speech") as request:
            request.offer(self.control)
            result = idle.resume_idle_speech(self.brain, handoff=request)
        self.assertEqual(self.decoder.calls, 3)
        self.assertEqual(result["idleHandoff"]["jobId"], record["jobId"])
        self.assertEqual(self.brain._completed_idle_speech[0]["bindingId"], record["bindingId"])
        self.assertFalse(session.retirements)

    def test_reopened_then_resuspended_live_source_reconstructs_the_new_selected_prefix(self):
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            first = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request)
            first.advance(lambda: self.decoder.calls >= 3)
        first.close()
        self.worker._active_request = ("idle_cycle", "resume-and-pause")
        with steering.idle_request(self.worker, self.brain, "resume-and-pause") as request:
            idle.resume_idle_speech(self.brain, handoff=request, preempted=lambda: self.decoder.calls >= 6)
        session = self.brain.__dict__[idle.LIVE_SLOT]
        record = session.record
        self.assertEqual(self.decoder.calls, 6)
        self.worker._active_request = ("steer_idle_speech", "final-steer")
        self.control["target"] = {"kind": "paused-job", "jobId": record["jobId"], "traceId": record["source"]["traceId"],
            "checkpointId": record["checkpointId"], "bindingId": record["bindingId"]}
        self.events.clear()
        with steering.idle_request(self.worker, self.brain, "final-steer", method="steer_idle_speech") as request:
            request.offer(self.control)
            result = idle.resume_idle_speech(self.brain, handoff=request)
        prefix = "".join(value["data"]["delta"] for kind, value in self.events if kind == "idle-speech-prefix")
        self.assertEqual(prefix, "A" * 6)
        self.assertEqual(result["idleHandoff"]["publishedUtf8Bytes"], 6)
        self.assertEqual(self.decoder.calls, 6)

    def test_midflight_presentation_coalesces_at_actual_boundary_without_extra_sample_or_parent(self):
        self.presentation_at, self.steer_at = 3, 6
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            result = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request).advance()
        self.assertEqual(self.decoder.calls, 6)
        self.assertEqual(self.saves, 1)
        self.assertTrue(all(value["requested"] for value in self.presentation_acks))
        self.assertTrue(all("committed" not in value for value in self.presentation_acks))
        starts = [data["data"] for kind, data in self.events if kind == "idle-speech-start"]
        self.assertEqual(len(starts), 2)
        self.assertEqual(starts[1]["presentation"]["sequence"], 3)
        self.assertEqual(starts[1]["presentation"]["utf8Bytes"], 3)
        prefix = [data["data"] for kind, data in self.events if kind == "idle-speech-prefix"]
        self.assertEqual("".join(value["delta"] for value in prefix), "AAA")
        self.assertEqual([data["data"]["sequence"] for kind, data in self.events if kind == "idle-speech-token"], list(range(1, 7)))
        self.assertEqual(result["idleHandoff"]["publishedUtf8Bytes"], 6)

    def test_midflight_display_quota_refusal_suspends_exact_cursor_not_cognition_or_sample_replay(self):
        self.presentation_at = 3
        reserve = self.policy.reserve_ram
        def deny(size, purpose):
            if purpose == "idle bounded published-prefix reconstruction":
                raise lifecycle.capsule.offload.NeuralStateResourcePause({"reason": "test exact display buffer"})
            return reserve(size, purpose)
        with steering.idle_request(self.worker, self.brain, "original-idle") as request:
            with patch.object(self.policy, "reserve_ram", side_effect=deny):
                session = idle.IdleSpeechSession(self.brain, self.continuation, handoff=request)
                result = session.advance()
        self.assertFalse(result["ran"])
        self.assertEqual(self.decoder.calls, 3)
        self.assertEqual(session.cursor.generated.shape[1], 5)
        self.assertTrue(session.durable)
        self.assertTrue(self.clock.paused)
        self.assertEqual(self.brain.counters["idle_cognition_cycles"], 0)

    def test_json_presentation_owner_is_not_a_sampler_scope(self):
        with self.assertRaisesRegex(ValueError, "actual idle session"):
            self.decoder.generate(self.prompt, _idle_presentation_owner={"active": True, "brainId": self.brain.brain_id})
        self.assertEqual(self.decoder.calls, 0)
