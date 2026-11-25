"""CPU original-frontier ownership; no model constructor, sample or training."""
from __future__ import annotations

import hashlib
import importlib
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import test_ultra_sqlite_state as fixture


P = fixture.activity.PACKAGE
C = importlib.import_module(P + ".chat_finalization")
B = importlib.import_module(P + ".brain")
M = importlib.import_module(P + ".model")


class FinalizationCursorSourceCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.SqliteCases(methodName="test_allocated_gaps_do_not_get_renumbered")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.brain = object.__new__(B.AdaptiveBrain)
        self.brain.brain_id, self.brain.resource_policy = "frontier", self.case.policy
        self.brain.decoder = SimpleNamespace(last_generation_stop_reason="token-budget",
            last_generation_neural_state=torch.tensor([[.5]]))
        self.context = dict.fromkeys(C.FINAL_FIELDS)
        self.context.update(turn_id="original-turn", clean="a", input_sha256=hashlib.sha256(b"a").hexdigest(),
            prompt_ids=torch.tensor([[1, 100]]), generated=torch.tensor([[1, 100, 68, 69]]),
            before_parameters=object(), proposed_actions=[], entropies=[.5, .5])
        for owner in (B.AdaptiveBrain, M.OmniDecoder):
            guard = patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden"))
            guard.start(); self.addCleanup(guard.stop)

    def capture(self):
        cursor = C.capture_chat_finalization_cursor(self.brain, self.context, published_tokens=2)
        self.addCleanup(cursor.close)
        return cursor

    def test_retains_same_actual_tensor_context_and_refuses_foreign_or_copied_context(self):
        cursor = self.capture()
        self.assertIs(cursor.generated, self.context["generated"])
        self.assertIs(cursor.context, self.context)
        self.assertIs(C.capture_chat_finalization_cursor(self.brain, self.context), cursor)
        self.assertEqual(cursor.emission_start, 4)
        with self.assertRaises(ValueError): cursor.require(self.brain, dict(self.context))
        with self.assertRaises(ValueError): C.NativeChatFinalizationCursor(object(), self.brain, self.context)
        with self.assertRaisesRegex(RuntimeError, "original retained chat"):
            C.require_no_pending_finalization(self.brain)

    def test_suspend_superseding_self_wait_keeps_pending_best_work_feedback_without_inference(self):
        quiet = importlib.import_module(P + ".chat_self_wait")
        feedback = importlib.import_module(P + ".best_work_feedback")
        session = SimpleNamespace(generation_open=True, self_wait_id="quiet-cue", published_action_ids=set(),
            self_wait_requested=threading.Event(), suspension_requested=threading.Event(),
            requested=threading.Event(), suspension_freezing=False)
        session.self_wait_requested.set()
        session.suspension_requested.set()
        self.context["generation_started_at"] = time.perf_counter()
        self.brain.decoder.train = lambda _training: None
        self.brain.decoder.internal_action_policy = lambda *_args: self.fail("quiet attempted a model readout")
        feedback.defer_best_work_feedback(self.brain)
        saved = []
        def suspend(context, cursor, continuation):
            saved.append((context, cursor, continuation))
            return {"suspended": True}
        with quiet.bind_chat_self_wait(session, threading.RLock()), \
                patch.object(feedback, "best_work_feedback_bias", side_effect=AssertionError("quiet attempted cue inference")), \
                patch.object(B.AdaptiveBrain, "_finish_chat_continuation", side_effect=AssertionError("quiet committed")):
            self.assertEqual(quiet.finalize_self_wait_chat(self.brain, self.context, suspend_callback=suspend),
                {"suspended": True})
        context, cursor, continuation = saved[0]
        self.assertIs(context, self.context)
        self.assertIs(type(cursor), C.NativeChatFinalizationCursor)
        self.assertIs(continuation.get("pendingBestWorkEndFeedback"), True)
        self.assertTrue(C.is_finalization_continuation(continuation))
        self.assertFalse(C.is_finalization_continuation({**continuation, "pendingBestWorkEndFeedback": False}))

    def test_cpu_data_alias_mutation_is_detected_without_token_list_or_decode(self):
        cursor = self.capture()
        self.context["generated"].data[0, -1] = 70
        with self.assertRaisesRegex(ValueError, "source changed"):
            cursor.require(self.brain, self.context)

    def test_admission_fence_precedes_callback_and_blocks_data_write_close_and_reentry(self):
        cursor = self.capture()
        with cursor.admission_guard():
            with self.assertRaisesRegex(RuntimeError, "read-only"):
                self.context["generated"].data.fill_(7)
            with self.assertRaisesRegex(RuntimeError, "cannot close"):
                cursor.close()
            with self.assertRaisesRegex(RuntimeError, "cannot recursively"):
                with cursor.admission_guard(): pass
        cursor.require(self.brain, self.context)
        self.assertTrue(torch.equal(self.context["generated"], torch.tensor([[1, 100, 68, 69]])))

    def test_exact_finisher_dispatch_and_committed_ack_cannot_resample_or_repeat_learning(self):
        cursor, calls = self.capture(), []
        result = {"brainId": self.brain.brain_id, "turnCommitted": True, "text": "AB"}
        def actual_finisher(brain, context, **options):
            self.assertIs(brain, self.brain); self.assertIs(context, self.context)
            self.assertIs(options["_chat_finalization_cursor"], cursor)
            with cursor.finishing(brain, context):
                calls.append(True)
                cursor.materialized(result)
            return result
        with patch.object(B.AdaptiveBrain, "_finish_chat_continuation", actual_finisher), \
                patch.object(M.OmniDecoder, "generate", side_effect=AssertionError("must not generate")):
            self.assertIs(cursor.finish(), result)
            self.assertIs(cursor.finish(), result)
        self.assertEqual(calls, [True])

    def test_actual_prepaid_request_reader_is_borrowed_and_raw_originals_remain_exact(self):
        O = importlib.import_module(P + ".chat_output_custody")
        worker = SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            _active_request_lock=threading.RLock(), _active_request=("chat", "actual-request"))
        scope = O.issue_chat_output_request(worker, self.brain, "actual-request",
            turn_id=self.context["turn_id"], input_sha256=self.context["input_sha256"])
        self.addCleanup(scope.leave)
        reader = scope.prepare_source_reader()
        cursor = self.capture()
        self.assertIs(cursor._source_reader, reader)
        cursor.require(self.brain, self.context)
        self.context["generated"].data[0, -1] = 71
        with self.assertRaisesRegex(ValueError, "source changed"):
            cursor.require(self.brain, self.context)

    def test_closed_codec_record_is_data_not_verified_restore_or_unknown_field_permission(self):
        codec = importlib.import_module(P + ".execution_state_codec")
        cursor = self.capture()
        directory = self.case.root / "finalizer-codec"; directory.mkdir()
        writer = codec.ExecutionStateWriter(directory, policy=self.case.policy)
        encoded = writer.encode({"generated": cursor.generated, "cursor": cursor})
        reader = codec.ExecutionStateReader(directory, writer.files, pager=None, device="cpu", policy=self.case.policy)
        self.addCleanup(reader.close)
        decoded = reader.decode(encoded)
        restored = decoded["cursor"]
        self.assertIs(restored.generated, decoded["generated"])
        self.assertEqual(restored._state, "unbound")
        with self.assertRaisesRegex(RuntimeError, "only once"):
            restored.bind_verified_context(self.brain, self.context)
        with self.assertRaisesRegex(ValueError, "verified"):
            restored.require_verified_restoration(self.brain)
        with self.assertRaisesRegex(ValueError, "unknown or malformed"):
            C.NativeChatFinalizationCursor.from_record({**cursor.record(), "sampler": None})
        # The new kind does not add a field/envelope to unrelated old payloads.
        self.assertEqual(writer.encode({"old": [None, 7, "plain"], "ok": True}),
            {"kind": "map", "entries": [["old", {"kind": "list", "items": [None, 7, "plain"]}], ["ok", True]]})

    def test_decoded_source_guard_precedes_baseline_callback_and_checks_raw_alias_even_on_failure(self):
        cursor = self.capture()
        restored = C.NativeChatFinalizationCursor.from_record(cursor.record())
        self.addCleanup(restored.close)
        context = {name: value for name, value in self.context.items() if name != "before_parameters"}
        continuation = {"format": "omni-chat-finalization-continuation", "version": 1,
            "phase": "reply-finalization", "generationElapsedSeconds": .5}
        with C.decoded_finalization_sources(restored, context, continuation):
            with self.assertRaisesRegex(RuntimeError, "read-only"):
                context["generated"].data.fill_(9)
        original_version = context["generated"]._version
        cause = RuntimeError("actual controlled baseline callback failure")
        with self.assertRaisesRegex(ValueError, "changed during baseline") as caught:
            with C.decoded_finalization_sources(restored, context, continuation):
                with torch._C._DisableTorchDispatch(): context["generated"].data[0, -1] = 72
                raise cause
        self.assertEqual(context["generated"]._version, original_version)
        self.assertIs(caught.exception.operation_error, cause)

    def test_exact_session_exit_retains_pending_frontier_and_explicit_cleanup_refuses(self):
        native = importlib.import_module(P + ".ultra_connected_execution")
        session = object.__new__(native.UltraInheritedExecutionSession)
        root = object.__new__(B.AdaptiveBrain)
        root.brain_id, root.resource_policy = "actual-root", self.case.policy
        session.root, session.brain, session.entry, session.closed = root, self.brain, {"id": "a" * 64}, False
        session._complete_publication_lifetimes = []  # Same empty ownership inventory as a newly issued session.
        root._connected_execution_active, root._ultra_retained_inherited_execution_session = session.entry["id"], session
        self.brain._ultra_inherited_execution_session = session
        self.addCleanup(self.brain.__dict__.pop, "_ultra_inherited_execution_session", None)
        cursor = C.capture_chat_finalization_cursor(self.brain, self.context, inherited_session=session)
        self.addCleanup(cursor.close)
        session._retained_finalization_cursor = cursor
        # This is lifetime control only; no source/Store/generation is faked.
        with patch.object(session, "close", side_effect=AssertionError("must retain exact session")):
            session.__exit__(RuntimeError, RuntimeError("pending output"), None)
        self.assertIs(C.retained_session_finalizer(session), cursor)
        with self.assertRaisesRegex(RuntimeError, "still owns") as caught: session.close()
        self.assertIs(caught.exception.retirement_owner, session)

    def test_pending_plain_save_refuses_before_publishing_or_discarding_original(self):
        cursor = self.capture()
        with self.assertRaisesRegex(RuntimeError, "must remain retained"):
            C.require_finalization_save_boundary(self.brain)
        self.assertIs(cursor.context, self.context)

    def test_actual_request_input_mismatch_refuses_before_reader_binding_or_output_admission(self):
        O = importlib.import_module(P + ".chat_output_custody")
        worker = SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            _active_request_lock=threading.RLock(), _active_request=("chat", "actual-original-request"))
        scope = O.issue_chat_output_request(worker, self.brain, "actual-original-request",
            turn_id=self.context["turn_id"], input_sha256=self.context["input_sha256"])
        self.addCleanup(scope.leave)
        reader = scope.prepare_source_reader()
        self.context["input_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "root/input/source tuple"):
            C.capture_chat_finalization_cursor(self.brain, self.context)
        self.assertIsNone(reader._cursor)
        self.assertNotIn("_native_chat_finalization_cursor", self.brain.__dict__)
        self.assertIsNone(scope.permit)

    def test_saved_finalization_rejects_extra_context_fields_before_baseline_admission(self):
        cursor = self.capture()
        restored = C.NativeChatFinalizationCursor.from_record(cursor.record()); self.addCleanup(restored.close)
        context = {key: value for key, value in self.context.items() if key != "before_parameters"}
        continuation = {"format": "omni-chat-finalization-continuation", "version": 1,
            "phase": C.PHASE, "generationElapsedSeconds": 0.}
        manifest = {"phase": C.PHASE, "frontier": {"phase": C.FRONTIER}}
        for key, value in (("before_parameters", None), ("unknownContext", "unused")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "canonical completed"):
                C.require_finalization_payload(restored, {**context, key: value}, manifest, continuation)

    def test_local_or_failed_participant_cannot_use_plain_save_without_actual_root_phase(self):
        cursor = self.capture()
        cursor._state = "local"
        with self.assertRaisesRegex(RuntimeError, "actual root finalization phase"):
            C.require_finalization_save_boundary(self.brain)
        cursor._state = "failed"
        with self.assertRaisesRegex(RuntimeError, "must remain retained"):
            C.require_finalization_save_boundary(self.brain)

    def test_direct_cpu_raw_integrity_and_unqualified_non_cpu_metadata_are_not_conflated(self):
        cursor = self.capture()
        self.assertIs(cursor.require_prepared_source_integrity(), cursor)
        cursor.close()
        # Meta is a zero-payload structural counterexample, NOT a GPU run.
        # It demonstrates that merely hashing device geometry cannot issue
        # unchanged-device-byte pressure custody or silently select CPU.
        self.context["cue"] = torch.empty((1, 2), device="meta")
        retained = C.capture_chat_finalization_cursor(self.brain, self.context)
        self.addCleanup(retained.close)
        reader = importlib.import_module(P + ".chat_finalization_tensor_reader")
        with self.assertRaises(reader.FinalizationReadNotQualified) as caught:
            retained.require_prepared_source_integrity()
        self.assertIs(caught.exception.retirement_owner, retained)
        self.assertFalse(caught.exception.data["sourcePreserved"])
        self.assertTrue(caught.exception.data["originalOwnerRetained"])
        self.assertIs(self.brain._native_chat_finalization_cursor, retained)


class ActualFinalizationRetryCases(unittest.TestCase):
    def setUp(self):
        self.body = importlib.import_module("test_ultra_inherited_finalization")
        for owner in (B.AdaptiveBrain, M.OmniDecoder):
            guard = patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden"))
            guard.start(); self.addCleanup(guard.stop)
        self.case = self.body.UltraInheritedFinalizationBody(
            methodName="test_actual_native_generated_bytes_finalize_into_same_accepted_owner_and_exact_turn_receipt")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)

    def test_actual_same_finisher_retains_generated_context_on_predecode_pressure_and_retries_without_neural_draw(self):
        brain, context, generated, _owner = self.case.fixture()
        output = importlib.import_module(P + ".chat_output_custody")
        count, before_replay = brain.counters["inference_count"], brain.replay.checkpoint()
        source = generated.clone()
        observed_saves = []
        brain.save = lambda: observed_saves.append(len(brain.completed_chat_turns))
        reserve, refusals = brain.resource_policy.reserve_ram, []
        def deny(size, purpose, *args, **kwargs):
            if purpose == "ordinary full-output predecode materialization" and not refusals:
                refusals.append(True)
                raise fixture.O.NeuralStateResourcePause("injected output admission", {"paused": True, "recoverable": True})
            return reserve(size, purpose, *args, **kwargs)
        with patch.object(brain.resource_policy, "reserve_ram", deny), \
                patch.object(self.body.components.single.N.OmniDecoder, "generate", side_effect=AssertionError("output retry must not generate")), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("global RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG restore")):
            with self.assertRaises(output.ChatOutputMaterializationPending) as caught:
                self.body.B.AdaptiveBrain._finish_chat_continuation(brain, context)
            cursor = caught.exception.finalization_cursor
            self.addCleanup(cursor.close)
            self.assertIs(type(cursor), C.NativeChatFinalizationCursor)
            self.assertIs(cursor.context, context)
            self.assertIs(cursor.generated, generated)
            self.assertTrue(torch.equal(generated, source))
            self.assertEqual(brain.counters["inference_count"], count)
            self.assertEqual(brain.replay.checkpoint(), before_replay)
            self.assertEqual(brain.completed_chat_turns, [])
            result = cursor.finish()
        self.assertTrue(result["turnCommitted"])
        self.assertEqual(brain.counters["inference_count"], count + 1)
        self.assertEqual(len(brain.completed_chat_turns), 1)
        self.assertEqual(result["text"], brain.tokenizer.decode(generated[0, context["prompt_ids"].shape[1]:].tolist()).strip())
        self.assertTrue(torch.equal(generated, source))
        self.assertEqual(observed_saves, [1])

    def test_real_diagnostic_call_transfers_open_baseline_until_same_finisher_not_ambient_lifetime(self):
        brain, context, _generated, _owner = self.case.fixture()
        D = importlib.import_module(P + ".parameter_diagnostics")
        output = importlib.import_module(P + ".chat_output_custody")
        context["before_parameters"].close()
        saves = []
        brain.save = lambda: saves.append(True)  # Explicit observed-save endpoint, NOT Complete/CAS proof.
        reserve = brain.resource_policy.reserve_ram
        def deny(size, purpose, *args, **kwargs):
            if purpose == "ordinary full-output predecode materialization":
                raise fixture.O.NeuralStateResourcePause("controlled finished output pressure", {"paused": True})
            return reserve(size, purpose, *args, **kwargs)
        @D.diagnostic_call
        def actual_call():
            context["before_parameters"] = brain._parameter_copy()
            return B.AdaptiveBrain._finish_chat_continuation(brain, context)
        with patch.object(brain.resource_policy, "reserve_ram", deny):
            with self.assertRaises(output.ChatOutputMaterializationPending) as caught: actual_call()
        cursor, journal = caught.exception.finalization_cursor, context["before_parameters"]
        self.addCleanup(cursor.close)
        self.assertFalse(journal.closed)
        self.assertNotIn(id(journal), D.active_diagnostic_scopes())
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("global RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG restore")), \
                patch.object(brain.decoder.embedding, "forward", side_effect=AssertionError("must not run neural generation")):
            result = cursor.finish()
        self.assertTrue(result["turnCommitted"])
        self.assertTrue(journal.closed)
        self.assertEqual(saves, [True])

    def test_actual_done_cooperative_branch_output_pressure_preserves_result_and_search_grant_without_reroll(self):
        brain, context, _generated, _owner = self.case.fixture(initial_generation=False)
        coop = importlib.import_module(P + ".cooperative_generation")
        best = importlib.import_module(P + ".best_work")
        output = importlib.import_module(P + ".chat_output_custody")
        prompt, opened, release_calls = context["prompt_ids"], [], []
        grant = brain.resource_policy.reserve_ram(131072, "same actual private search output grant")
        self.addCleanup(grant.release)
        releases = []
        def release():
            grant.release(); release_calls.append(True)
        def start(specification, row=None):
            session = coop.CooperativeNativeGeneration(brain.decoder, prompt,
                max_new_tokens=1, temperature=specification.temperature, top_k=1, seed=specification.seed,
                noise=0., printable_only=True, use_cache=False,
                **({"restored": row["session"]} if row is not None else {}))
            opened.append(session); self.addCleanup(session.close)
            return session, {}, releases.pop() if row is not None else release
        def finish(_specification, session, _metadata):
            with output.chat_branch_output_materialization(brain, session, prompt_length=prompt.shape[1]) as permit:
                candidate = {"tensor": session.result[0], "text": brain.tokenizer.decode(session.result[0][0, prompt.shape[1]:].tolist())}
                permit.materialized(candidate)
                return candidate
        def freeze(_specification, session, metadata):
            return {"session": session.freeze(), "metadata": metadata}
        options = dict(seed=7, ordinary_temperature=.65, normalized_entropy=0., exploration_budget=1,
            start=start, finish=finish, cancelled=lambda: False, steered=lambda: False, freeze=freeze)
        reserve = brain.resource_policy.reserve_ram
        def deny(size, purpose, *args, **kwargs):
            if purpose == "Best Pick full candidate output materialization":
                raise fixture.O.NeuralStateResourcePause("controlled branch output pressure", {"paused": True})
            return reserve(size, purpose, *args, **kwargs)
        with patch.object(brain.resource_policy, "reserve_ram", deny):
            with self.assertRaises(best.BestWorkSearchPaused) as caught: best.run_best_work(**options)
        paused = caught.exception
        self.addCleanup(paused.close)
        result_tensor = opened[0].result[0]
        self.assertTrue(opened[0].done and opened[0].closed)
        self.assertIs(paused.branches[0]["session"]["result"][0], result_tensor)
        self.assertEqual(release_calls, [])
        releases[:] = paused.take_releases()
        with patch.object(brain.decoder.embedding, "forward", side_effect=AssertionError("done branch must not reroll")):
            result = best.run_best_work(**options, restored={"scheduler": paused.scheduler, "branches": paused.branches})
        self.assertIs(result["candidates"][0]["tensor"], result_tensor)
        self.assertEqual(release_calls, [True])

    def test_actual_store_and_brain_finalization_dispatch_with_inert_authoritative_endpoints_never_decode_prefix_or_generate(self):
        """Method integration, NOT a selected Complete-parent/CAS proof.

        Codec bytes, read-only source guard, real baseline and real finisher
        execute. Selected-parent/compatibility/journal-import endpoints are
        deliberately inert here; the expensive saved-parent qualifier stays
        separate and cannot be inferred from this boundary control.
        """
        brain, context, _generated, _owner = self.case.fixture()
        E = importlib.import_module(P + ".execution_checkpoint")
        codec = importlib.import_module(P + ".execution_state_codec")
        O = importlib.import_module(P + ".chat_output_custody")
        D = importlib.import_module(P + ".parameter_diagnostics")
        feedback = importlib.import_module(P + ".best_work_feedback")
        worker = SimpleNamespace(worker_role="neural", brains={brain.brain_id: brain},
            _active_request_lock=threading.RLock(), _active_request=("resume_chat", "original-finished-request"))
        scope = O.issue_chat_output_request(worker, brain, "original-finished-request",
            turn_id=context["turn_id"], input_sha256=context["input_sha256"])
        self.addCleanup(lambda: scope.leave() if scope.active else None)
        scope.prepare_source_reader()
        brain.working_attention_pager = None  # This actual tiny fixture retains no paged attention.
        feedback.defer_best_work_feedback(brain)
        cursor = C.capture_chat_finalization_cursor(brain, context)
        continuation = cursor.continuation()
        brain._owned_activity_clock().pause()
        store = E.ExecutionCheckpointStore(brain.engine_path, brain.brain_id, policy=brain.resource_policy)
        directory = store._root(create=True) / ("b" * 32); directory.mkdir()
        writer = codec.ExecutionStateWriter(directory, policy=brain.resource_policy)
        payload = writer.encode({"context": {key: value for key, value in context.items() if key != "before_parameters"},
            "cursor": cursor, "continuation": continuation,
            "privateRngOwner": self.body.CHECKPOINT.private_rng_marker(brain.brain_id),
            "activityClock": brain._owned_activity_clock().snapshot()})
        input_length, sampled = cursor.input_length, cursor.generated.shape[1] - cursor.input_length
        manifest = {"brainId": brain.brain_id, "checkpointId": "b" * 32, "version": 3,
            "format": store.format, "status": "suspended", "bindingId": "c" * 64, "backend": str(brain.device),
            "phase": C.PHASE, "files": writer.files, "payload": payload,
            "frontier": {"phase": C.FRONTIER, "turnId": cursor.turn_id, "inputSha256": cursor.input_sha256,
                "sampledTokens": sampled, "publishedTokens": 0, "lastStreamSequence": 0},
            "presentation": {"input": context["clean"], "publishedText": ""},
            "journal": {"manifestSha256": "d" * 64}}
        cursor.close(); scope.leave()
        # Drop the old process-local bit; only the encoded cursor may restore it.
        del brain.__dict__["_pending_best_work_end_feedback"]
        prepared_journal = brain._parameter_copy(); self.addCleanup(prepared_journal.close)
        readers, calls = [], []
        real_reader_init = codec.ExecutionStateReader.__init__
        def reader_init(reader, *args, **kwargs):
            real_reader_init(reader, *args, **kwargs); readers.append(reader)
        generated_file = dict(dict(payload["entries"])["context"]["entries"])["generated"]["file"]
        def baseline_import(*_args, **_kwargs):
            original = readers[-1]._values[generated_file]
            with self.assertRaisesRegex(RuntimeError, "read-only"):
                original.data.fill_(88)
            with brain.resource_policy.reserve_ram(8192, "controlled finalization baseline admission"):
                calls.append(True)
            return prepared_journal
        with patch.object(store, "current", return_value=manifest), \
                patch.object(store, "require_supported_frontier", return_value=manifest), \
                patch.object(E, "binding_for", return_value=manifest["bindingId"]), \
                patch.object(codec.ExecutionStateReader, "__init__", reader_init), \
                patch.object(D.ParameterDeltaJournal, "from_resume_state", side_effect=baseline_import), \
                patch.object(brain.tokenizer, "decode", side_effect=AssertionError("no full prefix materialization on restore")):
            _value, restored, reader = store.restore(brain, manifest["checkpointId"])
        self.addCleanup(reader.close)
        finalizer = restored["cursor"]
        self.addCleanup(finalizer.close)
        self.assertEqual(calls, [True])
        self.assertIs(finalizer.context, restored["context"])
        self.assertIs(finalizer.generated, restored["context"]["generated"])
        self.assertNotIn(finalizer, reader._owners)
        finalizer.require_verified_restoration(brain)
        self.assertEqual(finalizer.restore_origin_record()["originalRequestId"], "original-finished-request")
        self.assertFalse(feedback.has_pending_best_work_feedback(brain))
        saves = []
        brain.save = lambda: saves.append(True)  # Observed endpoint only.
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("global RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG restore")), \
                patch.object(brain.decoder.embedding, "forward", side_effect=AssertionError("finalization must not generate")):
            result = B.AdaptiveBrain.resume_chat(brain, restored)
        self.assertTrue(result["turnCommitted"])
        self.assertTrue(feedback.has_pending_best_work_feedback(brain))
        self.assertEqual(saves, [True])
        self.assertEqual(input_length, restored["context"]["prompt_ids"].shape[1])


if __name__ == "__main__": unittest.main()
