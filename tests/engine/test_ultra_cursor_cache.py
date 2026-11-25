"""Actual tiny cached operators and strict cursor transport, no brain ctor.

Reused setup/helpers were inspected in full. No capsule producer, saved reply,
whole-brain load/training or device qualification is claimed by these checks.
"""
import ast
import importlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import test_ultra_inherited_finalization as fixture


P = fixture.P
R = importlib.import_module(P + ".ultra_native_cortical_runtime")
GI = importlib.import_module(P + ".generation_invocation")
G = importlib.import_module(P + ".generation_cursor")
S = importlib.import_module(P + ".ultra_execution_sources")
CC = importlib.import_module(P + ".ultra_cursor_cache")
WP = importlib.import_module(P + ".working_attention_paging")
COOP = importlib.import_module(P + ".cooperative_generation")
FORWARD = importlib.import_module(P + ".generation_forward")


class UltraCapturedCacheCases(unittest.TestCase):
    def setUp(self):
        self.body = fixture.UltraInheritedFinalizationBody(
            methodName="test_actual_native_generated_bytes_finalize_into_same_accepted_owner_and_exact_turn_receipt")
        self.body.setUp(); self.addCleanup(self.body.doCleanups)
        self.brain, _context, _generated, _owner = self.body.fixture(initial_generation=False)
        self.decoder = self.brain.decoder
        self.pager = WP.WorkingAttentionPager(self.body.case.root / "captured-cache-pages",
            resident_budget_bytes=0, scratch_budget_bytes=2 * fixture.components.O.MIB,
            device_tile_budget_bytes=65536, resource_policy=self.body.case.policy, page_tokens=2)
        self.addCleanup(self.pager.close)
        self.decoder.working_attention_pager = self.pager
        self.frame = GI.GenerationInvocation((("decoder", self.decoder),))
        self.addCleanup(self.frame.close_ultra_activity)
        self.window = torch.tensor([[1, 2]])
        with self.frame.activate(), torch.no_grad():
            self.activity = R.invocation_activity(self.decoder)
            self.activity.prepare(self.window, generated_length=2, window_start=0)
            _logits, self.cache = self.decoder._generation_step(self.window, None, None)
        self.addCleanup(self.cache.close)

    def capture(self, memory_bias=None):
        private = torch.Generator(device="cpu").manual_seed(17)
        with self.frame.activate(), torch.no_grad():
            cursor = G.NativeGenerationCursor.capture(generated=self.window, input_length=2,
                memory_bias=memory_bias, cache=self.cache, entropies=[], generator=private, text_boundaries=None,
                last_text_boundary=2, emission_start=2, token_budget=2,
                options={"context_capacity": 16, "token_budget": 2}, decoder=self.decoder)
        self.addCleanup(cursor.close)
        return cursor

    def ready_session(self, cursor):
        # Assemble only the already parked pre-compute control owner. Its
        # input and cursor use separately owned genuine native page caches.
        session = object.__new__(COOP.CooperativeNativeGeneration)
        session.decoder, session.invocation = self.decoder, self.frame
        session.closed = session.done = False
        session.concurrent_metadata_safe = True
        session.iterator = session.suspended_cursor = session.result = None
        session.cache_owner, session._frontier_owner = [self.cache], [cursor]
        session.log_probabilities = []
        with self.frame.activate():
            request = FORWARD.NativeForwardRequest(self.decoder, self.window, None, self.cache, use_cache=True)
        session.pending_forward = request
        self.addCleanup(session.close)
        return session, request

    def test_closed_ready_session_retires_only_its_discarded_ultra_cow_cache(self):
        cursor = self.capture()
        session, request = self.ready_session(cursor)
        original = self.cache.workspace[0].queries
        copied = cursor.cache.workspace[0].queries
        self.assertIsNot(original, copied)
        self.assertIsInstance(original, WP.SavedActivityTensor)
        self.assertIsInstance(copied, WP.SavedActivityTensor)
        self.assertTrue(copied.pages)
        retained_activity = cursor.ultra_activity

        session.close()

        self.assertTrue(original._closed)
        self.assertTrue(copied._closed)
        self.assertIsNone(cursor.cache)
        self.assertIsNone(session._frontier_owner[0])
        self.assertTrue(retained_activity._closed)
        self.assertTrue(request.closed)
        self.assertFalse(request.done)

    def test_freeze_of_ready_ultra_session_retires_live_cache_not_handed_off_cow_cache(self):
        cursor = self.capture()
        session, request = self.ready_session(cursor)
        original = self.cache.workspace[0].queries
        copied = cursor.cache.workspace[0].queries
        self.assertIsNot(original, copied)
        self.assertIsInstance(original, WP.SavedActivityTensor)
        self.assertIsInstance(copied, WP.SavedActivityTensor)
        transported = cursor.cache
        captured = session.freeze()
        self.addCleanup(GI.close_generation_snapshot, captured["invocation"])

        self.assertTrue(original._closed)
        self.assertFalse(copied._closed)
        self.assertIs(captured["cursor"], cursor)
        self.assertIs(cursor.cache, transported)
        self.assertIs(cursor.cache._ultra_cortical_activity, cursor.ultra_activity)
        self.assertTrue(copied.pages)
        self.assertIsNone(session.cache_owner[0])
        self.assertTrue(request.closed)
        self.assertFalse(request.done)

    def test_discarded_ultra_frontier_keeps_failed_cache_retirement_behind_same_stop(self):
        cursor = self.capture()
        session, request = self.ready_session(cursor)
        original = self.cache.workspace[0].queries
        cache = cursor.cache
        copied = cache.workspace[0].queries
        raw = copied._fork_meta_lease
        self.assertIsNotNone(raw)
        stopped = InterruptedError("discarded workspace lease was not acknowledged")

        class Refusal:
            attempts = 0
            def release(self):
                self.attempts += 1
                if self.attempts == 1: raise stopped
                raw.release()

        ack = Refusal()
        copied._fork_meta_lease = ack
        with self.assertRaises(InterruptedError) as refused:
            session.close()
        self.assertIs(refused.exception, stopped)
        self.assertIs(session._frontier_owner[0], cursor)
        self.assertIs(cursor.cache, cache)
        self.assertIs(copied._fork_meta_lease, ack)
        self.assertFalse(copied._closed)
        self.assertFalse(cursor.ultra_activity._closed)
        self.assertTrue(original._closed)
        self.assertTrue(request.closed)
        self.assertFalse(session.closed)

        session.close()
        session.close()
        self.assertEqual(ack.attempts, 2)
        self.assertTrue(copied._closed)
        self.assertIsNone(copied._fork_meta_lease)
        self.assertIsNone(session._frontier_owner[0])

    def test_superseded_ultra_frontier_closes_cow_before_next_capture_without_touching_live_cache(self):
        cursor = self.capture()
        obsolete = cursor.cache.workspace[0].queries
        original = self.cache.workspace[0].queries
        before = S.fingerprint(self.cache)
        state = dict(_frontier_owner=[cursor], generated=self.window, input_ids=self.window,
            memory_bias=None, inference_cache=self.cache, entropies=[],
            generator=torch.Generator(device="cpu").manual_seed(17), text_boundaries=None,
            last_text_boundary=2, emission_start=2, token_budget=2,
            sampling_options={"context_capacity": 16, "token_budget": 2}, self=self.decoder,
            resumed_conditioning=None, window_start=0, exact_context_tokens=None,
            exact_context_proof=None, NativeGenerationCursor=G.NativeGenerationCursor)
        # Execute only the literal pre-forward owner publication block, not a
        # second decoder forward or a generated reply.
        source = Path(G.__file__).with_name("model.py")
        syntax = ast.parse(source.read_text(encoding="utf-8"))
        block = next(node for node in ast.walk(syntax) if isinstance(node, ast.If)
            and ast.unparse(node.test) == "_frontier_owner is not None")
        code = compile(ast.Module(body=[block], type_ignores=[]), str(source), "exec")
        with self.frame.activate(), torch.no_grad(): exec(code, state)
        next_cursor = state["_frontier_owner"][0]
        self.addCleanup(next_cursor.close)

        self.assertTrue(obsolete._closed)
        self.assertIsNone(cursor.cache)
        self.assertIsNot(next_cursor, cursor)
        self.assertIsNot(next_cursor.cache, self.cache)
        self.assertFalse(original._closed)
        self.assertIs(self.cache._ultra_cortical_activity, self.activity)
        self.assertEqual(S.fingerprint(self.cache), before)

    def test_actual_cached_capture_owns_cow_containers_and_one_activity_without_mutating_live_cache(self):
        self.assertIs(self.cache._ultra_cortical_activity, self.activity)
        before = S.fingerprint(self.cache)
        cursor = self.capture()
        self.assertIsNot(cursor.cache, self.cache)
        self.assertIsNot(cursor.ultra_activity, self.activity)
        self.assertIs(cursor.cache._ultra_cortical_activity, cursor.ultra_activity)
        self.assertIs(self.cache._ultra_cortical_activity, self.activity)
        self.assertEqual(S.fingerprint(self.cache), before)
        self.assertIsNot(cursor.cache.workspace, self.cache.workspace)
        self.assertIsNot(cursor.cache.workspace[0], self.cache.workspace[0])
        self.assertTrue(tuple(S.tensor_leaves(cursor)))
        self.assertTrue(S.fingerprint(cursor))
        cursor.close()
        self.assertEqual(S.fingerprint(self.cache), before)
        # Closing the private snapshot did not close live retained pages or
        # consume the next actual external token on the caller's activity.
        window = torch.tensor([[1, 2, 3]])
        with self.frame.activate(), torch.no_grad():
            self.activity.prepare(window, generated_length=3, window_start=0)
            _logits, continued = self.decoder._generation_step(window, None, self.cache)
        self.addCleanup(continued.close)
        self.assertEqual(continued.length, 3)
        self.assertTrue(all(session.frontier == 3 for session in self.activity.sessions.values()))

    def test_foreign_alias_and_unknown_cache_fields_refuse_instead_of_ignoring_activity(self):
        cursor = self.capture()
        original = cursor.cache._ultra_cortical_activity
        other = R.UltraGenerationActivity(self.decoder)
        self.addCleanup(other.close)
        for value in (None, object(), other):
            with self.subTest(alias_type=type(value).__name__):
                cursor.cache._ultra_cortical_activity = value
                with self.assertRaisesRegex(ValueError, "transport alias"):
                    tuple(S.tensor_leaves(cursor))
        cursor.cache._ultra_cortical_activity = original
        cursor.cache.unregistered_hidden = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "unknown or missing declared"):
            S.fingerprint(cursor)
        del cursor.cache.unregistered_hidden
        self.assertTrue(S.fingerprint(cursor))
        # A genuinely typed but foreign live-cache alias also cannot become
        # a private snapshot merely because it has the right Python class.
        self.cache._ultra_cortical_activity = other
        with self.assertRaisesRegex(ValueError, "another cursor or source frontier"):
            self.capture()
        self.cache._ultra_cortical_activity = self.activity

    def test_cache_snapshot_admission_failure_preserves_live_alias_pages_and_frontier(self):
        before = S.fingerprint(self.cache)
        original = self.body.case.policy.reserve_ram
        def reserve(size, purpose):
            if purpose == "Ultra retained cursor cache COW metadata/activity":
                raise OSError("fixture COW metadata admission refused")
            return original(size, purpose)
        with patch.object(self.body.case.policy, "reserve_ram", side_effect=reserve):
            with self.assertRaisesRegex(OSError, "COW metadata admission refused"):
                self.capture()
        self.assertEqual(S.fingerprint(self.cache), before)
        self.assertIs(self.cache._ultra_cortical_activity, self.activity)
        self.assertFalse(self.activity._closed)
        self.assertTrue(all(session.frontier == 2 for session in self.activity.sessions.values()))

    def test_capture_quota_callback_cannot_reenter_live_activity_or_close_its_cache_source(self):
        original = self.body.case.policy.reserve_ram
        attempts = []
        def reserve(size, purpose):
            if purpose == "Ultra retained cursor cache COW metadata/activity":
                with self.assertRaisesRegex(RuntimeError, "recursively reenter"):
                    self.activity.close()
                attempts.append(purpose)
            return original(size, purpose)
        with patch.object(self.body.case.policy, "reserve_ram", side_effect=reserve):
            cursor = self.capture()
        self.assertTrue(attempts)
        self.assertIs(self.cache._ultra_cortical_activity, self.activity)
        self.assertFalse(self.activity._closed)
        self.assertIs(cursor.cache._ultra_cortical_activity, cursor.ultra_activity)

    def test_capture_release_fault_retains_private_cache_cleanup_and_preserves_live_pages(self):
        original = self.body.case.policy.reserve_ram
        controls = self.decoder._ultra_cortical_region.control_owner
        before = S.fingerprint(self.cache)
        faults = {"active": True}
        class FaultLease:
            def __init__(self, lease): self.lease = lease
            def mark_allocated(self, size): self.lease.mark_allocated(size)
            def release(self):
                if faults["active"]: raise OSError("fixture cursor cache release ACK lost")
                self.lease.release()
        def reserve(size, purpose):
            lease = original(size, purpose)
            return FaultLease(lease) if purpose == "Ultra retained cursor cache COW metadata/activity" else lease
        try:
            with patch.object(self.body.case.policy, "reserve_ram", side_effect=reserve):
                with self.assertRaises(R.UltraTemporalCleanupError) as refused:
                    self.capture()
            self.assertFalse(refused.exception.committed)
            self.assertIs(refused.exception.retirement_owner, controls)
            self.assertGreater(controls.pending_retirements, 0)
            self.assertEqual(S.fingerprint(self.cache), before)
            self.assertFalse(self.activity._closed)
        finally:
            faults["active"] = False
            controls.retry_cleanup()
        self.assertEqual(controls.pending_retirements, 0)
        self.assertEqual(S.fingerprint(self.cache), before)

    def test_cache_tree_cannot_be_relabelled_as_a_different_registered_decoder_geometry(self):
        cursor = self.capture()
        original = cursor.cache.hidden_sum
        cursor.cache.hidden_sum = torch.zeros(1, original.shape[1] + 1)
        with self.assertRaisesRegex(ValueError, "original decoder geometry"):
            tuple(S.tensor_leaves(cursor))
        cursor.cache.hidden_sum = original
        connected = importlib.import_module(P + ".connected_regions")._ConnectedInferenceCache
        fake = connected(2, (), [[]], [[]], [(torch.zeros(1),) * 3], [torch.zeros(1, 1)], [cursor.cache])
        fake._ultra_cortical_activity = cursor.ultra_activity
        actual = cursor.cache
        try:
            cursor.cache = fake
            with self.assertRaisesRegex(ValueError, "actual decoder owner"):
                tuple(S.tensor_leaves(cursor))
        finally: cursor.cache = actual

    def test_actual_conditioned_cache_signature_admits_only_declared_device_dtype_atoms(self):
        cue = torch.zeros(1, self.decoder.config.d_model)
        self.cache.close()
        with self.frame.activate(), torch.no_grad():
            self.activity.prepare(self.window, generated_length=2, window_start=0)
            _logits, self.cache = self.decoder._generation_step(self.window, cue, None)
        self.addCleanup(self.cache.close)
        cursor = self.capture(memory_bias=cue)
        self.assertIs(cursor.cache._ultra_cortical_activity, cursor.ultra_activity)
        self.assertTrue(tuple(S.tensor_leaves(cursor)))
        self.assertTrue(S.fingerprint(cursor))
        # A dtype/device is observed ONLY in the declared derived signature,
        # never accepted as arbitrary context/options or silently serialized.
        with self.assertRaisesRegex(ValueError, "unmapped exact cursor field"):
            S.fingerprint({"unregistered": torch.device("cpu")})
        original = cursor.cache.signature
        cursor.cache.signature = (object(),)
        with self.assertRaisesRegex(ValueError, "unknown typed atom"):
            S.fingerprint(cursor)
        cursor.cache.signature = original


class BorrowedPreForwardCursorCases(unittest.TestCase):
    """Ownership controls only; no model fixture or forward."""

    def cursor(self, cache):
        return G.NativeGenerationCursor(None, 1, None, cache, [], None, None, 1, 1, 1, {}, {})

    def test_ordinary_and_standard_frontier_retirement_never_closes_borrowed_live_cache(self):
        def forbidden(): self.fail("a borrowed live cache was retired by the old cursor")
        cache = SimpleNamespace(close=forbidden)
        for field in (None, "standard_activity", "connected_standard_activity"):
            with self.subTest(field=field):
                cursor = self.cursor(cache)
                retired = []
                if field is not None: setattr(cursor, field, SimpleNamespace(close=lambda: retired.append(field)))
                self.assertFalse(cursor.retire_discarded_forward_snapshot(cache))
                self.assertIs(cursor.cache, cache)
                self.assertEqual(retired, [] if field is None else [field])
                if field is not None: self.assertFalse(hasattr(cursor, field))

    def test_freeze_still_hands_off_the_same_live_aliased_cache(self):
        def forbidden(): self.fail("the cursor's exported live cache was retired by its session")
        cache = SimpleNamespace(close=forbidden)
        cursor = self.cursor(cache)
        session = object.__new__(COOP.CooperativeNativeGeneration)
        session.closed = session.done = False
        session.concurrent_metadata_safe = True
        session.iterator = session.suspended_cursor = session.result = None
        session.cache_owner, session._frontier_owner = [cache], [cursor]
        session.invocation = GI.GenerationInvocation(())
        session.log_probabilities = []
        retired = []
        session.pending_forward = SimpleNamespace(running=False, done=False, close=lambda: retired.append("request"))

        frozen = session.freeze()

        self.assertTrue(session.closed)
        self.assertIsNone(session.cache_owner[0])
        self.assertIs(frozen["cursor"], cursor)
        self.assertIs(cursor.cache, cache)
        self.assertEqual(retired, ["request"])


class ActualChatSourceClosure(unittest.TestCase):
    def test_actual_chat_suspension_has_a_closed_conditioned_cursor_context_and_continuation_source(self):
        body = fixture.UltraInheritedFinalizationBody(
            methodName="test_actual_native_generated_bytes_finalize_into_same_accepted_owner_and_exact_turn_receipt")
        body.setUp(); self.addCleanup(body.doCleanups)
        brain, initial, _generated, _owner = body.fixture(initial_generation=False, with_chat_heads=True)
        brain.config.best_work_enabled = False
        brain.working_memory, brain.workspace_items = [], []
        brain.modality_training, brain.installed_modality_packs = {}, {}
        brain.accepted_chat_inputs = [dict(initial["admitted_input"], committed=True,
            createdAt="2026-10-29T00:00:00Z")]
        emitted, captured = [], []
        def stream(kind, value):
            if kind == "token": emitted.append(value["delta"])
        def suspend(context, cursor, continuation):
            tree = {"cursor": cursor, "context": {key: value for key, value in context.items()
                if key != "before_parameters"}, "continuation": continuation}
            self.assertTrue(tuple(S.tensor_leaves(tree)))
            captured.append(S.fingerprint(tree))
            return {"suspended": True, "sourceClosureChecked": True}
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("global RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG restore")):
            result = fixture.B.AdaptiveBrain.chat(brain, "a", max_new_tokens=2, seed=17,
                turn_id=initial["turn_id"], tool_schemas=[], cancel_check=lambda: False,
                stream_callback=stream, suspension_check=lambda: bool(emitted), suspend_callback=suspend)
        self.assertTrue(result["sourceClosureChecked"])
        self.assertEqual(len(captured), 1)
        self.assertEqual(len(brain.completed_chat_turns), 0)


if __name__ == "__main__": unittest.main()
