"""Real ordinary generator/control boundaries with raw inert operators only."""
from __future__ import annotations

import ast
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
import importlib
import sys
import threading
import types
import unittest
from unittest.mock import patch

import torch

from . import test_cached_decoder_boundaries as LOOP
from . import test_exact_prefix_reuse as B
from . import test_persistent_prefix_reuse as DISK
from . import test_prefix_feature_bank as FEATURES
from . import test_connected_prefix_persistence as CONNECTED


P, D = B.P, DISK.D
REPLY = importlib.import_module(B.PACKAGE + ".reply_execution_planner")
CURSOR = importlib.import_module(B.PACKAGE + ".generation_cursor")
WAIT = importlib.import_module(B.PACKAGE + ".ponder_frontier")
ACCELERATION = importlib.import_module(B.PACKAGE + ".acceleration")


def actual_generation_methods():
    def ordinary_hook(_decoder, *, fallback, **_kwargs): return fallback()
    module = types.ModuleType(B.PACKAGE + ".ordinary_actual_loop")
    sys.modules[module.__name__] = module
    fixture_globals = vars(module)
    fixture_globals.update(torch=torch, Mapping=Mapping, nullcontext=nullcontext,
        WorkingAttentionCancelled=B.C.PAGER.WorkingAttentionCancelled,
        NativeGenerationSuspended=CURSOR.NativeGenerationSuspended,
        NativeActivitySuspended=WAIT.NativeActivitySuspended,
        NativeGenerationCursor=CURSOR.NativeGenerationCursor,
        validate_exact_memory_context=CURSOR.validate_exact_memory_context,
        sample_native_token=LOOP.SAMPLER.sample_native_token,
        cached_sampling_operation=ordinary_hook)
    namespace = LOOP.methods("omni_core/model.py", "OmniDecoder",
        {"generate", "_generate_scoped", "_generate_scoped_iter"}, fixture_globals)
    namespace.update(__name__=B.PACKAGE + ".ordinary_actual_loop", __package__=B.PACKAGE,
        world_callback=REPLY.world_callback, dispatch_reply_sample=REPLY.dispatch_reply_sample)
    for value in namespace.values():
        if type(value) is types.FunctionType and value.__globals__ is namespace:
            value.__module__ = namespace["__name__"]
    # Like the production model footer, the extracted source registers its
    # own original definition before any live prefix proof takes place.
    assert P._install_helper_definitions(namespace, P._helper_definitions(namespace))
    return namespace


ACTUAL = actual_generation_methods()


class TinyOrdinaryOwner(B.TinyRawOwner):
    """No learned tensors, native domain, Brain or OmniDecoder construction."""
    generate = ACTUAL["generate"]
    _generate_scoped = ACTUAL["_generate_scoped"]
    _generate_scoped_iter = ACTUAL["_generate_scoped_iter"]
    _generate_scoped_iter_impl = ACTUAL["_generate_scoped_iter_impl"]
    def eval(self): self.training = False; return self
    def _generation_step(self, window, cue, cache):
        self.seen.append(P.current_prefix_invocation(self, window, cue))
        if self.fail_forward: raise InterruptedError("inert Stop in original forward")
        return self._generation_step_bounded(window, cue, cache)
    def language_head(self, hidden):
        self.readout_calls += 1
        values = torch.arange(260, dtype=hidden.dtype).reshape(1, 1, -1)
        return values + hidden.sum(-1, keepdim=True) * .001


P._register_canonical_pure(TinyOrdinaryOwner)
# The pager fixture extracts this exact native class rather than importing its
# module footer. Apply the same explicit constructor-free fixture registration.
P._register_canonical_pure(B.C.PAGER.WorkingAttentionPager)


class OrdinaryPrefixInvocationCases(unittest.TestCase):
    def setUp(self):
        DISK.DurablePurePrefixCases.setUp(self)
        # This raw unmerged fixture intentionally has no learned model shell.
        # The actual topology detector still runs its ordinary negative test.
        connected = types.ModuleType(B.PACKAGE + ".connected_regions")
        connected.ConnectedOmniDecoder = type("UnconstructedConnectedType", (), {})
        self.enterContext(patch.dict(sys.modules, {connected.__name__: connected}))
        self.enterContext(patch.object(sys.modules[B.PACKAGE], "connected_regions", connected, create=True))
        self.decoder = TinyOrdinaryOwner(self.pager)
        self.decoder.clock = self.decoder.blocks[0].clock = self.clock
        self.decoder.seen, self.decoder.fail_forward = [], False
        self.brain.decoder = self.decoder
        self.activity, self.tokens, self.controls = [], [], []
    def tearDown(self): DISK.DurablePurePrefixCases.tearDown(self)

    def resolve(self, decoder, window, cue, signature):
        # Only the domain-specific learned-operator shell is inert here. The
        # original loop's private capability and all common source/Store/COW
        # logic are real, and a nonexistent/copied capability cannot proceed.
        request = P.current_prefix_invocation(decoder, window, cue)
        if request is None or request.signature != signature: return None
        resolved = B.ExactPrefixReuseCases.resolve(self, decoder, window, cue, signature)
        if resolved is not None:
            resolved[1].request = request
            resolved[1].entry_overhead_ns = request.overhead_ns
        return resolved

    def generate(self, *, scope=True, **kwargs):
        def activity(state, step, entropy):
            self.assertIsNone(P._ORDINARY.get())
            self.activity.append((state.clone(), step, entropy))
        def token(value, step, entropy):
            self.assertIsNone(P._ORDINARY.get())
            self.tokens.append((value.clone(), step, entropy))
        def original(_brain):
            with torch.no_grad():
                return self.decoder.generate(self.window, memory_bias=self.cue, printable_only=False,
                    max_new_tokens=kwargs.pop("max_new_tokens", 2), seed=17, top_k=4,
                    activity_callback=activity, token_callback=token,
                    **kwargs)
        with patch.object(P, "_ops", self.resolve), patch.object(P, "_clock_ns", self.clock):
            return (P.request_prefix_reuse(original)(self.brain) if scope else original(self.brain))

    def test_actual_generate_issues_only_first_forward_and_cleans_before_callbacks_and_yield(self):
        result = self.generate()
        self.assertEqual(result[0].shape[1], 34)
        self.assertEqual(len(self.decoder.seen), 2)
        first, second = self.decoder.seen
        self.assertIs(type(first), P._OrdinaryPrefixInvocation)
        self.assertIsNone(first.invocation)  # Basic's genuine ordinary loop has no ambient frame.
        self.assertIsNone(second)
        self.assertTrue(first.closed)
        self.assertIsNone(first.loop); self.assertIsNone(first.caller)
        self.assertIsNone(first.window); self.assertIsNone(first.cue); self.assertIsNone(first.brain)
        self.assertNotIn(first, P._ORDINARY_ISSUED)
        self.assertIsNone(P._ORDINARY.get()); self.assertIsNone(P._REQUEST.get()); self.assertIsNone(P._WAVE.get())
        self.assertEqual((len(self.activity), len(self.tokens)), (2, 2))
        self.assertTrue(self.brain.__dict__[D._SLOT].entries)

    def test_ordinary_real_store_restore_matches_tokens_logits_history_and_callback_counts(self):
        expected = self.generate(scope=False)
        expected_states = [state for state, _step, _entropy in self.activity]
        self.activity.clear(); self.tokens.clear(); self.decoder.seen.clear()
        self.generate()  # First real invocation computes and admits its pure checkpoint.
        before = self.decoder.embedding_calls
        self.activity.clear(); self.tokens.clear(); self.decoder.seen.clear()
        actual = self.generate()
        # Only incremental token 1 runs embedding; initial 32-token pure work
        # comes from the actual admitted Store, not saved logits or samples.
        self.assertEqual(self.decoder.embedding_calls - before, 1)
        self.assertTrue(torch.equal(actual[0], expected[0])); self.assertEqual(actual[1], expected[1])
        self.assertEqual((len(self.activity), len(self.tokens)), (2, 2))
        for (actual_state, _step, _entropy), expected_state in zip(self.activity, expected_states):
            self.assertTrue(torch.equal(actual_state, expected_state))

    def test_acceleration_switch_controls_real_generation_after_warming_the_prefix(self):
        def run(on):
            self.activity.clear(); self.tokens.clear(); self.decoder.seen.clear()
            before = self.decoder.embedding_calls
            # The extracted loop and raw Store fixture use distinct module
            # namespaces. The shipped runtime uses one request policy.
            with ACCELERATION.acceleration_scope(on), LOOP.ACCELERATION.acceleration_scope(on):
                tokens, scores = self.generate()
            return (self.decoder.embedding_calls - before, any(self.decoder.seen),
                tokens, scores, tuple(self.activity), tuple(self.tokens))

        ambient = torch.get_rng_state().clone()
        off = run(False)
        cold_on = run(True)
        warm_on = run(True)
        back_off = run(False)
        self.assertEqual((off[0:2], cold_on[0:2], warm_on[0:2], back_off[0:2]),
            ((9, False), (9, True), (1, True), (9, False)))
        self.assertEqual(off[2].shape[1] - self.window.shape[1], 2)
        for actual in (cold_on, warm_on, back_off):
            self.assertTrue(torch.equal(actual[2], off[2]))
            self.assertEqual(actual[3], off[3])
            for trace, reference in zip(actual[4:], off[4:]):
                self.assertEqual(len(trace), len(reference))
                for (value, *events), (expected, *expected_events) in zip(trace, reference):
                    self.assertTrue(torch.equal(value, expected))
                    self.assertEqual(events, expected_events)
        self.assertTrue(torch.equal(torch.get_rng_state(), ambient))

    def test_imported_helper_copied_kwargs_and_same_looking_request_issue_no_authority(self):
        def body(_brain):
            with P.ordinary_prefix_forward(self.decoder, self.window, self.cue, None):
                self.assertIsNone(P._ORDINARY.get())
                self.assertIsNone(P.current_prefix_invocation(self.decoder, self.window, self.cue))
        P.request_prefix_reuse(body)(self.brain)
        with self.assertRaises(TypeError): self.generate(_ordinary_prefix_invocation=object())
        self.assertIsNone(P._ORDINARY.get())

    def test_absent_request_scope_or_replaced_loop_preserves_original_forward(self):
        self.generate(scope=False)
        self.assertTrue(all(value is None for value in self.decoder.seen))
        original = TinyOrdinaryOwner._generate_scoped_iter_impl
        def changed(owner, *args, **kwargs):
            return (yield from original(owner, *args, **kwargs))
        self.decoder.seen.clear()
        with patch.object(TinyOrdinaryOwner, "_generate_scoped_iter_impl", changed): self.generate()
        self.assertTrue(all(value is None for value in self.decoder.seen))

    def test_opaque_control_callback_retains_original_poll_count_and_work(self):
        self.generate()
        polls = []
        def control():
            self.assertIsNone(P._ORDINARY.get())
            polls.append("serviced-control")
            return False
        self.decoder.seen.clear()
        expected = self.generate(scope=False, cancelled=control)
        expected_polls = len(polls)
        polls.clear(); before = self.decoder.embedding_calls
        actual = self.generate(cancelled=control)
        self.assertEqual(len(polls), expected_polls)
        self.assertEqual(self.decoder.embedding_calls - before, 9)
        self.assertTrue(all(value is None for value in self.decoder.seen))
        self.assertTrue(torch.equal(actual[0], expected[0])); self.assertEqual(actual[1], expected[1])

    def test_only_actual_event_read_or_default_controls_can_enable_reuse(self):
        event = threading.Event()
        self.generate(cancelled=event.is_set)
        self.assertIs(type(self.decoder.seen[0]), P._OrdinaryPrefixInvocation)
        self.decoder.seen.clear()
        event.set()
        result = self.generate(cancelled=event.is_set)
        self.assertEqual(result[0].shape[1], 32); self.assertEqual(self.decoder.seen, [])
        event.clear()
        self.brain.config.disk_state_offload = False
        self.generate(cancelled=event.is_set)
        self.assertTrue(all(value is None for value in self.decoder.seen))

    def test_inherited_effectful_pager_control_cannot_be_hidden_by_default_loop_control(self):
        calls = []
        def control(): calls.append("pager-control"); return False
        def body(_brain):
            with torch.no_grad(), self.pager.activate(control):
                owner = [None]
                stream = self.decoder._generate_scoped_iter(self.window, memory_bias=self.cue,
                    max_new_tokens=1, printable_only=False, _cache_owner=owner)
                try: list(stream)
                finally:
                    stream.close()
                    if owner[0] is not None: owner[0].close()
        with patch.object(P, "_ops", self.resolve), patch.object(P, "_clock_ns", self.clock):
            P.request_prefix_reuse(body)(self.brain)
        self.assertTrue(calls); self.assertTrue(all(value is None for value in self.decoder.seen))

    def test_direct_impl_without_original_wrapper_has_no_invocation_capability(self):
        def body(_brain):
            with torch.no_grad(), self.pager.activate():
                owner = [None]
                stream = self.decoder._generate_scoped_iter_impl(self.window, memory_bias=self.cue,
                    max_new_tokens=1, printable_only=False, _cache_owner=owner)
                try: list(stream)
                finally:
                    stream.close()
                    if owner[0] is not None: owner[0].close()
        with patch.object(P, "_ops", self.resolve), patch.object(P, "_clock_ns", self.clock):
            P.request_prefix_reuse(body)(self.brain)
        self.assertTrue(all(value is None for value in self.decoder.seen))

    def test_unrelated_ambient_frame_cannot_authorize_basic_ordinary_reuse(self):
        foreign = DISK.I.GenerationInvocation(())
        with foreign.activate(): self.generate()
        self.assertTrue(all(value is None for value in self.decoder.seen))
        self.assertIsNone(P._ORDINARY.get())

    def test_pre_forward_suspend_and_exact_resume_keep_original_path(self):
        with self.assertRaises(CURSOR.NativeGenerationSuspended) as caught:
            self.generate(suspension_check=lambda: True)
        cursor = caught.exception.cursor
        self.assertIsNone(P._ORDINARY.get()); self.assertEqual(self.decoder.seen, [])
        try: value = self.generate(resume_cursor=cursor)
        finally: cursor.close()
        self.assertEqual(value[0].shape[1], 34)
        self.assertTrue(all(item is None for item in self.decoder.seen))

    def test_replaced_world_or_pager_callable_cannot_introduce_skipped_effects(self):
        self.generate()
        original = REPLY._WorldCallback.__call__
        calls = []
        def observed(owner, *args, **kwargs):
            calls.append("world-wrapper")
            return original(owner, *args, **kwargs)
        with patch.object(REPLY._WorldCallback, "__call__", observed):
            self.generate(scope=False)
            count = len(calls); calls.clear(); self.decoder.seen.clear()
            self.generate()
            self.assertEqual(len(calls), count)
            self.assertTrue(all(value is None for value in self.decoder.seen))
        self.decoder.seen.clear()
        original = self.pager.check_cancelled
        with patch.object(self.pager, "check_cancelled", lambda: original()): self.generate()
        self.assertTrue(all(value is None for value in self.decoder.seen))

    def test_requested_basic_output_viewport_keeps_original_pure_work(self):
        native = importlib.import_module(B.PACKAGE + ".native_core_paging")
        self.generate()
        owner = object.__new__(native.NativeCorePager)
        owner._observation_requests = {"embedding": (0, 1)}
        self.decoder._pager = owner  # The actual Native Basic owner spelling.
        self.assertFalse(P._observers_clear(self.decoder))
        before = self.decoder.embedding_calls
        self.generate()
        self.assertEqual(self.decoder.embedding_calls - before, 9)

    def test_stop_steer_and_original_forward_error_never_replay_or_leak_capability(self):
        calls = []
        def cancelled(): calls.append("stop"); return True
        value = self.generate(cancelled=cancelled)
        self.assertEqual(value[0].shape[1], 32); self.assertEqual(self.decoder.embedding_calls, 0)
        self.assertEqual(calls, ["stop"])
        value = self.generate(steer_check=lambda: True)
        self.assertEqual(value[0].shape[1], 32); self.assertEqual(self.decoder.embedding_calls, 0)
        self.decoder.fail_forward = True
        with self.assertRaisesRegex(InterruptedError, "inert Stop"):
            self.generate()
        self.assertEqual(len(self.decoder.seen), 1)
        self.assertTrue(self.decoder.seen[0].closed)
        self.assertIsNone(P._ORDINARY.get()); self.assertIsNone(P._REQUEST.get())

    def test_receipt_is_inactive_at_partial_generator_yield_and_close(self):
        def body(_brain):
            with torch.no_grad(), self.pager.activate():
                owner = [None]
                stream = self.decoder._generate_scoped_iter(self.window, memory_bias=self.cue,
                    max_new_tokens=2, printable_only=False, _cache_owner=owner)
                next(stream)
                self.assertIsNone(P._ORDINARY.get())
                self.assertTrue(self.decoder.seen[0].closed)
                stream.close()
                if owner[0] is not None: owner[0].close()
        with patch.object(P, "_ops", self.resolve), patch.object(P, "_clock_ns", self.clock):
            P.request_prefix_reuse(body)(self.brain)
        self.assertIsNone(P._ORDINARY.get())


class OrdinaryStandardTypedCases(unittest.TestCase):
    cleanup_prefix = FEATURES.StandardFeatureBankCases.cleanup_prefix
    def setUp(self):
        FEATURES.StandardFeatureBankCases.setUp(self)
        self.D = DISK.enable_typed_persistence(self, self.S.PACKAGE)
        self.window = torch.tensor([[1, 3, 4, 5] * 8], dtype=torch.long)
    def execute(self, *, enabled, cancelled=None):
        frame = self.I.GenerationInvocation((name, node) for name, node in self.decoder.named_modules()
            if isinstance(node, self.I.GenerationMetadataOwner))
        self.frames.append(frame)
        output = []
        def original(_brain):
            with frame.activate(), torch.no_grad():
                value = self.decoder.generate(self.window, max_new_tokens=1, printable_only=False,
                    temperature=.75, top_k=4, noise=.05, seed=19, cancelled=cancelled)
                activity = self.G.invocation_activity(self.decoder)
                state = getattr(self.decoder, "last_generation_neural_state", None)
                root = activity.history._root
                output.extend((value, None if root is None else root.state.record(), activity.history.source_frontier,
                    None if state is None else state.clone()))
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), \
                patch.object(self.R.NativeForwardRequest, "__init__", side_effect=AssertionError("ordinary loop cannot mint a wave request")):
            if enabled: self.C.request_prefix_reuse(original)(self.brain)
            else: original(self.brain)
        self.assertIsNone(self.C._ORDINARY.get()); self.assertIsNone(self.C._REQUEST.get())
        return output
    def test_actual_ordinary_standard_loop_reuses_only_pure_prefix_and_commits_current_trial(self):
        expected = self.execute(enabled=False)
        self.execute(enabled=True)
        self.assertTrue(self.brain.__dict__[self.D._SLOT].entries)
        before = self.decoder.embedding.calls
        actual = self.execute(enabled=True)
        self.assertEqual(self.decoder.embedding.calls - before, 0)
        self.assertTrue(torch.equal(expected[0][0], actual[0][0])); self.assertEqual(expected[0][1], actual[0][1])
        self.assertEqual((expected[2], actual[2]), (32, 32))
        self.assertTrue(torch.equal(expected[3], actual[3]))
        for field in ("activity", "recentInput", "branches"):
            if expected[1][field] is None: self.assertIsNone(actual[1][field])
            else: self.assertTrue(torch.equal(expected[1][field], actual[1][field]))

    def test_actual_event_set_during_restore_stops_before_current_trial_or_commit(self):
        self.execute(enabled=True)
        self.assertTrue(self.brain.__dict__[self.D._SLOT].entries)
        event, materialization = threading.Event(), []
        reserve = self.policy.reserve_ram
        def stop_during_materialization(size, label):
            lease = reserve(size, label)
            if label == "pure prefix complete CPU feature materialization":
                materialization.append(lease)
                event.set()
            return lease
        with patch.object(self.policy, "reserve_ram", stop_during_materialization), \
                patch.object(self.G.StandardGenerationActivity, "trial", side_effect=AssertionError("Stop must precede regional trial")), \
                patch.object(self.G, "commit_generation_result", side_effect=AssertionError("Stop cannot publish regional history")):
            stopped = self.execute(enabled=True, cancelled=event.is_set)
        self.assertTrue(event.is_set()); self.assertEqual(len(materialization), 1)
        self.assertTrue(materialization[0].released)
        self.assertEqual(stopped[0][0].shape[1], 32); self.assertEqual(stopped[0][1], [])
        self.assertIsNone(stopped[1]); self.assertEqual(stopped[2], 0); self.assertIsNone(stopped[3])
        activity = self.frames[-1].state_for(self.decoder)[self.G.ACTIVITY_FIELD]
        self.assertIsNone(activity.pending)
        self.assertIsNone(self.C._ORDINARY.get()); self.assertIsNone(self.C._REQUEST.get())


class OrdinaryUltraTypedCases(unittest.TestCase):
    cleanup_prefix = FEATURES.UltraFeatureBankCases.cleanup_prefix
    def setUp(self):
        FEATURES.UltraFeatureBankCases.setUp(self)
        self.D = DISK.enable_typed_persistence(self, self.U.PACKAGE)
        self.window = torch.tensor([[1, 3, 4, 5] * 8], dtype=torch.long)
    def execute(self, *, enabled):
        frame = self.Rfixture.frame(self.decoder); self.frames.append(frame)
        activity = self.G.UltraGenerationActivity(self.decoder, invocation_id="ordinary:exact-component-source")
        frame.state_for(self.decoder)[self.G.ACTIVITY_FIELD] = activity
        output = []
        def original(_brain):
            with frame.activate(), torch.no_grad():
                value = self.decoder.generate(self.window, max_new_tokens=1, printable_only=False,
                    temperature=.75, top_k=4, noise=.05, seed=19)
                session = activity.sessions[self.decoder._ultra_cortical_region.owner_id]
                output.extend((value, self.U.activity(session.cursor), session.frontier,
                    self.decoder.last_generation_neural_state.clone()))
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), \
                patch.object(self.Request, "__init__", side_effect=AssertionError("ordinary loop cannot mint a wave request")):
            if enabled: self.C.request_prefix_reuse(original)(self.brain)
            else: original(self.brain)
        self.assertIsNone(self.C._ORDINARY.get()); self.assertIsNone(self.C._REQUEST.get())
        return output
    def test_actual_ordinary_ultra_loop_replays_every_current_cortical_step(self):
        expected = self.execute(enabled=False)
        self.execute(enabled=True)
        self.assertTrue(self.brain.__dict__[self.D._SLOT].entries)
        before = self.decoder.embedding.calls
        actual = self.execute(enabled=True)
        self.assertEqual(self.decoder.embedding.calls - before, 0)
        self.assertTrue(torch.equal(expected[0][0], actual[0][0])); self.assertEqual(expected[0][1], actual[0][1])
        self.assertEqual((expected[2], actual[2]), (32, 32))
        self.assertTrue(torch.equal(expected[3], actual[3]))
        for role in self.U.X.CORTICAL_ROLES:
            for field in expected[1][role]:
                self.assertTrue(torch.equal(expected[1][role][field], actual[1][role][field]))


class OrdinaryConnectedTypedCases(unittest.TestCase):
    cleanup_prefix = CONNECTED.ConnectedDurableStageCases.cleanup_prefix
    native_region = CONNECTED.ConnectedDurableStageCases.native_region
    join = CONNECTED.ConnectedDurableStageCases.join
    graph = CONNECTED.ConnectedDurableStageCases.graph
    prepare = CONNECTED.ConnectedDurableStageCases.prepare
    execute = CONNECTED.ConnectedDurableStageCases.execute
    def setUp(self): CONNECTED.ConnectedDurableStageCases.setUp(self)
    def ordinary(self, *, enabled):
        frame = self.Rfixture.frame(self.decoder); self.frames.append(frame)
        activity = self.G.UltraGenerationActivity(self.decoder, invocation_id="connected:fixed-source")
        frame.state_for(self.decoder)[self.G.ACTIVITY_FIELD] = activity
        window = torch.tensor([[1, 3, 4, 5]], dtype=torch.long)
        waves, output, traces = [], [], {}
        original_scope = self.K.connected_prefix_wave
        @contextmanager
        def observe(brain, requests):
            with original_scope(brain, requests) as wave:
                waves.append(wave)
                yield wave
        def run(_brain):
            with frame.activate(), torch.no_grad():
                result = self.decoder.generate(window, max_new_tokens=1, printable_only=False,
                    temperature=.75, top_k=4, noise=.05, seed=19)
                output.extend((result, {key: (self.U.activity(session.cursor), session.frontier, session.history.keys)
                    for key, session in activity.sessions.items()}))
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), patch.object(self.K, "connected_prefix_wave", observe), \
                patch.object(self.Request, "__init__", side_effect=AssertionError("ordinary cannot mint a wave request")), \
                CONNECTED.C.observe_connected_calls(self, traces):
            if enabled: self.C.request_prefix_reuse(run)(self.brain)
            else: run(self.brain)
        self.assertIsNone(self.C._ORDINARY.get()); self.assertIsNone(self.K._CONNECTED.get())
        return output, traces, waves
    def test_ordinary_connected_loop_uses_current_trial_and_all_live_condition_exchange_calls(self):
        expected, expected_trace, _waves = self.ordinary(enabled=False)
        first, _left = self.prepare(None); second, _right = self.prepare(None)
        produced = self.execute((first, second))
        self.assertEqual(produced["hits"], 16)
        before = [leaf.embedding.calls for leaf in self.leaves]
        actual, trace, waves = self.ordinary(enabled=True)
        self.assertEqual(len(waves), 1); self.assertEqual(waves[0].disk_hits, 16)
        self.assertEqual([leaf.embedding.calls for leaf in self.leaves], before)
        self.assertEqual(trace, expected_trace)
        self.assertEqual(trace, {"joined": 1, "condition": 8, "exchange": 8, "cortex": 8})
        self.assertTrue(torch.equal(expected[0][0], actual[0][0])); self.assertEqual(expected[0][1], actual[0][1])
        CONNECTED.C.ConnectedPureStageCases.assert_state_equal(self, expected[1], actual[1])


class OrdinaryPrefixSourceCases(unittest.TestCase):
    def test_capability_is_called_only_at_the_real_ordinary_forward_closure(self):
        tree = ast.parse((B.ROOT / "engine/omni_core/model.py").read_text())
        decoder = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OmniDecoder")
        loop = next(node for node in decoder.body if isinstance(node, ast.FunctionDef) and node.name == "_generate_scoped_iter_impl")
        ordinary = next(node for node in ast.walk(loop) if isinstance(node, ast.FunctionDef) and node.name == "ordinary_cached")
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "ordinary_prefix_forward"]
        self.assertEqual(len(calls), 1)
        self.assertIn(calls[0], list(ast.walk(ordinary)))
        self.assertEqual([node.id for node in calls[0].args], ["self", "window", "memory_bias", "original_cache"])
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "NativeForwardRequest" for node in ast.walk(ordinary)))

    def test_worker_main_checked_cancel_is_effectful_and_therefore_keeps_original_math(self):
        brain = ast.parse((B.ROOT / "engine/omni_core/brain.py").read_text())
        cls = next(node for node in brain.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        chat = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "chat")
        checked = next(node for node in ast.walk(chat) if isinstance(node, ast.FunctionDef) and node.name == "checked_cancel")
        calls = [node.func.id for node in ast.walk(checked) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
        self.assertIn("chat_control_callback", calls); self.assertIn("pressure", calls)
        single = next(node for node in ast.walk(chat) if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name) and node.test.id == "single_pass_generation")
        generate = next(node for node in ast.walk(single) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr == "generate")
        self.assertEqual(next(value.value.id for value in generate.keywords if value.arg == "cancelled"), "cancel_check")
        worker = ast.parse((B.ROOT / "engine/worker.py").read_text())
        self.assertTrue(any(isinstance(node, ast.keyword) and node.arg == "chat_control_callback"
            and isinstance(node.value, ast.Name) and node.value.id == "chat_control_tick" for node in ast.walk(worker)))


if __name__ == "__main__": unittest.main()
