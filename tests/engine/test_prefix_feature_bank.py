"""Exact feature pages and real typed regional/cortical transitions.

No Brain/full-decoder constructor, saved instance, corpus, provider or trainer.
Dense prefix test operators are tiny; only the existing small regional
components run. Synthetic clocks are decision fixtures, not speed evidence.
"""
from __future__ import annotations

import gc
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_exact_prefix_reuse as B


F = importlib.import_module(B.PACKAGE + ".prefix_feature_bank")


def _policy(clock, package):
    native_pause = importlib.import_module(package + ".offload").NeuralStateResourcePause
    class Policy(B.ObservedPolicy):
        def reserve_ram(self, size, label):
            try: return super().reserve_ram(size, label)
            except B.C.Pause as error: raise native_pause(str(error), {}) from error
    return Policy(clock)


class FeatureBankDataCases(unittest.TestCase):
    setUp = B.ExactPrefixReuseCases.setUp
    tearDown = B.ExactPrefixReuseCases.tearDown

    def test_exact_digest_accepts_scalar_and_singleton_strides_without_changing_bits(self):
        source = torch.tensor([-.0, 3.], dtype=torch.float64)
        singleton = source.as_strided((1,), (2,))
        self.assertEqual(F._digest(singleton), F._digest(source[:1].clone()))
        self.assertEqual(F._digest(source[0]), F._digest(source[:1].clone()))
        self.assertNotEqual(F._digest(torch.tensor([0.], dtype=torch.float64)), F._digest(singleton))

    def test_chunk_pages_restore_exact_bytes_and_private_mutation_does_not_edit_bank(self):
        bank = F.FeatureBank(self.pager, self.policy, 4, 2)
        self.addCleanup(bank.close)
        hidden = torch.tensor([[[.1, -.0], [.2, .3], [-.4, .5], [.6, -.7]]], dtype=torch.float64)
        context, feedback = hidden + .125, hidden - .25
        for start in (0, 2): bank.append(start, hidden[:, start:start + 2], context[:, start:start + 2], feedback[:, start:start + 2])
        self.assertTrue(bank.complete())
        before = bank.proof()
        materialized = bank.materialize()
        try:
            for position, count, values in materialized.rows:
                for actual, expected in zip(values, (hidden, context, feedback)):
                    self.assertEqual(F._digest(actual), F._digest(expected[:, position:position + count]))
            materialized.rows[0][2][0].add_(9)
        finally: materialized.close()
        again = bank.materialize()
        try: self.assertEqual(F._digest(again.rows[0][2][0]), F._digest(hidden[:, :2]))
        finally: again.close()
        self.assertEqual(before, bank.proof())

    def test_corrupt_feature_bytes_fail_before_any_trial_can_consume_them(self):
        bank = F.FeatureBank(self.pager, self.policy, 2, 2)
        self.addCleanup(bank.close)
        bank.append(0, torch.ones(1, 2, 2), None, torch.zeros(1, 2, 2))
        saved = bank.rows[0][2][0][0]
        path = self.pager._pages[saved.pages[0]].path
        with path.open("r+b") as stream:
            raw = stream.read(1); stream.seek(0); stream.write(bytes([raw[0] ^ 1]))
        with self.assertRaises(ValueError): bank.proof()

    def test_feature_index_rejects_gaps_and_metadata_cannot_grow_without_admission(self):
        bank = F.FeatureBank(self.pager, self.policy, 4, 2)
        self.addCleanup(bank.close)
        with self.assertRaises(ValueError): bank.append(1, torch.ones(1, 2, 2), None, None)
        self.assertEqual(bank.rows, [])
        with self.assertRaises(ValueError): bank.append(0, torch.ones(1, 2, 2).transpose(1, 2), None, None)
        with self.assertRaises(ValueError): F.FeatureBank(self.pager, self.policy, 10**7, 1)

    def test_request_exit_closes_unconsumed_restored_cache_even_before_trial_setup(self):
        cache = B.model._DecoderInferenceCache(2, (), [], [B.model._AttentionInferenceCache(
            self.pager.sequence(torch.ones(1, 1, 2, 2)), self.pager.sequence(torch.zeros(1, 1, 2, 2)))],
            torch.ones(1, 2), None, None)
        materialized = F.MaterializedFeatures([], None)
        def run(_brain):
            scope = B.P._REQUEST.get()
            attempt = F.FeatureAttempt(scope, SimpleNamespace(), lookup_ns=0, key=None,
                cache=cache, materialized=materialized)
            scope.partial_features = attempt
            raise RuntimeError("inert failure before trial setup")
        with self.assertRaisesRegex(RuntimeError, "before trial setup"):
            B.P.request_prefix_reuse(run)(self.brain)
        self.assertTrue(cache.attention[0].key._closed)
        self.assertTrue(cache.attention[0].value._closed)
        self.assertIsNone(B.P._REQUEST.get())


def _operator_types(module, paging, clock):
    class Embedding(torch.nn.Module):
        def __init__(self, width, dtype):
            super().__init__(); self.width, self.dtype, self.calls = width, dtype, 0
        def forward(self, ids):
            self.calls += 1; clock.advance(1_000_000)
            return ids.to(self.dtype).unsqueeze(-1).expand(*ids.shape, self.width) / 40
    class Workspace(torch.nn.Module):
        slots = query_chunk_slots = 1
        def __init__(self, pager): super().__init__(); self.pager = pager
        def _save(self, total, count):
            return module._WorkspaceInferenceChunk(paging.SavedActivityTensor(self.pager, total),
                paging.SavedActivityTensor(self.pager, total.new_tensor([count])),
                paging.SavedActivityTensor(self.pager, total))
        def causal_summaries(self, hidden, *, _inference_cache):
            sums = hidden.cumsum(1)
            _inference_cache.append(self._save(sums[:, -1:], hidden.shape[1]))
            return sums / torch.arange(1, hidden.shape[1] + 1, dtype=hidden.dtype).reshape(1, -1, 1)
        def causal_step(self, hidden, cache):
            previous = cache[0]
            total, count = previous.queries.restore(), int(previous.mass.restore().item())
            sums = hidden.cumsum(1) + total
            cache[0] = self._save(sums[:, -1:], count + hidden.shape[1]); previous.close()
            return sums / torch.arange(count + 1, count + hidden.shape[1] + 1, dtype=hidden.dtype).reshape(1, -1, 1)
    class Block(torch.nn.Module):
        def __init__(self, pager):
            super().__init__(); self.pager, self.calls = pager, 0
            self.attention = torch.nn.Module()
            self.attention.query_chunk_tokens = self.attention.key_chunk_tokens = 4
            self.attention.rotary = torch.nn.Module()
            self.attention.rotary.register_buffer("inverse_frequency", torch.ones(1))
        def forward_cached(self, hidden, cache):
            self.calls += 1; clock.advance(1_000_000)
            if cache is None:
                cache = module._AttentionInferenceCache(self.pager.sequence(hidden.unsqueeze(1)), self.pager.sequence(hidden.unsqueeze(1)))
            else:
                cache.key.append(hidden.unsqueeze(1)); cache.value.append(hidden.unsqueeze(1))
            return hidden + .01, cache
    common = importlib.import_module(module.__name__.rsplit(".", 1)[0] + ".exact_prefix_reuse")
    common._register_canonical_pure(Embedding, Workspace, Block)
    return Embedding, Workspace, Block


class StandardFeatureBankCases(unittest.TestCase):
    def setUp(self):
        from . import test_standard_regional as S
        self.S = S
        self.module = S.StandardRegionalCases.module.__get__(self)
        self.decoder_shell = S.StandardRegionalCases.decoder_shell.__get__(self)
        self.close = S.StandardRegionalCases.close.__get__(self)
        S.StandardRegionalCases.setUp(self)
        self.directory = TemporaryDirectory(prefix="omni-standard-feature-bank-")
        self.clock = B.Clock(); self.policy = _policy(self.clock, S.PACKAGE)
        self.P = importlib.import_module(S.PACKAGE + ".working_attention_paging")
        self.C = importlib.import_module(S.PACKAGE + ".exact_prefix_reuse")
        self.F = importlib.import_module(S.PACKAGE + ".prefix_feature_bank")
        self.G = importlib.import_module(S.PACKAGE + ".standard_regional_generation")
        self.I = importlib.import_module(S.PACKAGE + ".generation_invocation")
        self.R = importlib.import_module(S.PACKAGE + ".generation_forward")
        self.W = importlib.import_module(S.PACKAGE + ".best_work_wave")
        self.pager = self.P.WorkingAttentionPager(Path(self.directory.name), resident_budget_bytes=0,
            scratch_budget_bytes=1024 * 1024, device_tile_budget_bytes=128 * 1024, resource_policy=self.policy, page_tokens=4)
        self.decoder = self.decoder_shell(); self.decoder.config.max_seq_len = 64
        self.decoder.config.d_ff, self.decoder.config.vocab_size = 4, 8
        E, W, D = _operator_types(S.N, self.P, self.clock)
        self.decoder.embedding, self.decoder.global_workspace = E(2, torch.float32), W(self.pager)
        self.decoder.blocks = torch.nn.ModuleList([D(self.pager)])
        self.decoder.standard_regional = self.module()
        self.decoder.standard_regional.working_pager = self.pager
        self.decoder.working_attention_pager = self.pager
        self.decoder.eval()
        self.brain = SimpleNamespace(decoder=self.decoder, resource_policy=self.policy)
        self.frames, self.caches, self.requests = [], [], []
        self.addCleanup(self.cleanup_prefix)
    def cleanup_prefix(self):
        for request in self.requests: request.close()
        for cache in self.caches:
            if cache is not None: cache.close()
        for frame in reversed(self.frames): frame.close_ultra_activity()
        self.frames.clear(); self.caches.clear(); self.requests.clear()
        gc.collect(); importlib.import_module(self.S.PACKAGE + ".generation_history").retry_generation_history_cleanup()
        self.pager.close(); self.directory.cleanup()
    def prepare(self, *, branch):
        frame = self.I.GenerationInvocation((name, node) for name, node in self.decoder.named_modules()
            if isinstance(node, self.I.GenerationMetadataOwner))
        self.frames.append(frame)
        window = torch.tensor([[1, 3, 4, 5] * 8], dtype=torch.long)
        with frame.activate(), torch.no_grad():
            frame.standard_best_pick_binding = self.G.StandardBestPickBinding(self.decoder, branch)
            activity = self.G.invocation_activity(self.decoder)
            activity.prepare(window, generated_length=32, window_start=0)
            request = self.R.NativeForwardRequest(self.decoder, window, None, None, use_cache=True)
        self.requests.append(request)
        return request, activity
    def consume(self, request, activity):
        with request.invocation.activate():
            logits, cache, state = request.take(); self.caches.append(cache)
            self.assertEqual(activity.history.source_frontier, 0)
            trial = state._standard_regional_trial
            self.G.commit_generation_result(state)
            self.assertTrue(trial.committed)
            return logits, activity.history._root.state.record()
    def test_real_standard_trials_and_branches_match_ordinary_reference_with_reused_features(self):
        baseline, reference_activity = self.prepare(branch="ordinary-reference")
        baseline.run(lambda: False)
        expected, expected_state = self.consume(baseline, reference_activity)
        first, first_activity = self.prepare(branch="candidate-a")
        second, second_activity = self.prepare(branch="candidate-b")
        def run(_brain):
            # Only the dense inert test operators' purity classification is
            # supplied by this fixture. Owner/source/trial gates remain real.
            with self.C.native_prefix_wave(self.brain, (first, second)):
                self.W.BestWorkWaveExecutor(self.brain, flags=None, cancelled=lambda: False)((first, second))
            self.assertEqual(self.C._REQUEST.get().hits, 1)
            self.assertIsNone(self.C._REQUEST.get().entry.fork.cache.neural_state)
        before = self.decoder.embedding.calls
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), \
                patch.object(self.G.StandardGenerationActivity, "fork", side_effect=AssertionError("prefix bank must not fork regional trial authority")):
            self.C.request_prefix_reuse(run)(self.brain)
        self.assertEqual(self.decoder.embedding.calls - before, 8)
        left, left_state = self.consume(first, first_activity)
        right, right_state = self.consume(second, second_activity)
        self.assertTrue(torch.equal(expected, left) and torch.equal(left, right))
        for name in ("activity", "recentInput", "branches"):
            self.assertTrue(torch.equal(expected_state[name], left_state[name]))
            self.assertTrue(torch.equal(left_state[name], right_state[name]))
        self.assertEqual((first_activity.history.source_frontier, second_activity.history.source_frontier), (32, 32))
        self.assertEqual(first_activity.binding.require(self.decoder), "candidate-a")
        self.assertEqual(second_activity.binding.require(self.decoder), "candidate-b")
        sampler = importlib.import_module(self.S.PACKAGE + ".native_token_sampling")
        for seed in (0, 19, 101):
            old, current = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)
            options = dict(temperature=.75, top_k=3, noise=.1, text_boundaries=None, remaining_tokens=4)
            a, b = sampler.sample_native_token(expected, old, **options), sampler.sample_native_token(right, current, **options)
            self.assertTrue(torch.equal(a[0], b[0])); self.assertEqual(a[1:], b[1:])
            self.assertTrue(torch.equal(old.get_state(), current.get_state()))

    def test_unknown_prefix_extension_keeps_original_execution_without_a_cache_claim(self):
        first, left = self.prepare(branch="unknown-a")
        second, right = self.prepare(branch="unknown-b")
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)):
                self.W.BestWorkWaveExecutor(self.brain, flags=None, cancelled=lambda: False)((first, second))
            self.assertEqual(self.C._REQUEST.get().hits, 0)
            self.assertIsNone(self.C._REQUEST.get().entry)
        before = self.decoder.embedding.calls
        self.C.request_prefix_reuse(run)(self.brain)
        self.assertEqual(self.decoder.embedding.calls - before, 16)
        a, _state = self.consume(first, left); b, _state = self.consume(second, right)
        self.assertTrue(torch.equal(a, b))

    def test_current_canonical_standard_prefix_operators_have_a_supported_closed_control_stamp(self):
        canonical = self.decoder_shell()
        before = self.F._prefix_controls(canonical)
        self.assertIsNotNone(before)
        canonical.global_workspace.iterations += 1
        self.assertNotEqual(before, self.F._prefix_controls(canonical))
        before = self.F._prefix_controls(canonical)
        canonical.global_workspace.norm.eps *= 2
        self.assertNotEqual(before, self.F._prefix_controls(canonical))

    def test_optional_materialization_refusal_preserves_real_trial_and_recomputes_only_once(self):
        first, left = self.prepare(branch="admitted-a")
        second, right = self.prepare(branch="admitted-b")
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)):
                first.run(lambda: False)
                self.assertIsNone(first.error)
                self.assertIsNotNone(self.C._REQUEST.get().entry)
                self.policy.reject = "pure prefix complete CPU feature materialization"
                second.run(lambda: False)
                self.assertIsNone(second.error)
            self.assertEqual(self.C._REQUEST.get().hits, 0)
        before = self.decoder.embedding.calls
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock):
            self.C.request_prefix_reuse(run)(self.brain)
        self.policy.reject = None
        self.assertEqual(self.decoder.embedding.calls - before, 16)
        a, left_state = self.consume(first, left); b, right_state = self.consume(second, right)
        self.assertTrue(torch.equal(a, b)); self.assertTrue(torch.equal(left_state["activity"], right_state["activity"]))

    def test_cancelled_reused_trial_does_not_publish_or_duplicate_source_history(self):
        first, left = self.prepare(branch="kept-a")
        second, right = self.prepare(branch="stopped-b")
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)):
                first.run(lambda: False)
                second.run(lambda: right.pending is not None and not right.pending.closed)
                self.assertIsInstance(second.error, InterruptedError)
                with second.invocation.activate(), self.assertRaises(InterruptedError): second.take()
                second.close()
                self.assertEqual(right.history.source_frontier, 0)
                self.assertTrue(right.pending.closed)
            self.assertEqual(self.C._REQUEST.get().hits, 1)
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock):
            self.C.request_prefix_reuse(run)(self.brain)
        self.consume(first, left)
        self.assertEqual((left.history.source_frontier, right.history.source_frontier), (32, 0))

    def test_measured_feature_capture_loss_keeps_both_real_trials_on_original_prefix_path(self):
        self.policy.costs["pure prefix source metadata"] = 20_000_000
        first, left = self.prepare(branch="cost-a")
        second, right = self.prepare(branch="cost-b")
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)):
                self.W.BestWorkWaveExecutor(self.brain, flags=None, cancelled=lambda: False)((first, second))
            scope = self.C._REQUEST.get()
            self.assertEqual(scope.hits, 0)
            self.assertIsNone(scope.entry)
            self.assertEqual(scope.last_timing["decision"], "declined-observed-feature-capture-overhead")
            self.assertEqual(scope.last_timing["extraModelForwards"], 0)
        before = self.decoder.embedding.calls
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock):
            self.C.request_prefix_reuse(run)(self.brain)
        self.assertEqual(self.decoder.embedding.calls - before, 16)
        self.assertEqual(self.policy.admissions.count("pure prefix source metadata"), 1)
        a, _state = self.consume(first, left); b, _state = self.consume(second, right)
        self.assertTrue(torch.equal(a, b))

    def test_global_forward_and_pre_hooks_are_never_skipped_by_native_prefix_reuse(self):
        from torch.nn.modules import module
        for pre in (False, True):
            calls = []
            def observed(owner, _inputs, *_output):
                if owner is self.decoder.embedding: calls.append(owner)
            handle = (module.register_module_forward_pre_hook(observed) if pre
                else module.register_module_forward_hook(observed))
            first, left = self.prepare(branch="hook-a")
            second, right = self.prepare(branch="hook-b")
            def run(_brain):
                with self.C.native_prefix_wave(self.brain, (first, second)):
                    first.run(lambda: False); second.run(lambda: False)
                self.assertIsNone(first.error); self.assertIsNone(second.error)
                self.assertEqual(self.C._REQUEST.get().hits, 0)
                self.assertIsNone(self.C._REQUEST.get().entry)
            try:
                with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)):
                    self.C.request_prefix_reuse(run)(self.brain)
            finally: handle.remove()
            self.assertEqual(calls, [self.decoder.embedding] * 16)
            a, _state = self.consume(first, left); b, _state = self.consume(second, right)
            self.assertTrue(torch.equal(a, b))


class UltraFeatureBankCases(unittest.TestCase):
    def setUp(self):
        from . import test_ultra_torch_cortex as U
        from . import test_ultra_native_cortical_runtime as R
        self.U, self.Rfixture = U, R
        self.cleanup = U.UltraTorchCortexTests.cleanup.__get__(self)
        self.region = U.UltraTorchCortexTests.region.__get__(self)
        U.UltraTorchCortexTests.setUp(self)
        self.directory = TemporaryDirectory(prefix="omni-ultra-feature-bank-")
        self.clock = B.Clock(); self.policy = _policy(self.clock, U.PACKAGE)
        self.P = importlib.import_module(U.PACKAGE + ".working_attention_paging")
        self.C = importlib.import_module(U.PACKAGE + ".exact_prefix_reuse")
        self.F = importlib.import_module(U.PACKAGE + ".prefix_feature_bank")
        self.G = R.R
        self.I = R.I
        self.Request = importlib.import_module(U.PACKAGE + ".generation_forward").NativeForwardRequest
        self.W = importlib.import_module(U.PACKAGE + ".best_work_wave")
        self.C._register_canonical_pure(R._Embedding, R._Head, R._Scalar, R._Workspace)
        self.pager = self.P.WorkingAttentionPager(Path(self.directory.name), resident_budget_bytes=0,
            scratch_budget_bytes=1024 * 1024, device_tile_budget_bytes=128 * 1024, resource_policy=self.policy, page_tokens=4)
        self.decoder = R.decoder(self, region=self.region("prefix:typed-cortex", width=1, best_pick=True))
        self.decoder.config.max_seq_len = 64
        E, W, D = _operator_types(R.N, self.P, self.clock)
        self.decoder.embedding, self.decoder.global_workspace = E(1, torch.float64), W(self.pager)
        self.decoder.blocks = torch.nn.ModuleList([D(self.pager)])
        self.decoder.working_attention_pager = self.pager
        self.decoder.eval()
        self.brain = SimpleNamespace(decoder=self.decoder, resource_policy=self.policy)
        self.frames, self.caches, self.requests = [], [], []
        self.addCleanup(self.cleanup_prefix)
    def cleanup_prefix(self):
        for request in self.requests: request.close()
        for cache in self.caches:
            if cache is not None: cache.close()
        for frame in reversed(self.frames): frame.close_ultra_activity()
        self.frames.clear(); self.caches.clear(); self.requests.clear()
        gc.collect(); importlib.import_module(self.U.PACKAGE + ".generation_history").retry_generation_history_cleanup()
        self.pager.close(); self.directory.cleanup()
    def prepare(self, branch):
        frame = self.Rfixture.frame(self.decoder); self.frames.append(frame)
        window = torch.tensor([[1, 3, 4, 5] * 8], dtype=torch.long)
        with frame.activate(), torch.no_grad():
            activity = self.G.UltraGenerationActivity(self.decoder, invocation_id="prefix:fixed-source", branch_id=branch)
            frame.state_for(self.decoder)[self.G.ACTIVITY_FIELD] = activity
            activity.prepare(window, generated_length=32, window_start=0)
            request = self.Request(self.decoder, window, None, None, use_cache=True)
        self.requests.append(request)
        return request, activity
    def consume(self, request, activity):
        with request.invocation.activate():
            logits, cache, state = request.take(); self.caches.append(cache)
            self.assertEqual(activity.sessions, {})
            trial = state._ultra_cortical_trial
            self.G.commit_generation_result(state)
            self.assertTrue(trial.committed)
            session = activity.sessions[self.decoder._ultra_cortical_region.owner_id]
            return logits, self.U.activity(session.cursor), session.frontier
    def test_real_ultra_trials_keep_all_cortical_transitions_and_exact_feedback(self):
        baseline, reference_activity = self.prepare("reference")
        baseline.run(lambda: False)
        expected, expected_state, _frontier = self.consume(baseline, reference_activity)
        first, left_activity = self.prepare("candidate-a")
        second, right_activity = self.prepare("candidate-b")
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)):
                self.W.BestWorkWaveExecutor(self.brain, flags=None, cancelled=lambda: False)((first, second))
            scope = self.C._REQUEST.get()
            self.assertEqual(scope.hits, 1)
            self.assertTrue(all(row[2][2][0] is not None for row in scope.entry.bank.rows))
            self.assertIsNone(scope.entry.fork.cache.neural_state)
        before = self.decoder.embedding.calls
        original_fork, forks = self.G.UltraGenerationActivity.fork, []
        def actual_trial_fork(activity):
            forks.append(activity)
            return original_fork(activity)
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), \
                patch.object(self.G.UltraGenerationActivity, "fork", actual_trial_fork):
            self.C.request_prefix_reuse(run)(self.brain)
        self.assertEqual(forks, [left_activity, right_activity])
        self.assertEqual(self.decoder.embedding.calls - before, 8)
        left, left_state, left_frontier = self.consume(first, left_activity)
        right, right_state, right_frontier = self.consume(second, right_activity)
        self.assertTrue(torch.equal(expected, left) and torch.equal(left, right))
        self.assertEqual((left_frontier, right_frontier), (32, 32))
        for role in self.U.X.CORTICAL_ROLES:
            for name in expected_state[role]:
                self.assertTrue(torch.equal(expected_state[role][name], left_state[role][name]))
                self.assertTrue(torch.equal(left_state[role][name], right_state[role][name]))
        self.assertEqual((left_activity.branch_id, right_activity.branch_id), ("candidate-a", "candidate-b"))
        sampler = importlib.import_module(self.U.PACKAGE + ".native_token_sampling")
        for seed in (0, 19, 101):
            old, current = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)
            options = dict(temperature=.75, top_k=3, noise=.1, text_boundaries=None, remaining_tokens=4)
            a, b = sampler.sample_native_token(expected, old, **options), sampler.sample_native_token(right, current, **options)
            self.assertTrue(torch.equal(a[0], b[0])); self.assertEqual(a[1:], b[1:])
            self.assertTrue(torch.equal(old.get_state(), current.get_state()))

    def test_current_native26_prefix_view_types_and_controls_are_recognized(self):
        # Metadata-only standard operation shells with real tiny packed26
        # views; no decoder/global-workspace constructor or forward runs.
        N = self.Rfixture.N
        T = importlib.import_module(self.U.PACKAGE + ".ultra_torch")
        O = importlib.import_module(self.U.PACKAGE + ".ultra_torch_ops")
        owners = self.decoder._ultra_cortical_region.projection_owners
        root = object.__new__(N.OmniDecoder); torch.nn.Module.__init__(root)
        root.embedding = T.UltraPackedEmbedding(owners[0])
        workspace = object.__new__(N.GlobalWorkspace); torch.nn.Module.__init__(workspace)
        workspace.dimensions, workspace.slots, workspace.query_chunk_slots, workspace.iterations = 1, 1, 1, 1
        workspace.latent_table = T.UltraPackedEmbedding(owners[1])
        workspace.norm = O.UltraRMSNorm(owners[2], eps=1e-6)
        for index, name in enumerate(("query", "key", "value", "update", "broadcast"), 3):
            setattr(workspace, name, T.UltraPackedLinear(owners[index]))
        root.global_workspace = workspace
        root.workspace_strength = O.UltraPackedScalar(owners[8], base=.12)
        root.memory_strength = O.UltraPackedScalar(owners[9], base=.15)
        root.memory_projection = T.UltraPackedLinear(owners[10])
        root.blocks = torch.nn.ModuleList()
        before = self.F._prefix_controls(root)
        self.assertIsNotNone(before)
        workspace.norm.eps *= 2
        self.assertNotEqual(before, self.F._prefix_controls(root))


if __name__ == "__main__": unittest.main()
