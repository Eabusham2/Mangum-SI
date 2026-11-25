"""Genuine cached pure DATA components; no full decoder/brain constructor."""
from __future__ import annotations

from contextlib import ExitStack
import gc
import importlib
from pathlib import Path
import tempfile
import threading
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from . import test_staged_readout_round as F


N, G, I, R, H = F.F.N, F.G, F.I, F.R, F.H
P = F.F.PACKAGE
DELTA = importlib.import_module(P + ".pure_generation_delta")
O = importlib.import_module(P + ".offload")
D = importlib.import_module(P + ".device_resources")
W = importlib.import_module(P + ".working_attention_paging")
S = importlib.import_module(P + ".shared_resource_ledger")
CORE = importlib.import_module(P + ".native_core_paging")


class PureGenerationDeltaCases(unittest.TestCase):
    module = F.PendingStandardContinuationCases.module
    decoder_shell = F.PendingStandardContinuationCases.decoder_shell
    close = F.PendingStandardContinuationCases.close
    close_sources = F.PendingStandardContinuationCases.close_sources
    close_rounds = F.GenuineStandardReadoutRoundCases.close_rounds
    frame = F.PendingStandardContinuationCases.frame
    request = F.GenuineStandardReadoutRoundCases.request
    fingerprint = staticmethod(F.GenuineStandardReadoutRoundCases.fingerprint)
    history = classmethod(F.GenuineStandardReadoutRoundCases.history.__func__)
    sample = staticmethod(F.GenuineStandardReadoutRoundCases.sample)

    def setUp(self):
        self.scope = ExitStack()
        self.addCleanup(self.scope.close)
        F.GenuineStandardReadoutRoundCases.setUp(self)
        self.directory = Path(self.scope.enter_context(tempfile.TemporaryDirectory(prefix="omni-pure-delta-components-")))
        ledger = S.SharedResourceLedger(self.directory / "quota.sqlite3", process_alive=lambda _pid: True)
        reading = O.ResourceReading(32 * O.GIB, 24 * O.GIB, O.MIB, 128 * O.GIB, 100 * O.GIB)
        self.policy = O.ResourcePolicy(self.directory, disk_reserve_bytes=0, reading_provider=lambda: reading,
            shared_resource_owner_id="pure-delta-components", shared_storage_pool_bytes=32 * O.MIB,
            shared_ledger=ledger, execution_device="cpu")
        self.policy.device_resources = D.DeviceResourceManager({"version": 1, "allocations": [],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}, policy=self.policy)
        self.pager = W.WorkingAttentionPager(self.directory / "pages", resource_policy=self.policy,
            resident_budget_bytes=65536, scratch_budget_bytes=O.MIB, device_tile_budget_bytes=O.MIB,
            compute_device=torch.device("cpu"))
        self.core = CORE.NativeCorePager(self.directory / "core", resource_policy=self.policy, cpu_hot_bytes=0)
        self.decoder.working_attention_pager = self.pager
        old = self.decoder.standard_regional
        old.close(); self.modules.remove(old)
        self.decoder.standard_regional = F.F.R.StandardRegionalRevisiting(2, reserve=self.policy.reserve_ram,
            working_pager=self.pager, generator=torch.Generator().manual_seed(19))
        self.modules.append(self.decoder.standard_regional)
        config = self.decoder.config
        config.d_ff, config.n_heads, config.dropout = 4, 1, 0.
        with self.core.construction(), N.native_packed_initialization(torch.Generator().manual_seed(11)):
            self.decoder.embedding = N.PackedAdaptiveTernaryEmbedding(8, 2, padding_idx=0)
            self.decoder.global_workspace = N.GlobalWorkspace(2, 4, iterations=1)
            self.decoder.blocks = torch.nn.ModuleList([N.DecoderBlock(config)])
        self.decoder.eval()
        self.stop = threading.Event()
        self.capsules = []
        self.addCleanup(self.close_deltas)

    def close_deltas(self):
        for capsule in reversed(self.capsules): capsule.close()
        self.capsules.clear()
        self.close_sources()
        gc.collect(); H.retry_generation_history_cleanup()
        self.core.close(); self.pager.close()

    def bootstrap(self, frame):
        request = self.request(frame)
        with frame.activate():
            request.run(self.stop.is_set)
            _logits, cache, state = request.take(); self.caches.append(cache)
            G.commit_generation_result(state)
            request.close()
            return cache

    @torch.no_grad()
    def test_owned_standard_prefill_runs_the_original_epilogue_without_replaying_blocks(self):
        self.decoder.blocks[0].attention.query_chunk_tokens = 2
        tokens = (1, 3, 4, 5, 6)

        def cache_bytes(value):
            def data(leaf):
                if type(leaf) in (W.PagedTensorSequence, W.SavedActivityTensor):
                    return tuple(leaf.shape), str(leaf.dtype), tuple(row[1:] for row in self.pager.content_signatures(leaf.pages))
                return leaf
            with self.policy.reserve_ram(65536, "owned prefill test exact cache bytes"):
                return self.fingerprint((value.length, value.hidden_sum, value.memory_hidden, value.neural_state,
                    [(data(c.queries), data(c.mass), data(c.weighted_values)) for c in value.workspace],
                    [(data(layer.key), data(layer.value)) for layer in value.attention]))

        ordinary = self.frame()
        with ordinary.activate():
            reference = self.request(ordinary, tokens)
            reference.run(self.stop.is_set)
            logits, cache, neural = reference.take()
            self.caches.append(cache)
            reference.close()
            G.commit_generation_result(neural)
            expected_history = self.history(G.invocation_activity(self.decoder))
            retained = cache_bytes(cache)
            old = self.request(ordinary, tokens + (7,), cache)
            before = self.pager._metrics["processedPrefillTokens"]
            with self.assertRaisesRegex(ValueError, "fresh original Standard request"):
                G._OwnedStandardPrefill(old, self.stop)
            self.assertIs(old.cache, cache)
            self.assertFalse(old.running or old.done or old.closed)
            self.assertEqual(cache_bytes(cache), retained)
            self.assertEqual(self.pager._metrics["processedPrefillTokens"], before)
            old.close()

        for stop_at in ("block", "head", None):
            frame = self.frame()
            with frame.activate():
                request = self.request(frame, tokens)
                activity = G.invocation_activity(self.decoder)
                previous = torch.tensor([[-4., 5.]])
                self.decoder.last_generation_neural_state = previous
                before = self.pager._metrics["processedPrefillTokens"]
                owned = G._OwnedStandardPrefill(request, self.stop)
                try:
                    self.assertEqual(owned.advance(), 2)
                    self.assertEqual(self.pager._metrics["processedPrefillTokens"] - before, 2)
                    self.assertIs(self.decoder.last_generation_neural_state, previous)
                    self.assertIsNone(activity.pending)
                    if stop_at == "block":
                        self.stop.set()
                        with self.assertRaisesRegex(InterruptedError, "original block boundary"):
                            owned.advance()
                        self.assertTrue(owned._closed)
                        self.assertEqual(self.pager._metrics["processedPrefillTokens"] - before, 2)
                    else:
                        self.assertEqual((owned.advance(), owned.advance(), owned.advance()), (4, 5, None))
                        self.assertEqual(self.pager._metrics["processedPrefillTokens"] - before, 5)
                        self.assertTrue(torch.equal(owned._hidden_sum(), cache.hidden_sum))
                        self.assertIs(self.decoder.last_generation_neural_state, previous)
                        if stop_at == "head":
                            self.stop.set()
                            with self.assertRaisesRegex(InterruptedError, "original block boundary"):
                                owned.finish()
                            self.assertIs(self.decoder.last_generation_neural_state, previous)
                            self.assertIsNone(activity.pending)
                        else:
                            workspace, attention = owned._workspace, owned._attention
                            self.assertIsNone(activity.pending)
                            owned.finish()
                            actual, advanced, state = request.take()
                            self.caches.append(advanced)
                            self.assertIs(self.decoder.last_generation_neural_state, state)
                            self.assertIs(advanced.workspace, workspace)
                            self.assertIs(advanced.attention, attention)
                            self.assertTrue(torch.equal(actual.view(torch.uint8), logits.view(torch.uint8)))
                            self.assertTrue(torch.equal(state.view(torch.uint8), neural.view(torch.uint8)))
                            self.assertEqual(cache_bytes(advanced), retained)
                            self.assertFalse(activity.pending.committed)
                            self.assertIsNone(activity.history._root)
                            G.commit_generation_result(state)
                            self.assertEqual(self.history(activity), expected_history)
                        self.assertEqual(self.pager._metrics["processedPrefillTokens"] - before, 5)
                    if stop_at is not None:
                        self.assertIsNone(activity.history._root)
                finally:
                    self.stop.clear()
                    owned.close()
                self.assertFalse(request.running or request.closed)
                self.assertEqual(request.done, stop_at is None)
                request.close()

    @torch.no_grad()
    def test_owned_best_pick_prefill_keeps_exact_projected_recall_and_rejects_drift(self):
        self.decoder.blocks[0].attention.query_chunk_tokens = 2
        cue = torch.tensor([[.25, -.75]])
        window = torch.tensor([[1, 3, 4, 5]])
        branch = "best-pick:1:17"

        def original(frame, memory):
            frame.standard_best_pick_binding = G.StandardBestPickBinding(self.decoder, branch)
            activity = G.invocation_activity(self.decoder)
            activity.prepare(window, generated_length=window.shape[1], cue=memory)
            return R.NativeForwardRequest(self.decoder, window, memory, None, use_cache=True)

        reference_frame = self.frame()
        with reference_frame.activate():
            reference = original(reference_frame, cue)
            reference.run(self.stop.is_set)
            expected, old_cache, state = reference.take()
            self.caches.append(old_cache)
            reference.close()
            self.assertTrue(bool(old_cache.memory_hidden.ne(0).any()))
            G.commit_generation_result(state)
            prior = self.history(G.invocation_activity(self.decoder))

        for drift in ("cue", "binding", "stop", None):
            frame = self.frame()
            with frame.activate():
                memory = cue.clone()
                request = original(frame, memory)
                activity = G.invocation_activity(self.decoder)
                owned = G._OwnedStandardPrefill(request, self.stop)
                try:
                    self.assertEqual(owned.advance(), 2)
                    self.assertIsNone(activity.pending)
                    self.assertIsNone(activity.history._root)
                    projected = owned._memory
                    if drift == "cue":
                        memory.add_(1)
                        with self.assertRaisesRegex(ValueError, "recall cue"):
                            owned.advance()
                    elif drift == "binding":
                        frame.standard_best_pick_binding = G.StandardBestPickBinding(self.decoder, branch)
                        with self.assertRaisesRegex(ValueError, "original source or caller"):
                            owned.advance()
                    elif drift == "stop":
                        self.stop.set()
                        with self.assertRaisesRegex(InterruptedError, "original block boundary"):
                            owned.advance()
                    else:
                        self.assertEqual((owned.advance(), owned.advance()), (4, None))
                        owned.finish()
                        logits, cache, result = request.take()
                        self.caches.append(cache)
                        self.assertIs(cache.memory_hidden, projected)
                        self.assertTrue(torch.equal(logits.view(torch.uint8), expected.view(torch.uint8)))
                        self.assertTrue(torch.equal(result.view(torch.uint8), state.view(torch.uint8)))
                        self.assertIsNone(activity.history._root)
                        G.commit_generation_result(result)
                        self.assertEqual(self.history(activity), prior)
                    self.assertTrue(owned._closed)
                finally:
                    self.stop.clear()
                    owned.close()
                    request.close()

    @torch.no_grad()
    def test_typed_best_work_wave_runs_cached_decode_during_real_prefill_cut(self):
        controls = importlib.import_module(P + ".best_work_controls")
        waves = importlib.import_module(P + ".best_work_wave")
        self.decoder.blocks[0].attention.query_chunk_tokens = 2
        brain = SimpleNamespace(brain_id="private-component", decoder=self.decoder,
            working_attention_pager=self.pager, resource_policy=self.policy)
        session = SimpleNamespace(brain_id=brain.brain_id, stream_id="turn", request_id="request",
            claimed=True, requested=threading.Event(), suspension_requested=threading.Event())
        key = brain.brain_id, session.stream_id
        flags = controls.bind_best_work_controls(brain, session.request_id, session.stream_id,
            sessions={key: session}, key=key, session=session, cancellation=self.stop)
        wave = waves.BestWorkWaveExecutor(brain, flags=flags, cancelled=flags.computation_stopped)
        self.addCleanup(wave.close)

        def request(frame, branch, tokens, cache=None):
            with frame.activate():
                if not hasattr(frame, "standard_best_pick_binding"):
                    frame.standard_best_pick_binding = G.StandardBestPickBinding(self.decoder, branch)
                source = torch.tensor([tokens]); cue = torch.tensor([[.25, -.75]])
                G.invocation_activity(self.decoder).prepare(source, generated_length=len(tokens), cue=cue)
                return R.NativeForwardRequest(self.decoder, source, cue, cache, use_cache=True)

        def run(interleave, *, stop_peer=False):
            first, second = self.frame(), self.frame()
            cached = request(second, "best-pick:1:19", (1, 3, 4))
            cached.run(self.stop.is_set)
            with second.activate():
                _logits, cache, state = cached.take()
                self.caches.append(cache); G.commit_generation_result(state); cached.close()
            a = request(first, "best-pick:0:17", (1, 5, 4, 6))
            b = request(second, "best-pick:1:19", (1, 3, 4, 7), cache)
            order = []
            stock = R.NativeForwardRequest.run
            before = self.pager._metrics["processedPrefillTokens"]

            def observe(operand, stopped, **options):
                order.append((operand is b, self.pager._metrics["processedPrefillTokens"] - before,
                    I.current_generation_invocation()))
                if stop_peer and operand is b: session.requested.set()
                return stock(operand, stopped, **options)

            with patch.object(R.NativeForwardRequest, "run", observe):
                if stop_peer:
                    try:
                        with self.assertRaises(W.WorkingAttentionCancelled) as stopped:
                            wave._run_prefill_decode((a, b))
                        self.assertIs(stopped.exception, b.error)
                        self.assertEqual(order, [(True, 2, None)])
                        self.assertFalse(a.running or a.done)
                        self.assertIsNone(a.result)
                        with first.activate():
                            self.assertIsNone(G.invocation_activity(self.decoder).history._root)
                            self.assertIsNone(G.invocation_activity(self.decoder).pending)
                    finally:
                        session.requested.clear(); a.close(); b.close()
                    return None
                receipt = wave._run_prefill_decode((a, b)) if interleave else wave((a, b))
            if interleave:
                self.assertEqual(order, [(True, 2, None)])
                self.assertEqual(receipt["ownedPrefillCuts"], 2)
                self.assertFalse(receipt["speedupVerified"])
            else:
                self.assertEqual(order, [(False, 0, None), (True, 4, None)])
                self.assertEqual(receipt["concurrency"], "serial-standard-source-fence")
            result = []
            for operand in (a, b):
                with operand.invocation.activate():
                    logits, cache, state = operand.take()
                    self.caches.append(cache); operand.close()
                    G.commit_generation_result(state)
                    result.append((self.fingerprint(logits), self.fingerprint(state), self.fingerprint(cache.hidden_sum),
                        self.history(G.invocation_activity(self.decoder))))
            return result

        rng = torch.get_rng_state().clone()
        self.assertEqual(run(True), run(False))
        run(True, stop_peer=True)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @torch.no_grad()
    def test_one_token_pure_data_prepares_no_trial_head_or_sampler_and_replays_once(self):
        actual, ordinary = self.frame(), self.frame()
        before = self.bootstrap(actual)
        expected_before = self.bootstrap(ordinary)
        current = self.request(actual, (1, 3, 7), before)
        reference = self.request(ordinary, (1, 3, 7), expected_before)
        with ordinary.activate():
            reference.run(self.stop.is_set)
            logits, cache, state = reference.take(); self.caches.append(cache)
            expected = (logits.clone(), state.clone())
            G.commit_generation_result(state)
            expected_history = self.history(G.invocation_activity(self.decoder))
            expected_sample = self.sample(logits, torch.Generator().manual_seed(17))
            reference.close()
        with actual.activate():
            activity = G.invocation_activity(self.decoder)
            root, source = activity.history._root, activity.source
            previous_neural = self.decoder.last_generation_neural_state
            before_history, before_rng = self.history(activity), torch.get_rng_state()
            with patch.object(self.decoder.standard_regional, "step", wraps=self.decoder.standard_regional.step) as regional, \
                    patch.object(self.decoder.language_head, "forward", wraps=self.decoder.language_head.forward) as head, \
                    patch.object(F.SAMPLING, "sample_native_token", side_effect=AssertionError("producer must not sample")):
                capsule = current.prepare_pure_delta(self.stop.is_set)
                self.assertIsNotNone(capsule)
                self.capsules.append(capsule)
                self.assertEqual((regional.call_count, head.call_count), (0, 0))
                self.assertFalse(current.running); self.assertFalse(current.done)
                self.assertIsNone(current.result); self.assertIsNone(activity.pending)
                self.assertIs(activity.history._root, root); self.assertIs(activity.source, source)
                self.assertIs(self.decoder.last_generation_neural_state, previous_neural)
                self.assertEqual(self.history(activity), before_history)
                self.assertTrue(torch.equal(torch.get_rng_state(), before_rng))
                self.assertIs(type(capsule.after.cache), DELTA.PureWorkingState)
                self.assertFalse(hasattr(capsule.after.cache, "hidden_sum"))
                self.assertFalse(hasattr(capsule.after.cache, "neural_state"))
                clock = self.core._clock
                with capsule.replay(current): current.run(self.stop.is_set)
                self.assertEqual(self.core._clock, clock)
                self.assertEqual(head.call_count, 1)
                self.assertGreater(regional.call_count, 0)
            logits, cache, state = current.take(); self.caches.append(cache)
            self.assertTrue(torch.equal(logits.view(torch.uint8), expected[0].view(torch.uint8)))
            self.assertTrue(torch.equal(state.view(torch.uint8), expected[1].view(torch.uint8)))
            self.assertIsNotNone(getattr(state, "_standard_regional_trial", None))
            G.commit_generation_result(state)
            self.assertEqual(self.history(activity), expected_history)
            sample = self.sample(logits, torch.Generator().manual_seed(17))
            self.assertTrue(torch.equal(sample[0], expected_sample[0])); self.assertEqual(sample[1:], expected_sample[1:])
            current.close()

    @torch.no_grad()
    def test_absolute_one_token_bank_uses_one_chunk_and_cannot_encode_as_v2_prefill(self):
        feature = importlib.import_module(P + ".prefix_feature_bank")
        disk = importlib.import_module(P + ".persistent_prefix_reuse")
        position, reservations = 1_000_000, []
        reserve = self.policy.reserve_ram
        def tracked(amount, purpose):
            reservations.append((amount, purpose))
            return reserve(amount, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=tracked):
            bank = feature.FeatureBank(self.pager, self.policy, position + 1, 1, start_position=position)
        try:
            self.assertEqual(reservations, [(10240, "pure prefix feature chunk index")])
            hidden, context = torch.tensor([[[.2, -.4]]]), torch.tensor([[[.8, .3]]])
            bank.append(position, hidden, context, None)
            self.assertTrue(bank.complete())
            values = bank.materialize()
            try:
                self.assertEqual(values.rows[0][:2], (position, 1))
                self.assertTrue(torch.equal(values.rows[0][2][0].view(torch.uint8), hidden.view(torch.uint8)))
                self.assertTrue(torch.equal(values.rows[0][2][1].view(torch.uint8), context.view(torch.uint8)))
            finally: values.close(); values = None
            frame = self.frame(); cache = self.bootstrap(frame)
            with self.assertRaisesRegex(ValueError, "not v2"):
                disk._payload(SimpleNamespace(fork=SimpleNamespace(cache=cache), bank=bank),
                    SimpleNamespace(pager=self.pager), "a" * 64, "b" * 64)
        finally:
            bank.close()
            H.retry_generation_history_cleanup()

    @torch.no_grad()
    def test_unknown_torch_mode_declines_before_extra_tensor_metadata_or_forward(self):
        from torch.overrides import TorchFunctionMode
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        class EffectfulMode(TorchFunctionMode):
            def __torch_function__(self, function, types, args=(), kwargs=None):
                raise AssertionError("unexpected Tensor metadata/math while declining: " + str(function))
        with frame.activate(), EffectfulMode():
            self.assertIsNone(current.prepare_pure_delta(self.stop.is_set))
        self.assertFalse(current.running); self.assertFalse(current.done)
        self.assertIsNone(current.result)
        current.close()

    @torch.no_grad()
    def test_freed_local_event_stop_callback_cannot_run_during_optional_forecast(self):
        monitoring = getattr(sys, "monitoring", None)
        if monitoring is None: self.skipTest("PEP669 unavailable")
        code = DELTA.common._EVENT_IS_SET_CODE
        tool = next((index for index in range(6) if monitoring.get_tool(index) is None
            and monitoring.get_events(index) == 0 and monitoring.get_local_events(index, code) == 0), None)
        if tool is None: self.skipTest("no unowned clear monitoring slot")
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        name, effects = "pure-delta-owned-stop-local-test", []
        def callback(*args): effects.append(args)
        try:
            monitoring.use_tool_id(tool, name)
            monitoring.register_callback(tool, monitoring.events.PY_START, callback)
            monitoring.set_local_events(tool, code, monitoring.events.PY_START)
            monitoring.free_tool_id(tool)
            self.assertNotEqual(monitoring.get_local_events(tool, code), 0)
            # Reusing the freed slot can reactivate its stale local mask
            # without creating any global event mask.
            monitoring.use_tool_id(tool, name)
            monitoring.register_callback(tool, monitoring.events.PY_START, callback)
            self.assertEqual(monitoring.get_events(tool), 0)
            with frame.activate():
                activity = G.invocation_activity(self.decoder)
                root, clock = activity.history._root, self.core._clock
                self.assertIsNone(current.prepare_pure_delta(self.stop.is_set))
                self.assertIs(activity.history._root, root)
                self.assertIsNone(activity.pending)
                self.assertEqual(self.core._clock, clock)
            self.assertEqual(effects, [])
            self.assertFalse(current.running); self.assertFalse(current.done); self.assertIsNone(current.result)
        finally:
            if monitoring.get_tool(tool) is None: monitoring.use_tool_id(tool, name)
            monitoring.set_local_events(tool, code, 0)
            monitoring.register_callback(tool, monitoring.events.PY_START, None)
            if monitoring.get_tool(tool) == name: monitoring.free_tool_id(tool)
            current.close()

    @torch.no_grad()
    def test_direct_cow_successor_replays_at_real_committed_parent_and_samples_once_per_target(self):
        actual, ordinary = self.frame(), self.frame()
        before, reference_cache = self.bootstrap(actual), self.bootstrap(ordinary)
        expected, reference_tokens = [], [1, 3, 7]
        reference_rng = torch.Generator().manual_seed(17)
        for _ in range(2):
            reference = self.request(ordinary, tuple(reference_tokens), reference_cache)
            with ordinary.activate():
                reference.run(self.stop.is_set)
                logits, reference_cache, state = reference.take(); self.caches.append(reference_cache)
                G.commit_generation_result(state)
                sampled = self.sample(logits, reference_rng)
                expected.append((logits.clone(), state.clone(), sampled, reference_rng.get_state().clone(),
                    self.history(G.invocation_activity(self.decoder))))
                reference_tokens.append(int(sampled[0].item()))
                reference.close()
        current = self.request(actual, (1, 3, 7), before)
        with actual.activate():
            activity = G.invocation_activity(self.decoder)
            root, source = activity.history._root, activity.source
            first = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(first); self.capsules.append(first)
            second = current.prepare_pure_delta(self.stop.is_set, parent=first, token=7)
            self.assertIsNotNone(second); self.capsules.append(second)
            self.assertIs(second.parent, first)
            self.assertIs(activity.source, source); self.assertIs(activity.history._root, root)
            self.assertIsNone(activity.pending)
            self.assertFalse(current.done); self.assertFalse(first.consumed); self.assertFalse(second.consumed)
            tokens, rng, cache = [1, 3, 7], torch.Generator().manual_seed(17), before
            for index, capsule in enumerate((first, second)):
                if index: current = self.request(actual, tuple(tokens), cache)
                clock = self.core._clock
                with capsule.replay(current): current.run(self.stop.is_set)
                self.assertEqual(self.core._clock, clock)
                logits, cache, state = current.take(); self.caches.append(cache)
                trial = state._standard_regional_trial
                self.assertFalse(trial.committed)
                self.assertIs(capsule.trial, trial)
                G.commit_generation_result(state)
                sampled = self.sample(logits, rng)
                self.assertTrue(torch.equal(logits.view(torch.uint8), expected[index][0].view(torch.uint8)))
                self.assertTrue(torch.equal(state.view(torch.uint8), expected[index][1].view(torch.uint8)))
                self.assertTrue(torch.equal(sampled[0], expected[index][2][0])); self.assertEqual(sampled[1:], expected[index][2][1:])
                self.assertTrue(torch.equal(rng.get_state(), expected[index][3]))
                self.assertEqual(self.history(activity), expected[index][4])
                tokens.append(int(sampled[0].item()))
                self.assertTrue(capsule.consumed)
                current.close()

    @torch.no_grad()
    def test_replay_moves_same_admitted_after_and_frontend_without_materialization(self):
        reads = importlib.import_module(P + ".standard_regional_tensor_read")
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        with frame.activate():
            capsule = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(capsule); self.capsules.append(capsule)
            original_after, frontend = capsule.after, capsule.frontend
            original_workspace, original_attention = original_after.cache.workspace, original_after.cache.attention
            values, bindings, digests = frontend.values, frontend.bindings, frontend.digests
            promise = frontend.owner.promise
            self.assertEqual(promise.lease.operation, "pure delta retained frontend row")
            self.assertIs(promise.lease._lease.ledger, self.policy.shared_ledger)
            mapped = self.pager._metrics.get("cpuSavedActivationMappingCount", 0)
            with capsule.replay(current) as consumer: current.run(self.stop.is_set)
            self.assertIsNone(capsule.after)
            self.assertIsNone(capsule.frontend)
            self.assertIs(consumer.taken.after, original_after)
            self.assertIs(consumer.taken.frontend, frontend)
            self.assertTrue(frontend.closed)
            self.assertIsNone(frontend.values)
            self.assertEqual(tuple(reads._binding(value) for value in values), bindings)
            self.assertEqual(tuple(DELTA._digest(value) for value in values), digests)
            self.assertEqual(self.pager._metrics.get("cpuSavedActivationMappingCount", 0), mapped)
            _logits, cache, state = current.take(); self.caches.append(cache)
            self.assertIs(cache.workspace, original_workspace); self.assertIs(cache.attention, original_attention)
            G.commit_generation_result(state)
            current.close()

    @torch.no_grad()
    def test_holder_allocation_failure_before_detach_leaves_actual_owners_intact(self):
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        with frame.activate():
            capsule = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(capsule); self.capsules.append(capsule)
            original_after, frontend, proof = capsule.after, capsule.frontend, capsule.origin.proof(before)
            consumer = DELTA._Consumer(capsule, current)
            # DATA-custody primitive only: no run/forward flags, fake
            # permits, neural trial or candidate eligibility are asserted.
            with patch.object(DELTA, "_TakenDelta", side_effect=MemoryError("injected holder allocation")):
                with self.assertRaisesRegex(MemoryError, "holder allocation"):
                    consumer.take_frontend()
            self.assertIs(capsule.after, original_after)
            self.assertIs(capsule.frontend, frontend)
            self.assertIsNone(consumer.taken)
            self.assertFalse(original_after.closed); self.assertFalse(frontend.closed)
            self.assertEqual(capsule.origin.proof(before), proof)
            self.assertFalse(current.done); self.assertIsNone(current.result)
            current.close()

    @torch.no_grad()
    def test_detached_holder_close_retains_native_view_and_failed_release_ack_for_retry(self):
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        with frame.activate():
            capsule = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(capsule); self.capsules.append(capsule)
            original_after, frontend, proof = capsule.after, capsule.frontend, capsule.origin.proof(before)
            consumer = DELTA._Consumer(capsule, current)
            holder = consumer.take_frontend()
            self.assertIsNone(capsule.after); self.assertIs(holder.after, original_after)
            self.assertIsNone(capsule.frontend); self.assertIs(holder.frontend, frontend)
            view, promise = holder.row[0][:, :, :1], frontend.owner.promise
            lease = original_after.leases[0]
            with patch.object(lease, "release", side_effect=OSError("injected lost cleanup ACK")):
                with self.assertRaisesRegex(OSError, "lost cleanup ACK"): holder.close()
                self.assertFalse(original_after.closed)
                self.assertIn(lease, original_after.leases)
            self.assertIsNotNone(promise.lease)
            holder.close()
            self.assertTrue(original_after.closed)
            H.retry_generation_history_cleanup()
            self.assertIsNotNone(promise.lease)
            del view
            H.retry_generation_history_cleanup()
            self.assertIsNone(promise.lease)
            self.assertEqual(capsule.origin.proof(before), proof)
            self.assertFalse(current.done); self.assertIsNone(current.result)
            current.close()

    @torch.no_grad()
    def test_retained_row_charges_full_native_extent_and_deduplicates_aliases(self):
        row = DELTA._RetainedPureRow()
        row.admit(self.policy, 2)
        promise = row.owner.promise
        self.assertIsNotNone(promise.lease)
        base = torch.arange(8, dtype=torch.float32)
        hidden, context = base[:2].reshape(1, 1, 2), base[2:4].reshape(1, 1, 2)
        try:
            row.capture(1_000_000, hidden, context)
            self.assertEqual(row.position, 1_000_000)
            self.assertEqual(row.capacity, base.untyped_storage().nbytes())
            self.assertGreater(row.bindings[0][2], hidden.numel() * hidden.element_size())
            self.assertEqual(row.bindings[0][1], row.bindings[1][1])
            self.assertEqual(len(promise.storages), 1)
            self.assertEqual(row.proof()[2:4], (1_000_000, 1))
            with self.assertRaisesRegex(TypeError, "request-local"):
                row.__reduce__()
            row.close()
            self.assertIsNotNone(promise.lease)
        finally:
            row.close()
            del base, hidden, context
            H.retry_generation_history_cleanup()
        self.assertIsNone(promise.lease)

    @torch.no_grad()
    def test_retained_row_refuses_oversized_native_view_without_early_quota_release(self):
        row = DELTA._RetainedPureRow()
        row.admit(self.policy, 2)
        base = torch.arange(16, dtype=torch.float32)
        hidden, context = base[:2].reshape(1, 1, 2), base[2:4].reshape(1, 1, 2)
        try:
            with self.assertRaisesRegex(ValueError, "native storage exceeds"):
                row.capture(0, hidden, context)
            self.assertIsNone(row.bindings)
            self.assertEqual(len(row.owner.promise.storages), 1)
            self.assertIsNotNone(row.owner.promise.lease)
        finally: row.close()
        self.assertIsNotNone(row.owner.promise.lease)
        del base, hidden, context
        H.retry_generation_history_cleanup()
        self.assertIsNone(row.owner.promise.lease)

    @torch.no_grad()
    def test_failed_first_row_bind_retains_unattempted_storage_traceback_and_view_custody(self):
        row = DELTA._RetainedPureRow()
        row.admit(self.policy, 2)
        promise = row.owner.promise
        first, second = torch.tensor([[[.2, -.4]]]), torch.tensor([[[.8, .3]]])
        view, retained = second[:, :, :1], None
        with patch.object(promise, "bind", side_effect=MemoryError("injected first storage bind")):
            try: row.capture(0, first, second)
            except MemoryError as error: retained = error
            self.assertIsNotNone(retained)
            self.assertIs(row.pending[1], second)
            with self.assertRaisesRegex(MemoryError, "first storage bind"): row.close()
            self.assertIsNotNone(promise.lease)
            self.assertTrue(promise.active)
        row.close()  # Retry binds BOTH actual storages before dropping them.
        self.assertEqual(len(promise.storages), 2)
        del first, second
        H.retry_generation_history_cleanup()
        self.assertIsNotNone(promise.lease)
        retained = None
        gc.collect(); H.retry_generation_history_cleanup()
        self.assertIsNotNone(promise.lease, "the second storage's native view is still live")
        del view
        H.retry_generation_history_cleanup()
        self.assertIsNone(promise.lease)

    @torch.no_grad()
    def test_retained_row_lost_release_ack_keeps_its_actual_promise_for_retry(self):
        row = DELTA._RetainedPureRow()
        row.admit(self.policy, 2)
        row.capture(0, torch.tensor([[[.2, -.4]]]), torch.tensor([[[.8, .3]]]))
        promise, lease = row.owner.promise, row.owner.promise.lease
        with patch.object(lease, "release", side_effect=OSError("injected row release ACK")):
            with self.assertRaises(H.GenerationHistoryCustodyError) as caught: row.close()
            self.assertIs(caught.exception.retirement_owner, promise)
            self.assertIs(promise.lease, lease)
            self.assertFalse(row.closed)
        row.close()
        H.retry_generation_history_cleanup()
        self.assertTrue(row.closed)
        self.assertIsNone(promise.lease)

    @torch.no_grad()
    def test_retained_row_cleanup_ack_preserves_same_active_stop_and_charge(self):
        row = DELTA._RetainedPureRow()
        row.admit(self.policy, 2)
        row.capture(0, torch.tensor([[[.2, -.4]]]), torch.tensor([[[.8, .3]]]))
        promise, stop = row.owner.promise, InterruptedError("actual row Stop")
        lease = promise.lease
        with patch.object(lease, "release", side_effect=OSError("injected row Stop cleanup ACK")):
            with self.assertRaises(InterruptedError) as caught:
                try: raise stop
                finally: row.close()
            self.assertIs(caught.exception, stop)
            self.assertIsInstance(stop.cleanup_error, H.GenerationHistoryCustodyError)
            self.assertIs(stop.retirement_owner, row)
            self.assertIs(promise.lease, lease)
            self.assertFalse(row.closed)
        row.close()
        H.retry_generation_history_cleanup()
        self.assertTrue(row.closed)
        self.assertIsNone(promise.lease)

    @torch.no_grad()
    def test_owned_aggregate_cleanup_ack_preserves_stop_and_all_failed_children(self):
        parameters = importlib.import_module(P + ".parameter_diagnostics")
        for kind in ("producer", "capsule", "taken"):
            with self.subTest(kind=kind):
                frame = self.frame(); before = self.bootstrap(frame)
                current = self.request(frame, (1, 3, 7), before)
                with frame.activate(), parameters.native_parameter_read_only(), CORE.suppress_native_activity_observation():
                    if kind == "producer":
                        # Original DATA-preparation component, not a run or
                        # fabricated issuer/grant. No forecast math is invoked.
                        aggregate = DELTA._Producer(current, self.stop.is_set, None, None)
                        self.addCleanup(aggregate.close)
                        aggregate.prepare()
                        frontend, after = aggregate.frontend, aggregate.fork
                    else:
                        capsule = current.prepare_pure_delta(self.stop.is_set)
                        self.assertIsNotNone(capsule); self.capsules.append(capsule)
                        frontend, after = capsule.frontend, capsule.after
                        aggregate = capsule
                        if kind == "taken":
                            consumer = DELTA._Consumer(capsule, current)
                            aggregate = consumer.take_frontend()  # DATA custody only.
                            self.addCleanup(aggregate.close)
                    promise, stop = frontend.owner.promise, InterruptedError("actual " + kind + " Stop")
                    lease = promise.lease
                    with patch.object(lease, "release", side_effect=OSError("injected aggregate Stop ACK")):
                        with self.assertRaises(InterruptedError) as caught:
                            try: raise stop
                            finally: aggregate.close()
                        self.assertIs(caught.exception, stop)
                        self.assertIsInstance(stop.cleanup_error, H.GenerationHistoryCustodyError)
                        self.assertIs(stop.retirement_owner, aggregate)
                        self.assertIs(aggregate.frontend, frontend)
                        self.assertIs(aggregate.fork if kind == "producer" else aggregate.after, after)
                        self.assertFalse(frontend.closed); self.assertFalse(after.closed)
                        self.assertIs(promise.lease, lease)
                    aggregate.close()
                    H.retry_generation_history_cleanup()
                    self.assertTrue(frontend.closed); self.assertTrue(after.closed)
                    self.assertIsNone(promise.lease)
                    self.assertFalse(current.done); self.assertIsNone(current.result)
                    current.close()

    @torch.no_grad()
    def test_original_backend_fingerprint_qualifies_but_active_or_replaced_backend_declines(self):
        backend = importlib.import_module(P + ".trusted_backend_extensions")
        common = importlib.import_module(P + ".exact_prefix_reuse")
        self.assertTrue(common.canonical_pure_function(backend.current_backend_fingerprint))
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        with frame.activate():
            owner = backend._BackendRequestScope(SimpleNamespace(), "chat", {}, "fingerprint-fixture",
                {"brainId": "component", "descriptors": []}, "9" * 64)
            token = backend._ACTIVE.set(owner)
            try:
                self.assertEqual(backend.current_backend_fingerprint(), "9" * 64)
                self.assertIsNone(current.prepare_pure_delta(self.stop.is_set))
            finally:
                backend._ACTIVE.reset(token)
                owner.close()
            with patch.object(backend, "current_backend_fingerprint",
                    side_effect=AssertionError("unknown backend helper ran inside optional qualification")):
                self.assertIsNone(current.prepare_pure_delta(self.stop.is_set))
            if hasattr(sys, "monitoring"):
                from .test_execution_instrumentation import monitored
                code = backend.current_backend_fingerprint.__code__
                calls = []
                with monitored(code, sys.monitoring.events.LINE, lambda *_args: calls.append(1)) as (monitoring, tool):
                    monitoring.set_local_events(tool, code, monitoring.events.LINE)
                    monitoring.free_tool_id(tool)  # A freed slot can still carry LOCAL events.
                    self.assertIsNone(current.prepare_pure_delta(self.stop.is_set))
                self.assertEqual(calls, [])
            capsule = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(capsule)
            self.capsules.append(capsule)
            capsule.close()
            self.assertFalse(current.done)
            self.assertIsNone(current.result)
            current.close()

    @torch.no_grad()
    def test_final_forecast_proof_stop_retires_unpublished_capsule_with_live_traceback(self):
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        stop = InterruptedError("late Stop during the actual proposal publication proof")
        target, boundary = G.generation_step, DELTA.prepare_pure_delta.__code__
        retained, armed = [], True

        def audit(event, args):
            if not armed or retained or event != "object.__getattr__" or args[0] is not target or args[1] != "__code__":
                return
            caller = sys._getframe(1)
            while caller is not None:
                if caller.f_code is boundary:
                    fields = caller.f_locals
                    capsule = fields.get("capsule")
                    if type(capsule) is DELTA.PureDelta and fields["producer"].active:
                        retained.append((fields["producer"], capsule))
                        raise stop
                    return
                caller = caller.f_back

        sys.addaudithook(audit)
        try:
            with frame.activate(), self.assertRaises(InterruptedError) as caught:
                current.prepare_pure_delta(self.stop.is_set)
            self.assertIs(caught.exception, stop)
            [(producer, rejected)] = retained
            self.capsules.append(rejected)
            self.assertTrue(rejected.closed)
            self.assertTrue(rejected.origin.code_owner.closed)
            self.assertIsNone(rejected.origin.code_owner.code_metadata)
            self.assertEqual((rejected.frontend, rejected.after, rejected.window, rejected.input_promise), (None,) * 4)
            self.assertEqual((producer.frontend, producer.fork, producer.input_promise), (None,) * 3)
            self.assertNotIn("_pure_delta_preparation", vars(current))
            self.assertFalse(current.done)
            self.assertIsNone(current.result)
            current.close()
        finally:
            armed = False
            retained.clear()
            # CPython audit hooks cannot be removed. Keep no traceback or
            # caller-owned data in the disabled hook's closure.
            stop = None

    @torch.no_grad()
    def test_successful_forecast_child_cannot_publish_after_real_parent_target_failure(self):
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        with frame.activate():
            activity = G.invocation_activity(self.decoder)
            root = activity.history._root
            first = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(first); self.capsules.append(first)
            second = current.prepare_pure_delta(self.stop.is_set, parent=first, token=7)
            self.assertIsNotNone(second); self.capsules.append(second)
            proof, original_after = first.origin.proof(before), first.after
            with patch.object(self.decoder.language_head, "forward", side_effect=MemoryError("injected real target head failure")):
                with first.replay(current): current.run(self.stop.is_set)
            with self.assertRaisesRegex(MemoryError, "real target head failure"): current.take()
            self.assertIsNone(first.after); self.assertTrue(original_after.closed)
            self.assertFalse(first.consumed); self.assertFalse(second.consumed)
            self.assertIs(activity.history._root, root)
            self.assertEqual(first.origin.proof(before), proof)
            current.close()
            # Ordinary retry produces a genuine cache/history, but it is not
            # the failed capsule parent's consumed/committed lineage.
            retry = self.request(frame, (1, 3, 7), before)
            retry.run(self.stop.is_set)
            _logits, cache, state = retry.take(); self.caches.append(cache)
            G.commit_generation_result(state); retry.close()
            child = self.request(frame, (1, 3, 7, 7), cache)
            clock = self.core._clock
            with second.replay(child): child.run(self.stop.is_set)
            self.assertGreater(self.core._clock, clock)
            self.assertFalse(second.consumed); self.assertTrue(second.closed)
            _logits, cache, state = child.take(); self.caches.append(cache)
            G.commit_generation_result(state); child.close()
            self.assertEqual(activity.history.source_frontier, 4)

    @torch.no_grad()
    def test_scalar_drift_discards_data_and_runs_ordinary_once_without_touching_before_cache(self):
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        with frame.activate():
            capsule = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(capsule); self.capsules.append(capsule)
            self.decoder.blocks[0].attention_norm.eps *= 10
            clock = self.core._clock
            with patch.object(self.decoder.language_head, "forward", wraps=self.decoder.language_head.forward) as head:
                with capsule.replay(current): current.run(self.stop.is_set)
                self.assertEqual(head.call_count, 1)
            self.assertGreater(self.core._clock, clock)
            self.assertTrue(capsule.closed); self.assertTrue(capsule.origin.revoked)
            self.assertTrue(capsule.origin.code_owner.closed)
            self.assertFalse(capsule.consumed)
            logits, cache, state = current.take(); self.caches.append(cache)
            G.commit_generation_result(state)
            self.assertEqual(G.invocation_activity(self.decoder).history.source_frontier, 3)
            current.close()

    @torch.no_grad()
    def test_corrupt_retained_native_bytes_fall_back_before_trial_and_preserve_actual_input_pages(self):
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        with frame.activate():
            capsule = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(capsule); self.capsules.append(capsule)
            before_proof = capsule.origin.proof(before)
            saved = capsule.frontend.values[0]
            version = saved._version
            raw = saved.numpy().reshape(-1).view("uint8")
            raw[0] ^= 1
            self.assertEqual(saved._version, version, "raw native corruption bypasses Torch's version counter")
            # Full retained-byte validation still happens BEFORE the genuine
            # target trial. Its failure leaves this actual input intact.
            self.assertEqual(capsule.origin.proof(before), before_proof)
            clock = self.core._clock
            with patch.object(self.decoder.language_head, "forward", wraps=self.decoder.language_head.forward) as head:
                with capsule.replay(current): current.run(self.stop.is_set)
                self.assertEqual(head.call_count, 1)
            self.assertGreater(self.core._clock, clock)
            self.assertFalse(capsule.consumed); self.assertTrue(capsule.closed)
            _logits, cache, state = current.take(); self.caches.append(cache)
            G.commit_generation_result(state)
            current.close()

    @torch.no_grad()
    def test_corrupt_after_kv_page_falls_back_before_trial_and_preserves_before_pages(self):
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        with frame.activate():
            capsule = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(capsule); self.capsules.append(capsule)
            before_proof = capsule.origin.proof(before)
            identifier = capsule.after.cache.attention[0].key.pages[-1]
            self.assertNotIn(identifier, before.attention[0].key.pages)
            page = self.pager._pages[identifier]
            with self.pager._state_lock: self.pager._spill(page)
            with page.path.open("r+b") as file:
                original = file.read(1)
                file.seek(0); file.write(bytes((original[0] ^ 1,)))
            self.assertEqual(capsule.origin.proof(before), before_proof)
            clock = self.core._clock
            with capsule.replay(current): current.run(self.stop.is_set)
            self.assertGreater(self.core._clock, clock)
            self.assertFalse(capsule.consumed); self.assertTrue(capsule.closed)
            _logits, cache, state = current.take(); self.caches.append(cache)
            G.commit_generation_result(state)
            current.close()

    @torch.no_grad()
    def test_stop_and_tail_retirement_never_select_future_activity_and_keep_native_input_view_charge(self):
        frame = self.frame(); before = self.bootstrap(frame)
        current = self.request(frame, (1, 3, 7), before)
        with frame.activate():
            activity = G.invocation_activity(self.decoder)
            root = activity.history._root
            first = current.prepare_pure_delta(self.stop.is_set)
            self.assertIsNotNone(first); self.capsules.append(first)
            second = current.prepare_pure_delta(self.stop.is_set, parent=first, token=7)
            self.assertIsNotNone(second); self.capsules.append(second)
            view, promise = second.window[:, :1], second.input_promise.promise
            second.close()
            H.retry_generation_history_cleanup()
            self.assertIsNotNone(promise.lease)
            del view
            H.retry_generation_history_cleanup()
            self.assertIsNone(promise.lease)
            self.stop.set()
            with self.assertRaises(InterruptedError): current.prepare_pure_delta(self.stop.is_set)
            with first.replay(current): current.run(self.stop.is_set)
            with self.assertRaises((InterruptedError, W.WorkingAttentionCancelled)): current.take()
            first.origin.retire()
            self.assertIs(activity.history._root, root)
            self.assertIsNone(activity.pending)
            self.assertTrue(first.closed); self.assertFalse(first.consumed)
            self.assertTrue(first.origin.code_owner.closed)
            current.close()


if __name__ == "__main__": unittest.main()
