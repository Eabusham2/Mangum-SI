"""Read-only cortical handoff tests using the original tiny native decoder."""
import importlib
from types import SimpleNamespace

from . import test_ultra_native_cortical_runtime as F


A = importlib.import_module(F.PACKAGE + ".ultra_lookahead")
Q = importlib.import_module(F.PACKAGE + ".generation_forward")


class UltraLookaheadTests(F.unittest.TestCase):
    setUp = F.UltraNativeCorticalRuntimeTests.setUp
    cleanup = F.UltraNativeCorticalRuntimeTests.cleanup
    region = F.UltraNativeCorticalRuntimeTests.region
    sequence = F.UltraNativeCorticalRuntimeTests.sequence

    def frame(self, decoder):
        frame = F.frame(decoder)
        self.addCleanup(frame.close_ultra_activity)
        return frame

    def stage(self, decoder, cache, window, parent=None):
        stage = A.UltraLookaheadFrame(decoder, parent=parent)
        self.addCleanup(stage.close)
        fork = F.N._DecoderInferenceCache(cache.length, cache.signature,
            [SimpleNamespace(total=item.total.clone(), count=item.count, close=lambda: None)
             for item in cache.workspace], [], cache.hidden_sum.clone(), None, cache.neural_state)
        fork._ultra_cortical_activity = stage.activity
        with stage.frame.activate():
            stage.prepare(window)
            request = Q.NativeForwardRequest(decoder, window, None, fork, use_cache=True)
            try:
                request.run(lambda: False)
                result = request.take()
                self.addCleanup(result[1].close)
                stage.bind(window, result[1], result[2])
            finally:
                request.close()
        return stage, result

    @F.torch.no_grad()
    def test_only_chosen_two_byte_path_commits_exact_native_state(self):
        value = F.decoder(self)
        live, stock = self.frame(value), self.frame(value)
        windows = [F.torch.tensor([[4, 8, 12, 16][:end]]) for end in (2, 3, 4)]
        _logits, original, _state = F.advance(value, live, windows[0])
        self.addCleanup(original.close)
        _logits, reference, _state = F.advance(value, stock, windows[0])
        self.addCleanup(reference.close)
        before = F.torch.random.get_rng_state()
        with live.activate():
            accepted = F.R.invocation_activity(value)
            first, row1 = self.stage(value, original, windows[1])
            second, row2 = self.stage(value, row1[1], windows[2], parent=first)
            loser, wrong = self.stage(value, original, F.torch.tensor([[4, 8, 13]]))
            self.assertIs(F.R.invocation_activity(value), accepted)
            with self.assertRaisesRegex(ValueError, "predecessor"):
                second.deliver(windows[2], row2[1], row2[2])
            with self.assertRaisesRegex(ValueError, "exact byte prefix"):
                loser.deliver(windows[1], wrong[1], wrong[2])
            loser.close()
            self.assertTrue(loser.activity._closed)
            for stage, row, window in zip((first, second), (row1, row2), windows[1:]):
                stage.deliver(window.clone(), row[1], row[2])
                self.assertFalse(row[2]._ultra_cortical_trial.committed)
                F.R.commit_generation_result(row[2])
                expected_logits, reference, expected_state = F.advance(value, stock, window, cache=reference)
                self.addCleanup(reference.close)
                F.torch.testing.assert_close(row[0], expected_logits, rtol=0, atol=0)
                F.torch.testing.assert_close(row[2], expected_state, rtol=0, atol=0)
                self.assertEqual(row[1].length, reference.length)
                self.assertIs(F.R.invocation_activity(value), stage.activity)
            session = F.R.invocation_activity(value).sessions[value._ultra_cortical_region.owner_id]
            self.assertEqual((session.frontier, session.cursor.next_index), (4, 4))
            second.close(); first.close()
            self.assertFalse(F.R.invocation_activity(value)._closed)
        self.assertTrue(F.torch.equal(F.torch.random.get_rng_state(), before))

    @F.torch.no_grad()
    def test_reprepared_live_source_refuses_forecast_without_changing_activity(self):
        value = F.decoder(self)
        live = self.frame(value)
        prompt, guess = (F.torch.tensor([[4, 8]]), F.torch.tensor([[4, 8, 12]]))
        _logits, original, _state = F.advance(value, live, prompt)
        self.addCleanup(original.close)
        with live.activate():
            activity = F.R.invocation_activity(value)
            stage, (_logits, cache, state) = self.stage(value, original, guess)
            activity.prepare(prompt, generated_length=2, window_start=0)
            with self.assertRaisesRegex(ValueError, "predecessor"):
                stage.deliver(guess, cache, state)
            stage.close()
            self.assertIs(F.R.invocation_activity(value), activity)
            self.assertFalse(activity._closed)

    @F.torch.no_grad()
    def test_typed_visible_working_source_publishes_only_after_stock_commit(self):
        working = importlib.import_module(F.PACKAGE + ".ultra_working_continuation")
        value = F.decoder(self)
        live = self.frame(value)
        origin = working.UltraWorkingContinuation(value, owner_id="lookahead-visible")
        self.addCleanup(origin.close)
        prompt, guess = (F.torch.tensor([[4, 8]]), F.torch.tensor([[4, 8, 12]]))
        source = origin.source(prompt, [(token, working.source_token_id("lookahead-visible", "prompt", i, token))
            for i, token in enumerate((4, 8))], namespace="lookahead-visible")
        self.addCleanup(source.close)
        live.ultra_working_source = source
        _logits, original, _state = F.advance(value, live, prompt)
        self.addCleanup(original.close)
        with live.activate():
            stage, (_logits, cache, state) = self.stage(value, original, guess)
            stage.deliver(guess, cache, state)
            self.assertIsNone(origin.activity)
            self.assertEqual(origin.revision, 0)
            F.R.commit_generation_result(state)
            stage.close()
            self.assertTrue(source.publish(value, live))
        self.assertIs(origin.activity, stage.activity)
        self.assertEqual(origin.revision, 1)
        session = origin.activity.sessions[value._ultra_cortical_region.owner_id]
        self.assertIn("s:" + working.source_token_id("lookahead-visible", "output", 0, 12), session.history.keys)

    @F.torch.no_grad()
    def test_shared_round_preserves_actual_workspace_and_native_ultra_results(self):
        shared = importlib.import_module(F.PACKAGE + ".portable_lookahead")
        value = F.decoder(self)
        with F.N.native_packed_initialization(F.torch.Generator().manual_seed(4)):
            value.embedding = F.N.PackedAdaptiveTernaryEmbedding(261, 1, padding_idx=0).eval()
            value.global_workspace = F.N.GlobalWorkspace(1, 4, iterations=1).eval()
        live, stock = self.frame(value), self.frame(value)
        windows = [F.torch.tensor([[4, 8, 12, 16][:end]]) for end in (2, 3, 4)]
        _logits, original, _state = F.advance(value, live, windows[0])
        self.addCleanup(original.close)
        _logits, reference, _state = F.advance(value, stock, windows[0])
        self.addCleanup(reference.close)

        def reserve(size, purpose):
            token = self.ledger.reserve(size, purpose)
            return SimpleNamespace(mark_allocated=lambda allocated: self.assertLessEqual(allocated, size),
                                   release=lambda: self.ledger.release(token))

        with live.activate():
            round_ = shared.NativeLookaheadRound(value, windows[0], None, original, (12, 16), lambda: False,
                                                reserve=reserve, ultra=True)
            self.addCleanup(round_.close)
            self.assertIsNone(round_.take(F.torch.tensor([[4, 8, 13]]), original))
            for window in windows[1:]:
                logits, cache, state = round_.take(window, original)
                F.R.commit_generation_result(state)
                self.addCleanup(cache.close)
                expected_logits, reference, expected_state = F.advance(value, stock, window, cache=reference)
                self.addCleanup(reference.close)
                F.torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
                F.torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
                for actual, expected in zip(cache.workspace, reference.workspace):
                    for name in ("queries", "mass", "weighted_values"):
                        F.torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
                original = cache
            round_.close()
