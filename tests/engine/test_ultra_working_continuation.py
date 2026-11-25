"""Real small native chat method boundaries; never a brain/decoder ctor."""
from __future__ import annotations

import ast
import importlib
import inspect
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_ultra_torch_cortex import UltraTorchCortexTests as _Fixture, PACKAGE, torch, T
from .test_ultra_native_cortical_runtime import decoder, frame, advance


W = importlib.import_module(PACKAGE + ".ultra_working_continuation")
B = importlib.import_module(PACKAGE + ".brain")
N = importlib.import_module(PACKAGE + ".ultra_native_construction")
R = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")
Tokenizer = importlib.import_module(PACKAGE + ".tokenizer").ByteTokenizer
Recent = importlib.import_module(PACKAGE + ".recent_token_activity").RecentTokenActivity
_base_setup, _base_cleanup = _Fixture.setUp, _Fixture.cleanup


class UltraWorkingPairsValidationTests(unittest.TestCase):
    def test_an_observer_sees_only_original_item_length_checks(self):
        target = W._pairs.__code__
        observations = []
        before = sys.getprofile()
        def observe(frame, event, argument):
            if frame.f_code is target and event == "c_call" and argument is len:
                observations.append("item" in frame.f_locals)
        refs = [(0, "a" * 64), (7, "b" * 64)]
        try:
            sys.setprofile(observe)
            result = W._pairs(refs)
        finally:
            sys.setprofile(before)
        self.assertEqual(result, tuple(refs))
        self.assertEqual(observations, [True] * (2 * len(refs)))

    def test_large_validation_omits_only_the_stock_discarded_digest(self):
        if not W._PAIRS_LEGACY or not W._pairs_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        refs = [(i, f"{i:064x}") for i in range(128)]
        self.assertTrue(W._discarded_validation_is_stock())
        self.assertEqual(W._pairs(refs), tuple(refs))
        changed = refs + [(False, "also invalid")]
        with self.assertRaisesRegex(ValueError, "exact numeric identity"):
            W._pairs(changed)

        original = W.source_token_id
        tracked = []
        def observed(*args):
            tracked.append(args)
            return original(*args)
        with patch.object(W, "source_token_id", observed):
            self.assertEqual(W._pairs(refs), tuple(refs))
        self.assertEqual(tracked, [("validate", "token", 0, token) for token, _ in refs])

    def test_large_source_identity_check_keeps_exact_lowercase_ascii_and_position(self):
        if not W._PAIRS_LEGACY or not W._pairs_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        refs = tuple((i, f"{i:064x}") for i in range(128))
        self.assertTrue(W._discarded_validation_is_stock())
        self.assertIs(W._pairs(refs)[17][1], refs[17][1])
        for bad in ("F", "g", "é", "ａ", "\0", "\u200b", "\ud800"):
            for position in (0, 31, 63):
                with self.subTest(value=repr(bad), position=position):
                    identity = "f" * position + bad + "a" * (63 - position)
                    with self.assertRaisesRegex(ValueError, "stable source identity"):
                        W._pairs(((0, identity),) + refs[1:])


class UltraWorkingContinuationTests(unittest.TestCase):
    region = _Fixture.region

    def setUp(self):
        _base_setup(self)
        self.streams, self.factories, self.forests = [], [], []

    def cleanup(self):
        self.ledger.deny = self.ledger.callback = self.ledger.release_failure = None
        for stream in self.streams: stream.close()
        for forest in self.forests: forest.close()
        for factory in self.factories: factory.close()
        _base_cleanup(self)

    def brain(self, *, paged=False):
        backend = N.UltraNativeConstruction("working:fixture:" + str(len(self.factories)), seed=7,
            resources=self.ledger.hooks(), page_pool=self.pool if paged else None)
        self.factories.append(backend)
        def construct():
            value = decoder(self, region=backend.construct_cortical_region(1), defer_eval=True)
            value.config.max_seq_len = 64
            return value
        forest = backend.build(construct)
        self.forests.append(forest)
        forest.module.eval()
        brain = object.__new__(B.AdaptiveBrain)
        brain.decoder, brain.device = forest.module, torch.device("cpu")
        brain.brain_id, brain.config = "working-fixture", forest.module.config
        brain.tokenizer, brain.recent_token_context, brain.recent_token_activity = Tokenizer(), [], Recent()
        brain.current_context, brain.counters = {}, {"context_token_evictions": 0}
        brain.memory_lifecycle = SimpleNamespace(afterimage_items=[], cycle=0)
        brain.pending_chat_slow_learning = []
        stream = W.working_owner(brain)
        self.streams.append(stream)
        return brain

    def prepare(self, brain, text, namespace):
        tokens, history = brain._prompt_with_recent_context(text)
        prompt = torch.tensor([tokens])
        record = W.prepare_working_source(brain, prompt, history, text, turn_id=namespace)
        return prompt, record, W.resolve_working_source(brain, record, prompt)

    def test_actual_distinct_generate_calls_keep_state_and_admit_old_prompt_sources_once(self):
        brain = self.brain()
        prompt, record, source = self.prepare(brain, "a", "turn:a")
        generated, _entropy = brain.decoder.generate(prompt, max_new_tokens=2, top_k=1, printable_only=True,
            seed=3, use_cache=False, _ultra_working_source=source)
        stream, region_id = W.working_owner(brain), brain.decoder._ultra_cortical_region.owner_id
        first = stream.activity.sessions[region_id].cursor.next_index
        response = brain.tokenizer.decode(generated[0, prompt.shape[1]:].tolist()).strip()
        W.complete_working_turn(brain, record, generated, prompt, human="a", response=response)
        brain._append_recent_dialogue("a", response, afterimage_id="episode:a")
        prior_keys = set(stream.activity.sessions[region_id].history.keys)
        second_prompt, _record, second = self.prepare(brain, "b", "turn:b")
        expected = sum("s:" + identity not in prior_keys for _token, identity in second.prefix)
        before_states = {role: {name: value.clone() for name, value in families.items()}
            for role, families in stream.activity.sessions[region_id].cursor.states.items()}
        actual, _entropy = brain.decoder.generate(second_prompt, max_new_tokens=1, top_k=1, printable_only=True,
            seed=4, use_cache=False, _ultra_working_source=second)
        session = stream.activity.sessions[region_id]
        self.assertEqual(session.cursor.next_index, first + expected)
        self.assertGreater(len(prior_keys.intersection(session.history.keys)), 0)
        self.assertEqual(session.frontier, second_prompt.shape[1])
        self.assertTrue(any(not torch.equal(session.cursor.states[role][name], value)
            for role, families in before_states.items() for name, value in families.items()))
        self.assertEqual(actual.shape[1], second_prompt.shape[1] + 1)

    def test_actual_idle_structural_source_pauses_then_steers_into_same_accepted_brain_without_a_new_forward(self):
        idle = importlib.import_module(PACKAGE + ".idle_speech")
        model = importlib.import_module(PACKAGE + ".model")
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain construction forbidden")), \
                patch.object(model.OmniDecoder, "__init__", side_effect=AssertionError("decoder construction forbidden")):
            brain = self.brain(paged=True)
            brain.config.hardware_tier = "ultra-workstation"
            session = object.__new__(idle.IdleSpeechSession)
            session.brain, session.cursor, session.working_source = brain, None, None
            session.continuation = {"jobId": "a" * 32,
                "boundaryTokenIds": [brain.tokenizer.bos_id, brain.tokenizer.brain_id]}
            prompt = torch.tensor([session.continuation["boundaryTokenIds"]])
            session._prepare_working_source(prompt)
            source = session.working_source
            self.assertEqual(source.namespace, "idle:" + "a" * 32)
            self.assertEqual([token for token, _identity in source.prefix], session.continuation["boundaryTokenIds"])
            self.assertEqual(len(set(identity for _token, identity in source.prefix)), 2)
            calls = []
            with self.assertRaises(model.NativeGenerationSuspended) as paused:
                brain.decoder.generate(prompt, max_new_tokens=None, top_k=1, seed=3, use_cache=False,
                    _ultra_working_source=source, activity_callback=lambda *_: calls.append(True),
                    suspension_check=lambda: len(calls) == 1)
            cursor = paused.exception.cursor
            self.addCleanup(cursor.close)
            owner = W.working_owner(brain)
            self.assertIsNone(owner.activity)
            key = brain.decoder._ultra_cortical_region.owner_id
            actual_frontier = cursor.ultra_activity.sessions[key].cursor.next_index
            expected = cursor.generated[:, :cursor.last_text_boundary].clone()
            generated, _entropy = brain.decoder.generate(prompt, max_new_tokens=None, top_k=1, seed=3, use_cache=False,
                _ultra_working_source=source, resume_cursor=cursor,
                activity_callback=lambda *_: calls.append(True), steer_check=lambda: True)
            self.assertEqual(len(calls), 1)
            self.assertTrue(torch.equal(generated, expected))
            self.assertEqual(brain.decoder.last_generation_stop_reason, "steered")
            self.assertEqual(owner.activity.sessions[key].cursor.next_index, actual_frontier)
            self.assertEqual(owner.activity.source_namespace, source.namespace)
            self.assertFalse(hasattr(cursor, "ultra_activity"))

    def test_private_best_pick_branch_forks_accepted_activity_without_publishing(self):
        brain = self.brain()
        prompt, _record, source = self.prepare(brain, "a", "turn:a")
        brain.decoder.generate(prompt, max_new_tokens=1, top_k=1, seed=3, use_cache=False, _ultra_working_source=source)
        stream = W.working_owner(brain)
        revision, signature = stream.revision, W._activity_signature(stream.activity)
        prompt2, _record2, source2 = self.prepare(brain, "b", "turn:b")
        cooperative = importlib.import_module(PACKAGE + ".cooperative_generation")
        branch = cooperative.CooperativeNativeGeneration(brain.decoder, prompt2, max_new_tokens=1, top_k=1,
            use_cache=False, seed=4, best_pick_branch_id="best-pick:actual", _ultra_working_source=source2)
        self.addCleanup(branch.close)
        while not branch.done: branch.advance()
        self.assertEqual(stream.revision, revision)
        self.assertEqual(W._activity_signature(stream.activity), signature)

    def test_recent_admission_refusal_leaves_tokens_spans_counters_and_identity_coherent(self):
        brain = self.brain()
        brain._append_recent_dialogue("a", "b", afterimage_id="episode:a")
        stream = W.working_owner(brain)
        before = (tuple(brain.recent_token_context), brain.recent_token_activity.metadata(brain.recent_token_context),
            dict(brain.counters), stream.recent_spans, stream.revision)
        self.ledger.deny = "retained recent-token source references"
        with self.assertRaises(T.UltraTemporalPause):
            brain._append_recent_dialogue("c", "d", afterimage_id="episode:b")
        self.ledger.deny = None
        self.assertEqual((tuple(brain.recent_token_context), brain.recent_token_activity.metadata(brain.recent_token_context),
            dict(brain.counters), stream.recent_spans, stream.revision), before)

    def test_frozen_save_source_rejects_public_callback_reentry_and_detects_raw_activity_change(self):
        brain = self.brain(paged=True)
        prompt, _record, source = self.prepare(brain, "a", "turn:a")
        brain.decoder.generate(prompt, max_new_tokens=1, top_k=1, seed=3, use_cache=False, _ultra_working_source=source)
        stream = W.working_owner(brain)
        failures = []
        def callback(purpose):
            if "frozen accepted working" in purpose:
                try: stream.close()
                except RuntimeError: failures.append(True)
        self.ledger.callback = callback
        with stream.save_boundary() as boundary:
            self.assertTrue(failures)
            capsule = boundary.portable()
            self.assertIs(type(capsule["accepted"]), R.UltraGenerationActivityState)
            state = next(iter(stream.activity.sessions.values())).cursor.states["I"]["activity"]
            saved = state.clone()
            state.numpy()[0, 0] += .125
            with self.assertRaisesRegex(RuntimeError, "changed"):
                boundary.validate()
            state.copy_(saved)
            boundary.validate()
        self.ledger.callback = None

    def test_owned_working_activity_roundtrip_then_new_turn_does_not_readmit_original_sources(self):
        brain = self.brain()
        prompt, _record, source = self.prepare(brain, "a", "turn:a")
        brain.decoder.generate(prompt, max_new_tokens=1, top_k=1, seed=3, use_cache=False, _ultra_working_source=source)
        original = W.working_owner(brain)
        with original.save_boundary() as boundary:
            restored = W.UltraWorkingContinuation.restore(brain.decoder, boundary.portable(), owner_id=original.owner_id)
        self.streams.append(restored)
        self.assertEqual(restored.revision, original.revision)
        key = brain.decoder._ultra_cortical_region.owner_id
        self.assertEqual(restored.activity.sessions[key].cursor.next_index, original.activity.sessions[key].cursor.next_index)
        again = restored.source(prompt, source.prefix, namespace=source.namespace)
        self.addCleanup(again.close)
        scope = frame(brain.decoder); scope.ultra_working_source = again
        self.addCleanup(scope.close_ultra_activity)
        advance(brain.decoder, scope, prompt, cached=False)
        self.assertEqual(scope.state_for(brain.decoder)[R.ACTIVITY_FIELD].sessions[key].cursor.next_index,
            restored.activity.sessions[key].cursor.next_index)

    def test_trusted_fresh_source_import_names_exist_without_invoking_any_model_constructor(self):
        host = importlib.import_module(PACKAGE + ".ultra_native_brain_host")
        tree = ast.parse(inspect.getsource(host.native_brain_source))
        for node in ast.walk(tree):
            if type(node) is ast.ImportFrom and node.level == 1:
                module = importlib.import_module(PACKAGE + "." + node.module)
                for alias in node.names: self.assertTrue(hasattr(module, alias.name), (node.module, alias.name))

    def test_fresh_attention_clears_only_the_explicit_accepted_activity_and_source_references(self):
        brain = self.brain()
        prompt, _record, source = self.prepare(brain, "a", "turn:a")
        brain.decoder.generate(prompt, max_new_tokens=1, top_k=1, seed=3, use_cache=False, _ultra_working_source=source)
        stream = W.working_owner(brain)
        prior = stream.activity
        controls = brain.decoder._ultra_cortical_region.control_owner.get_extra_state()
        brain._clear_recent_dialogue()
        self.assertIsNone(stream.activity)
        self.assertTrue(prior._closed)
        self.assertEqual(stream.recent_spans, ())
        self.assertEqual(brain.recent_token_context, [])
        self.assertEqual(brain.decoder._ultra_cortical_region.control_owner.get_extra_state(), controls)

    def test_suspended_actual_generation_retains_one_typed_frontier_then_publishes_without_readmission(self):
        brain = self.brain(paged=True)
        prompt, record, source = self.prepare(brain, "a", "turn:a")
        calls = []
        with self.assertRaises(importlib.import_module(PACKAGE + ".model").NativeGenerationSuspended) as raised:
            brain.decoder.generate(prompt, max_new_tokens=2, top_k=1, seed=3, use_cache=False,
                _ultra_working_source=source, activity_callback=lambda *_: calls.append(True),
                suspension_check=lambda: len(calls) == 1)
        cursor = raised.exception.cursor
        self.addCleanup(cursor.close)
        stream = W.working_owner(brain)
        self.assertIsNone(stream.activity)
        key = brain.decoder._ultra_cortical_region.owner_id
        count = cursor.ultra_activity.sessions[key].cursor.next_index
        self.assertEqual(count, prompt.shape[1])
        brain.decoder.generate(prompt, max_new_tokens=2, top_k=1, seed=3, use_cache=False,
            _ultra_working_source=W.resolve_working_source(brain, record, prompt), resume_cursor=cursor)
        self.assertEqual(stream.activity.sessions[key].cursor.next_index, count + 1)

    def test_retired_readout_release_failure_keeps_new_accepted_stream_and_exact_retry_ownership(self):
        brain = self.brain()
        prompt, _record, source = self.prepare(brain, "a", "turn:a")
        brain.decoder.generate(prompt, max_new_tokens=1, top_k=1, seed=3, use_cache=False, _ultra_working_source=source)
        stream = W.working_owner(brain)
        old = stream.activity
        prompt2, _record2, source2 = self.prepare(brain, "b", "turn:b")
        self.ledger.release_failure = "bounded resident cortical readout"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            brain.decoder.generate(prompt2, max_new_tokens=1, top_k=1, seed=4, use_cache=False, _ultra_working_source=source2)
        self.assertTrue(raised.exception.committed)
        self.assertIsNot(stream.activity, old)
        self.assertTrue(stream._retired)
        accepted = W._activity_signature(stream.activity)
        self.ledger.release_failure = None
        stream.retry_cleanup()
        self.assertEqual(W._activity_signature(stream.activity), accepted)
        self.assertFalse(stream._retired)

    def test_metadata_admission_callback_cannot_close_or_clear_the_accepted_stream(self):
        brain = self.brain()
        stream = W.working_owner(brain)
        refused = []
        def callback(purpose):
            if "source metadata staging" in purpose:
                for action in (stream.close, brain._clear_recent_dialogue):
                    try: action()
                    except RuntimeError: refused.append(True)
        self.ledger.callback = callback
        prompt, _record, source = self.prepare(brain, "a", "turn:a")
        self.ledger.callback = None
        self.assertEqual(refused, [True, True])
        brain.decoder.generate(prompt, max_new_tokens=1, top_k=1, seed=3, use_cache=False, _ultra_working_source=source)
        self.assertIsNotNone(stream.activity)

    def test_actual_routing_forward_uses_an_independent_fork_of_accepted_working_state(self):
        brain = self.brain()
        prompt, _record, source = self.prepare(brain, "a", "turn:a")
        brain.decoder.generate(prompt, max_new_tokens=1, top_k=1, seed=3, use_cache=False, _ultra_working_source=source)
        stream = W.working_owner(brain)
        prompt2, _record2, source2 = self.prepare(brain, "b", "turn:b")
        signature = W._activity_signature(stream.activity)
        with torch.no_grad(), W.working_routing_probe(brain.decoder, source2, prompt2):
            output = brain.decoder(prompt2)
            self.assertTrue(bool(torch.isfinite(output["logits"]).all()))
        self.assertEqual(W._activity_signature(stream.activity), signature)
        live = {id(value) for value in brain.decoder._ultra_cortical_region._native_activity_owners if not value._closed}
        self.assertEqual(live, set(stream.owned_activity_ids()))

    def test_final_source_guard_checks_real_hot_and_cold_readout_page_bytes_without_callbacks(self):
        paging = importlib.import_module(PACKAGE + ".working_attention_paging")
        from pathlib import Path
        for hot in (True, False):
            brain = self.brain()
            pager = paging.WorkingAttentionPager(Path(self.temporary.name) / ("guard-hot" if hot else "guard-cold"),
                resident_budget_bytes=65536 if hot else 0, scratch_budget_bytes=65536,
                device_tile_budget_bytes=65536, page_tokens=2)
            self.addCleanup(pager.close)
            brain.decoder.configure_working_attention(pager)
            prompt, _record, source = self.prepare(brain, "a", "turn:a")
            brain.decoder.generate(prompt, max_new_tokens=1, top_k=1, seed=3, use_cache=False, _ultra_working_source=source)
            stream = W.working_owner(brain)
            history = next(iter(stream.activity.sessions.values())).history
            self.assertIs(type(history.sequence), paging.PagedTensorSequence)
            identifier = history.sequence.pages[0]
            with stream.save_boundary() as boundary:
                if hot:
                    tensor = pager.read_page(identifier)
                    before = tensor.clone()
                    tensor.numpy().reshape(-1)[0] += .125
                    with patch.object(pager, "read_page", side_effect=AssertionError("final validation must not invoke pager read callbacks")), \
                            patch.object(pager, "check_cancelled", side_effect=AssertionError("final validation must not invoke cancellation callbacks")):
                        with self.assertRaisesRegex(RuntimeError, "changed"):
                            boundary.validate()
                    tensor.copy_(before)
                else:
                    path = pager._pages[identifier].path  # Fault injection into the real owned backing only.
                    original = path.read_bytes()
                    damaged = bytes((original[0] ^ 1,)) + original[1:]
                    path.write_bytes(damaged)
                    with patch.object(pager, "read_page", side_effect=AssertionError("final validation must not invoke pager read callbacks")), \
                            patch.object(pager, "check_cancelled", side_effect=AssertionError("final validation must not invoke cancellation callbacks")):
                        with self.assertRaisesRegex(ValueError, "changed"):
                            boundary.validate()
                    path.write_bytes(original)
                boundary.validate()

    def test_final_source_guard_runs_under_real_held_control_fence_without_any_new_admission(self):
        brain = self.brain(paged=True)
        prompt, _record, source = self.prepare(brain, "a", "turn:a")
        brain.decoder.generate(prompt, max_new_tokens=1, top_k=1, seed=3, use_cache=False, _ultra_working_source=source)
        stream = W.working_owner(brain)
        controls = brain.decoder._ultra_cortical_region.control_owner
        with stream.save_boundary() as boundary:
            with controls._phase("actual-whole-neural-checkpoint-fence"):
                with patch.object(self.ledger, "reserve", side_effect=AssertionError("final CAS cannot admit more resources")):
                    boundary.validate()

    def test_fresh_attention_retires_an_inactive_private_invocation_instead_of_reusing_old_input(self):
        brain = self.brain()
        prompt, _record, source = self.prepare(brain, "a", "turn:a")
        cooperative = importlib.import_module(PACKAGE + ".cooperative_generation")
        branch = cooperative.CooperativeNativeGeneration(brain.decoder, prompt, max_new_tokens=2, top_k=1,
            use_cache=False, seed=4, best_pick_branch_id="best-pick:actual", _ultra_working_source=source)
        self.addCleanup(branch.close)
        branch.advance()
        brain._clear_recent_dialogue()
        with self.assertRaisesRegex(RuntimeError, "retired|stale|frozen"):
            branch.advance()


del _Fixture

if __name__ == "__main__": unittest.main()
