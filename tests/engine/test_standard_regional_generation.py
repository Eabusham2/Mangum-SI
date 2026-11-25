"""Actual tiny native16 decoder methods; full decoder constructors forbidden."""
from __future__ import annotations

import importlib
import tempfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tests.engine import test_standard_regional as fixture

G = importlib.import_module(fixture.PACKAGE + ".standard_regional_generation")
I = importlib.import_module(fixture.PACKAGE + ".generation_invocation")


class GenerationCopyCustodyCases(unittest.TestCase):
    """Actual native16 source owners and SQLite promises, with no forward."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="omni-generation-copy-custody-")
        self.addCleanup(temporary.cleanup)
        ledger_type = importlib.import_module(fixture.PACKAGE + ".shared_resource_ledger").SharedResourceLedger
        self.ledger = ledger_type(Path(temporary.name) / "quota.sqlite3")
        self.ledger.register_owner("generation-copy", 0)
        self.stop, self.fork_attempts, self.first_lease = None, 0, None
        self.runtime = fixture.R.StandardRegionalRevisiting(2, reserve=self.reserve,
            generator=torch.Generator(device="cpu").manual_seed(19))
        self.payload_token = self.runtime._metadata.lease.token
        self.originals = []
        self.addCleanup(self.close_sources)

        class Owner(I.GenerationMetadataOwner):
            def modules(self): return (owner for _name, owner in self.named_modules())
            def named_modules(self): return iter(self.named)
            def _generate_scoped_iter(self, *_args, **_kwargs):
                yield from ()
                raise AssertionError("constructor custody must never advance generation")

        self.named = []
        for index, name in enumerate(("", "second")):
            owner = Owner()
            owner.config = SimpleNamespace(d_model=2, max_seq_len=4)
            owner.named = self.named
            owner._modules = {"standard_regional": self.runtime}
            owner.last_generation_observations = [{"source": [index]}]
            activity = G.StandardGenerationActivity(owner)
            self.originals.append(activity)
            activity.prepare(torch.tensor([[index + 1]]), generated_length=1)
            setattr(owner, G.ACTIVITY_FIELD, activity)
            self.named.append((name, owner))

    def reserve(self, size, purpose):
        watched = self.stop is not None and purpose == "Standard independent original source identity fork"
        if watched:
            self.fork_attempts += 1
            if self.fork_attempts == 2:
                raise self.stop
        lease = self.ledger.reserve("generation-copy", "ram", size,
            observed_ram_bytes=0, ram_budget_bytes=16 << 20, verified=True)
        if watched:
            self.first_lease = lease
        return lease

    def close_sources(self):
        self.stop = None
        for activity in reversed(self.originals):
            activity.close()
        self.runtime.retry_cleanup()
        self.runtime.close()
        # The original learned buffers still exist. Their acknowledged
        # allocated escrow can wait for a sample; no source/fork is pending.
        with self.ledger._transaction() as db:
            rows = db.execute("SELECT token,state FROM leases WHERE kind='ram'").fetchall()
        self.assertTrue(all(row == (self.payload_token, "allocated") for row in rows), rows)

    def arm_stop(self):
        self.stop = InterruptedError("actual second Standard source copy refused")
        self.fork_attempts, self.first_lease = 0, None
        return self.stop

    def assert_owned_partial_and_retry(self, target, close, baseline):
        copied = target[""][G.ACTIVITY_FIELD]
        self.assertIs(type(copied), G.StandardGenerationActivity)
        self.assertIsNot(copied, self.originals[0])
        self.assertIs(copied.source._custody.lease, self.first_lease)
        self.assertIs(copied.source.window, self.originals[0].source.window)
        self.assertIsNone(target["second"][G.ACTIVITY_FIELD])
        self.assertEqual(self.fork_attempts, 2)
        held = self.ledger.status()["ramEscrowBytes"]
        self.assertGreater(held, baseline)
        acknowledgement = OSError("actual copied source release not acknowledged")
        with patch.object(self.first_lease, "release", side_effect=acknowledgement), \
                self.assertRaises(fixture.R.StandardRegionalCleanupError) as raised:
            close()
        self.assertIs(raised.exception.__cause__, acknowledgement)
        self.assertIs(target[""][G.ACTIVITY_FIELD], copied)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], held)
        close()
        close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], baseline)
        for activity in self.originals:
            self.assertFalse(activity.closed)
            activity.source.validate()

    def test_initial_and_restored_constructor_keep_real_first_copy_after_second_stop(self):
        cooperative = importlib.import_module(fixture.PACKAGE + ".cooperative_generation")
        best_work = importlib.import_module(fixture.PACKAGE + ".best_work")
        cursor_type = importlib.import_module(fixture.PACKAGE + ".generation_cursor").NativeGenerationCursor
        prompt = torch.tensor([[1]])
        baseline = self.ledger.status()["ramEscrowBytes"]
        for restored in (False, True):
            with self.subTest(restored=restored):
                saved = ({name: {G.ACTIVITY_FIELD: activity} for (name, _owner), activity in
                    zip(self.named, self.originals)} if restored else None)
                cursor = (cursor_type(prompt, 1, None, None, [], torch.Generator().get_state(), None,
                    1, 1, 2, {}, {}) if restored else None)
                incoming = ({"cursor": cursor, "invocation": saved, "logProbabilities": [],
                    "result": None, "done": False} if restored else None)
                grant = self.reserve(179, "fixture Best Work branch metadata")
                retirement = best_work.BestWorkRetirement()
                slot = retirement.hold(None, grant.release)
                self.addCleanup(retirement.retry_cleanup)
                stop = self.arm_stop()
                borrowed = (patch.object(cursor, "close", side_effect=AssertionError("borrowed saved cursor"))
                    if cursor is not None else nullcontext())
                with borrowed:
                    with self.assertRaises(InterruptedError) as raised:
                        cooperative.CooperativeNativeGeneration(self.named[0][1], prompt,
                            restored=incoming, _best_work_start_slot=slot)
                    self.assertIs(raised.exception, stop)
                    session = slot[0]
                    self.assertIs(type(session), cooperative.CooperativeNativeGeneration)
                    frame = session.invocation
                    self.assertIs(type(frame), I.GenerationInvocation)
                    self.assert_owned_partial_and_retry(frame.metadata, retirement.retry_cleanup, baseline)
                self.assertIsNone(slot[0])
                self.assertTrue(session.closed)
                if saved is not None:
                    for (name, _owner), activity in zip(self.named, self.originals):
                        self.assertIs(saved[name][G.ACTIVITY_FIELD], activity)

    def test_snapshot_retains_partial_copy_and_refuses_nested_activity_in_data(self):
        frame = I.GenerationInvocation(self.named)
        self.addCleanup(frame.close_ultra_activity)
        baseline = self.ledger.status()["ramEscrowBytes"]
        target = {}
        def close(): I.close_generation_snapshot(target)
        self.addCleanup(close)
        stop = self.arm_stop()
        with self.assertRaises(InterruptedError) as raised:
            frame.snapshot_into(target)
        self.assertIs(raised.exception, stop)
        self.assert_owned_partial_and_retry(target, close, baseline)

        self.stop = None
        target.clear()
        self.assertIs(frame.snapshot_into(target), target)
        self.assertEqual(list(target), list(frame.metadata))
        self.assertEqual(list(target[""]), list(frame.metadata[""]))
        target[""]["last_generation_observations"][0]["source"].append(3)
        self.assertEqual(frame.metadata[""]["last_generation_observations"], [{"source": [0]}])
        close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], baseline)

        # Nested DATA had no typed retirement slot and must not issue a
        # native copy which would disappear on a partially completed row.
        frame.metadata[""]["last_generation_observations"] = [self.originals[0]]
        target.clear()
        self.arm_stop()
        with self.assertRaisesRegex(ValueError, "declared owner field"):
            frame.snapshot_into(target)
        self.assertEqual(self.fork_attempts, 0)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], baseline)


class StandardGenerationCases(unittest.TestCase):
    module = fixture.StandardRegionalCases.module
    keep = fixture.StandardRegionalCases.keep
    close = fixture.StandardRegionalCases.close
    decoder_shell = fixture.StandardRegionalCases.decoder_shell
    def setUp(self):
        fixture.StandardRegionalCases.setUp(self)
        self.frames, self.caches = [], []
        self.addCleanup(self.close_frames)
    def close_frames(self):
        for cache in self.caches:
            if cache is not None: cache.close()
        for frame in reversed(self.frames): frame.close_ultra_activity()
    def frame(self, decoder):
        result = I.GenerationInvocation((name, node) for name, node in decoder.named_modules()
            if isinstance(node, I.GenerationMetadataOwner))
        self.frames.append(result); return result
    def decoder(self):
        value = self.decoder_shell()
        value.standard_regional = self.module()
        value.eval()
        return value
    @torch.no_grad()
    def step(self, decoder, frame, ids, *, frontier, start=0, cache=None, cue=None, uncached=False):
        with frame.activate():
            window = torch.tensor([ids], dtype=torch.long)
            activity = G.invocation_activity(decoder)
            activity.prepare(window, generated_length=frontier, window_start=start, cue=cue)
            if uncached:
                logits, state = decoder._isolated_generation_logits(window, cue)
                result_cache = None
            else:
                logits, result_cache = decoder._generation_step_bounded(window, cue, cache)
                self.caches.append(result_cache)
                state = decoder.last_generation_neural_state
            accepted_before = activity.history.source_frontier
            G.commit_generation_result(state)
            return logits, result_cache, activity, accepted_before

    @torch.no_grad()
    def test_actual_cached_uncached_prefill_share_native_owners_and_persistent_history(self):
        decoder = self.decoder(); cached, reference = self.frame(decoder), self.frame(decoder)
        before = tuple((name, value.clone()) for name, value in decoder.standard_regional.named_buffers())
        a, cache, activity, frontier = self.step(decoder, cached, [1, 3], frontier=2)
        b, _, reference_activity, _ = self.step(decoder, reference, [1, 3], frontier=2, uncached=True)
        self.assertEqual(frontier, 0); self.assertTrue(torch.equal(a, b))
        a, cache, activity, frontier = self.step(decoder, cached, [1, 3, 4], frontier=3, cache=cache)
        b, _, reference_activity, _ = self.step(decoder, reference, [1, 3, 4], frontier=3, uncached=True)
        self.assertEqual(frontier, 2); self.assertTrue(torch.equal(a, b))
        cue = torch.tensor([[.1, -.2]])
        a, cache, activity, _ = self.step(decoder, cached, [3, 4, 5], frontier=4, start=1, cache=cache, cue=cue)
        b, _, reference_activity, _ = self.step(decoder, reference, [3, 4, 5], frontier=4, start=1, cue=cue, uncached=True)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual((activity.history.source_frontier, activity.history.transition_frontier), (4, 4))
        self.assertTrue(torch.equal(activity.history._root.state.activity, reference_activity.history._root.state.activity))
        cue = torch.tensor([[-.2, .4]])
        self.step(decoder, cached, [3, 4, 5], frontier=4, start=1, cache=cache, cue=cue)
        self.assertEqual(activity.history.transition_frontier, 4)
        self.assertTrue(all(torch.equal(value, dict(decoder.standard_regional.named_buffers())[name]) for name, value in before))

    @torch.no_grad()
    def test_private_frame_forks_history_and_failed_trial_does_not_change_selected_frontier(self):
        decoder = self.decoder(); frame = self.frame(decoder)
        _, cache, activity, _ = self.step(decoder, frame, [1], frontier=1)
        saved = frame.snapshot()
        try:
            branch = I.GenerationInvocation(((name, node) for name, node in decoder.named_modules()
                if isinstance(node, I.GenerationMetadataOwner)), restored=saved)
            self.frames.append(branch)
        finally:
            for values in saved.values():
                value = values.get(G.ACTIVITY_FIELD)
                if value is not None: value.close()
        with branch.activate():
            private = G.invocation_activity(decoder)
            window = torch.tensor([[1, 3]])
            private.prepare(window, generated_length=2)
            decoder._generation_step_bounded(window, None, None)
            self.assertEqual(private.history.source_frontier, 1)
            private.pending.close(); private.pending = None
        self.assertEqual(activity.history.source_frontier, 1)
        self.step(decoder, branch, [1, 4], frontier=2)
        self.assertEqual((activity.history.source_frontier, private.history.source_frontier), (1, 2))

    @torch.no_grad()
    def test_actual_cooperative_generation_keeps_history_across_eviction_and_leaves_no_frame_over_yield(self):
        decoder = self.decoder(); decoder.config.max_seq_len = 3
        decoder.language_head.fill_ternary_(0)
        frontiers = []
        def activity(_state, _step, _entropy):
            current = G.invocation_activity(decoder)
            frontiers.append((current.history.source_frontier, current.history.transition_frontier))
        iterator = decoder._generate_scoped_iter(torch.tensor([[1]]), max_new_tokens=5,
            top_k=1, printable_only=False, activity_callback=activity)
        try:
            while True:
                try:
                    next(iterator)
                    self.assertIsNone(I.current_generation_invocation())
                except StopIteration as stopped:
                    generated, entropies = stopped.value
                    break
        finally: iterator.close()
        self.assertEqual(generated.shape[1], 6)
        self.assertEqual(len(entropies), 5)
        self.assertEqual(frontiers, [(index, index) for index in range(1, 6)])
        self.assertIsNone(I.current_generation_invocation())
        self.assertFalse(hasattr(decoder, G.ACTIVITY_FIELD))

    @torch.no_grad()
    def test_private_request_cancellation_discards_candidate_without_rewinding_selected_source(self):
        module = importlib.import_module(fixture.PACKAGE + ".generation_forward")
        decoder = self.decoder(); frame = self.frame(decoder)
        with frame.activate():
            activity = G.invocation_activity(decoder)
            window = torch.tensor([[1, 3]])
            activity.prepare(window, generated_length=2)
            request = module.NativeForwardRequest(decoder, window, None, None, use_cache=False)
            calls = []
            def stopped(): calls.append(True); return len(calls) > 1
            request.run(stopped)
            try:
                with self.assertRaises(InterruptedError): request.take()
            finally: request.close()
            self.assertEqual(activity.history.source_frontier, 0)
            self.assertTrue(activity.pending.closed)
        self.step(decoder, frame, [1, 3], frontier=2)
        self.assertEqual(activity.history.source_frontier, 2)

    @torch.no_grad()
    def test_staged_private_session_retires_pre_forward_activity_and_preserves_branch_result(self):
        cooperative = importlib.import_module(fixture.PACKAGE + ".cooperative_generation")
        decoder = self.decoder(); decoder.language_head.fill_ternary_(0)
        options = dict(max_new_tokens=3, top_k=1, printable_only=False, seed=4)
        expected, entropies = decoder.generate(torch.tensor([[1]]), **options)
        session = cooperative.CooperativeNativeGeneration(decoder, torch.tensor([[1]]), staged_forwards=True, **options)
        self.addCleanup(session.close)
        while not session.done:
            event = session.advance()
            if event is not None and "forwardRequest" in event:
                event["forwardRequest"].run(lambda: False)
        self.assertTrue(torch.equal(session.result[0], expected)); self.assertEqual(session.result[1], entropies)
        self.assertTrue(session.closed)
        self.assertFalse(hasattr(session._frontier_owner[0], "standard_activity"))
        self.assertFalse(any(not state._closed for state in decoder.standard_regional._states))

    @torch.no_grad()
    def test_best_work_qualification_fork_preserves_actual_standard_branch(self):
        wave = importlib.import_module(fixture.PACKAGE + ".best_work_wave")
        forward = importlib.import_module(fixture.PACKAGE + ".generation_forward")
        decoder = self.decoder(); frame = self.frame(decoder)
        binding = G.StandardBestPickBinding(decoder, "best-pick:fixture:17")
        frame.standard_best_pick_binding = binding
        frame.ultra_best_pick_branch_id = binding.require(decoder)
        with frame.activate():
            activity = G.invocation_activity(decoder)
            window = torch.tensor([[1, 3]], dtype=torch.long)
            activity.prepare(window, generated_length=2)
            request = forward.NativeForwardRequest(decoder, window, None, None, use_cache=False)
        self.addCleanup(request.close)
        executor = wave.BestWorkWaveExecutor(None, flags=None, cancelled=lambda: False)
        with ExitStack() as lifetime:
            [trial] = executor._forks(None, (request,), lifetime)
            trial.run(lambda: False)
            if trial.error is not None: raise trial.error
            self.assertIs(trial.invocation.standard_best_pick_binding, binding)
            self.assertEqual(trial.invocation.ultra_best_pick_branch_id, binding.require(decoder))
            with trial.invocation.activate():
                cloned = G.invocation_activity(decoder)
                self.assertIsNot(cloned, activity)
                self.assertIsNot(cloned.history, activity.history)
                logits, _cache, state = trial.take()
                G.commit_generation_result(state)
                self.assertEqual(cloned.history.source_frontier, 2)
            self.assertEqual(activity.history.source_frontier, 0)
            self.assertFalse(request.done)
            request.run(lambda: False)
            with frame.activate():
                actual, _cache, state = request.take()
                G.commit_generation_result(state)
                self.assertTrue(torch.equal(actual, logits))
                self.assertEqual(activity.history.source_frontier, 2)

    def test_best_work_timing_fork_rejects_foreign_and_changed_branch_bindings(self):
        decoder, foreign = self.decoder(), self.decoder()
        original, clone = self.frame(decoder), self.frame(decoder)
        branch = "best-pick:fixture:17"
        original.ultra_best_pick_branch_id = branch
        for binding, match in ((G.StandardBestPickBinding(foreign, branch), "another exact invocation owner"),
                               (G.StandardBestPickBinding(decoder, branch + ":changed"), "original branch identity"),
                               (object(), "exact typed branch binding")):
            with self.subTest(match=match):
                original.standard_best_pick_binding = binding
                with self.assertRaisesRegex(ValueError, match):
                    clone.inherit_best_work_branch_from(original, decoder)
                self.assertIs(original.standard_best_pick_binding, binding)
                self.assertNotIn("standard_best_pick_binding", vars(clone))
                self.assertNotIn("ultra_best_pick_branch_id", vars(clone))

    @torch.no_grad()
    def test_wave_proof_covers_pending_candidate_and_rejects_raw_mutation_without_extra_forks(self):
        wave_module = importlib.import_module(fixture.PACKAGE + ".best_work_wave")
        history_module = importlib.import_module(fixture.PACKAGE + ".standard_regional_history")
        decoder = self.decoder(); frame = self.frame(decoder)
        executor = wave_module.BestWorkWaveExecutor(None, flags=None, cancelled=lambda: False)
        with frame.activate():
            activity = G.invocation_activity(decoder)
            window = torch.tensor([[1]])
            activity.prepare(window, generated_length=1)
            decoder._generation_step_bounded(window, None, None)
            original_charges = dict(self.ledger.held)
            proof = executor._metadata(SimpleNamespace(_hash_tensor=history_module._tensor_sha), frame.metadata_view())
            self.assertIsNotNone(proof[""][G.ACTIVITY_FIELD]["candidate"])
            self.assertEqual(self.ledger.held, original_charges)
            mutated = [False]
            def changed(tensor):
                if not mutated[0]:
                    activity.pending.candidate.state.activity.data.add_(1)
                    mutated[0] = True
                return history_module._tensor_sha(tensor)
            with self.assertRaisesRegex(RuntimeError, "activity changed"):
                executor._metadata(SimpleNamespace(_hash_tensor=changed), frame.metadata_view())
            self.assertEqual(activity.history.source_frontier, 0)
            activity.pending.close(); activity.pending = None

    @torch.no_grad()
    def test_saved_cursor_wire_exact_source_seal_then_actual_resume_preserves_history_and_rng(self):
        """Wire+real method qualifier, not a full brain checkpoint/load claim."""
        codec = importlib.import_module(fixture.PACKAGE + ".execution_state_codec")
        compatibility = importlib.import_module(fixture.PACKAGE + ".execution_compatibility")
        cursor_module = importlib.import_module(fixture.PACKAGE + ".generation_cursor")
        decoder = self.decoder(); decoder.config.max_seq_len = 3
        decoder.language_head.fill_ternary_(0)
        inputs = torch.tensor([[1]])
        options = dict(max_new_tokens=5, top_k=1, printable_only=False, seed=13)
        global_rng = torch.random.get_rng_state().clone()
        expected, expected_entropy = decoder.generate(inputs, **options)
        calls = []
        def suspend(): calls.append(True); return len(calls) == 3
        with self.assertRaises(cursor_module.NativeGenerationSuspended) as raised:
            decoder.generate(inputs, suspension_check=suspend, **options)
        original = raised.exception.cursor
        self.addCleanup(original.close)
        self.assertEqual(original.standard_activity.history.source_frontier, 2)
        source_seal = compatibility.capture_execution_compatibility("cpu")
        for name in ("standard_regional.py", "standard_regional_layout.py", "standard_regional_history.py", "standard_regional_generation.py",
                "standard_regional_tensor_read.py"):
            self.assertIn(name, source_seal["declaration"]["kernels"])
        with tempfile.TemporaryDirectory(prefix="omni-standard-generation-wire-") as directory:
            writer = codec.ExecutionStateWriter(directory)
            tree = writer.encode(original)
            self.assertEqual(tree["kind"], "standard-regional-generation-v3")
            reader = codec.ExecutionStateReader(directory, writer.files, pager=None, device="cpu")
            try:
                restored = reader.decode(tree)
                compatibility.require_execution_compatibility(source_seal, "cpu")
                restored.bind_verified_cache(decoder)
                self.assertEqual(restored.standard_activity.history.source_frontier, 2)
                self.assertNotEqual(restored.standard_activity.history._root.state.activity.data_ptr(),
                    original.standard_activity.history._root.state.activity.data_ptr())
                generated, entropies = decoder.generate(inputs, resume_cursor=restored, **options)
                self.assertTrue(torch.equal(expected, generated))
                self.assertEqual(expected_entropy, entropies)
            finally: reader.close()
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))

    @torch.no_grad()
    def test_actual_attention_kv_block_preserves_cached_eviction_and_saved_continuation(self):
        decoder = self.decoder()
        decoder.config.n_heads, decoder.config.d_ff, decoder.config.dropout = 1, 4, 0.
        with fixture.N.native_packed_initialization(torch.Generator().manual_seed(12)):
            decoder.blocks.append(fixture.N.DecoderBlock(decoder.config))
        decoder.eval(); decoder.config.max_seq_len = 3
        decoder.language_head.fill_ternary_(0)
        cached, reference = self.frame(decoder), self.frame(decoder)
        a, cache, _, _ = self.step(decoder, cached, [1, 3], frontier=2)
        b, _, _, _ = self.step(decoder, reference, [1, 3], frontier=2, uncached=True)
        self.assertTrue(torch.equal(a, b)); self.assertEqual(len(cache.attention), 1)
        a, cache, _, _ = self.step(decoder, cached, [1, 3, 4], frontier=3, cache=cache)
        b, _, _, _ = self.step(decoder, reference, [1, 3, 4], frontier=3, uncached=True)
        self.assertTrue(torch.equal(a, b))
        a, cache, activity, _ = self.step(decoder, cached, [3, 4, 5], frontier=4, start=1, cache=cache)
        b, _, other, _ = self.step(decoder, reference, [3, 4, 5], frontier=4, start=1, uncached=True)
        self.assertTrue(torch.equal(a, b)); self.assertTrue(torch.equal(activity.history._root.state.activity, other.history._root.state.activity))
        cursor_module = importlib.import_module(fixture.PACKAGE + ".generation_cursor")
        options = dict(max_new_tokens=4, top_k=1, printable_only=False, seed=7)
        expected, entropies = decoder.generate(torch.tensor([[1]]), **options)
        calls = []
        def suspend(): calls.append(True); return len(calls) == 3
        with self.assertRaises(cursor_module.NativeGenerationSuspended) as raised:
            decoder.generate(torch.tensor([[1]]), suspension_check=suspend, **options)
        saved = raised.exception.cursor; self.addCleanup(saved.close)
        self.assertEqual(len(saved.cache.attention), 1)
        actual, resumed_entropy = decoder.generate(torch.tensor([[1]]), resume_cursor=saved, **options)
        self.assertTrue(torch.equal(expected, actual)); self.assertEqual(entropies, resumed_entropy)

    @torch.no_grad()
    def test_staged_best_pick_wire_resume_keeps_original_private_frontier_and_never_replays_draws(self):
        cooperative = importlib.import_module(fixture.PACKAGE + ".cooperative_generation")
        codec = importlib.import_module(fixture.PACKAGE + ".execution_state_codec")
        decoder = self.decoder(); decoder.config.max_seq_len = 3
        decoder.language_head.fill_ternary_(0)
        inputs, options = torch.tensor([[1]]), dict(max_new_tokens=5, top_k=1, printable_only=False, seed=9)
        global_rng = torch.random.get_rng_state().clone()
        expected, entropies = decoder.generate(inputs, **options)
        session = cooperative.CooperativeNativeGeneration(decoder, inputs, staged_forwards=True,
            best_pick_branch_id="best-pick:0:9", **options)
        self.addCleanup(session.close)
        while True:
            event = session.advance()
            if event is not None and "forwardRequest" in event:
                if len(session.log_probabilities) == 2: break
                event["forwardRequest"].run(lambda: False)
        held = dict(self.ledger.held)
        session.layer_loop_evidence()
        self.assertEqual(self.ledger.held, held)  # A proof must not fork more activity.
        frozen = session.freeze()
        self.addCleanup(lambda: I.close_generation_snapshot(frozen["invocation"]))
        self.addCleanup(frozen["cursor"].close)
        self.assertEqual(frozen["cursor"].standard_activity.history.source_frontier, 2)
        self.assertEqual(len(frozen["logProbabilities"]), 2)
        with tempfile.TemporaryDirectory(prefix="omni-standard-best-pick-wire-") as directory:
            writer = codec.ExecutionStateWriter(directory)
            tree = writer.encode(frozen)
            reader = codec.ExecutionStateReader(directory, writer.files, pager=None, device="cpu")
            try:
                restored = reader.decode(tree)
                restored["cursor"].bind_verified_cache(decoder)
                resumed = cooperative.CooperativeNativeGeneration(decoder, inputs, staged_forwards=True,
                    restored=restored, best_pick_branch_id="best-pick:0:9", **options)
                try:
                    while not resumed.done:
                        event = resumed.advance()
                        if event is not None and "forwardRequest" in event:
                            event["forwardRequest"].run(lambda: False)
                    self.assertTrue(torch.equal(resumed.result[0], expected))
                    self.assertEqual(resumed.result[1], entropies)
                    self.assertEqual(len(resumed.log_probabilities), 5)
                finally: resumed.close()
            finally: reader.close()
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))

    @torch.no_grad()
    def test_private_and_selected_visible_best_pick_replay_use_same_typed_compartments(self):
        cooperative = importlib.import_module(fixture.PACKAGE + ".cooperative_generation")
        replay = importlib.import_module(fixture.PACKAGE + ".best_work_chat")
        decoder, inputs = self.decoder(), torch.tensor([[1]])
        private, visible, ordinary = [], [], []
        def observe(target):
            def callback(_state, _step, _entropy):
                current = G.invocation_activity(decoder).history._root.state
                target.append(tuple(None if value is None else value.clone() for value in
                    (current.activity, current.recent_input, current.branches)))
            return callback
        options = dict(max_new_tokens=4, top_k=2, printable_only=False, seed=17, temperature=.65)
        session = cooperative.CooperativeNativeGeneration(decoder, inputs,
            best_pick_branch_id="best-pick:0:17", activity_callback=observe(private), **options)
        try:
            while not session.done: session.advance()
            kwargs = replay.standard_selected_replay_scope(decoder, {"standardBestPickBranchId": "best-pick:0:17"})
            generated, entropies = decoder.generate(inputs, activity_callback=observe(visible), **kwargs, **options)
            self.assertTrue(torch.equal(generated, session.result[0])); self.assertEqual(entropies, session.result[1])
            self.assertEqual(len(private), len(visible))
            for original, selected in zip(private, visible):
                self.assertIsNotNone(original[2])
                for before, after in zip(original, selected): self.assertTrue(torch.equal(before, after))
            decoder.generate(inputs, activity_callback=observe(ordinary), **options)
            self.assertTrue(all(row[2] is None for row in ordinary))
        finally: session.close()


if __name__ == "__main__": unittest.main()
