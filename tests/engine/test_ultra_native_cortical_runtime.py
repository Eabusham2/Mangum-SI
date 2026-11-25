"""Actual decoder method boundaries with tiny operators, never a model ctor."""
from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_ultra_torch_cortex import UltraTorchCortexTests as _Fixture, PACKAGE, torch, X, T


N = importlib.import_module(PACKAGE + ".model")
R = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")
I = importlib.import_module(PACKAGE + ".generation_invocation")


class _Embedding(torch.nn.Module):
    def forward(self, ids):
        return ids.to(torch.float64).unsqueeze(-1) / 40


class _Head(torch.nn.Module):
    def forward(self, hidden):
        return hidden * torch.linspace(-.5, .5, 259, dtype=hidden.dtype, device=hidden.device)


class _Scalar(torch.nn.Module):
    def __init__(self, value):
        super().__init__(); self.value = value
    def forward(self): return self.value


class _Workspace(torch.nn.Module):
    slots = query_chunk_slots = 1
    def causal_summaries(self, hidden, attention_mask=None, _inference_cache=None):
        if callable(getattr(self, "probe", None)): self.probe()
        sums = hidden.cumsum(dim=1)
        result = sums / torch.arange(1, hidden.shape[1] + 1, device=hidden.device).reshape(1, -1, 1)
        if _inference_cache is not None:
            _inference_cache.append(SimpleNamespace(total=sums[:, -1:], count=hidden.shape[1], close=lambda: None))
        return result
    def causal_step(self, hidden, cache):
        state = cache[0]
        sums = hidden.cumsum(dim=1) + state.total
        result = sums / torch.arange(state.count + 1, state.count + hidden.shape[1] + 1,
            device=hidden.device).reshape(1, -1, 1)
        state.total, state.count = sums[:, -1:], state.count + hidden.shape[1]
        return result


def decoder(case, *, region=None, defer_eval=False):
    # Use the actual class/methods, without allocating an OmniDecoder/model.
    value = object.__new__(N.OmniDecoder)
    torch.nn.Module.__init__(value)
    value.config = SimpleNamespace(max_seq_len=12, d_model=1, d_ff=2, vocab_size=259,
        gradient_checkpointing=False, n_layers=0)
    value.native_core_pager = None
    value.embedding, value.global_workspace = _Embedding(), _Workspace()
    value.workspace_strength, value.memory_strength = _Scalar(.12), _Scalar(.15)
    value.memory_projection, value.final_norm = torch.nn.Identity(), torch.nn.Identity()
    value.language_head, value.action_policy = _Head(), torch.nn.Identity()
    value.blocks, value.experts, value.expert_prototypes = torch.nn.ModuleList(), torch.nn.ModuleList(), torch.nn.ModuleList()
    region = region or case.region("native:runtime:" + str(len(case.regions)), width=1)
    value._ultra_cortical_region = region
    value.__dict__[X.OWNER_REGISTRY] = region.projection_owners
    value.__dict__[X.CORTICAL_REGISTRY] = (region.control_owner,)
    if not defer_eval: value.eval()
    return value


class _Region(torch.nn.Module):
    def __init__(self, child):
        super().__init__(); self.decoder, self.config = child, child.config
    def condition(self, hidden, recurrent_state=None, return_state=False):
        value = hidden * .05
        return (value, None) if return_state else value


def connected(children):
    Z = importlib.import_module(PACKAGE + ".connected_regions")
    result = object.__new__(Z.ConnectedOmniDecoder)
    torch.nn.Module.__init__(result)
    result.regions = torch.nn.ModuleList(_Region(child) for child in children)
    result.widths = tuple(child.config.d_model for child in children)
    width = sum(result.widths)
    result.config = SimpleNamespace(max_seq_len=12, d_model=width, idea_dim=width, d_ff=2 * width,
        vocab_size=259, gradient_checkpointing=False, n_layers=0)
    result.native_core_pager = None
    result.embedding = Z._JoinedEmbedding(result.regions, result.widths)
    result.final_norm = Z._JoinedNorm(result.regions, result.widths)
    result.language_head = Z._JoinedHead(result.regions, result.widths, "language_head")
    result.action_policy = Z._JoinedHead(result.regions, result.widths, "action_policy")
    result.workspace_exchange, result.cortical_exchange = torch.nn.Identity(), torch.nn.Identity()
    result.global_workspace = Z._JoinedWorkspace(result.regions, result.widths, result.workspace_exchange)
    result.blocks, result.experts, result.expert_prototypes = torch.nn.ModuleList(), torch.nn.ModuleList(), torch.nn.ModuleList()
    regions = [module for child in children for module in child.modules() if type(module) is X.UltraTorchCorticalRegion]
    result.__dict__[X.OWNER_REGISTRY] = tuple(owner for region in regions for owner in region.projection_owners)
    result.__dict__[X.CORTICAL_REGISTRY] = tuple(region.control_owner for region in regions)
    result.eval()
    return result


def frame(decoder):
    return I.GenerationInvocation((name, owner) for name, owner in decoder.named_modules()
        if isinstance(owner, I.GenerationMetadataOwner))


def advance(value, scope, tokens, *, cache=None, start=0, exact_count=0, exact_proof=None,
            observations=(), cached=True, commit=True):
    with scope.activate(), torch.no_grad():
        activity = R.invocation_activity(value)
        activity.prepare(tokens, generated_length=start + tokens.shape[1] - exact_count, window_start=start,
            exact_count=exact_count, exact_proof=exact_proof, observations=observations)
        if cached:
            logits, cache = value._generation_step(tokens, None, cache)
            neural = value.last_generation_neural_state
        else:
            logits, neural = value._isolated_generation_logits(tokens, None)
            cache = None
        if commit: R.commit_generation_result(neural)
        return logits, cache, neural


class UltraNativeCorticalRuntimeTests(unittest.TestCase):
    setUp = _Fixture.setUp
    cleanup = _Fixture.cleanup
    region = _Fixture.region
    sequence = _Fixture.sequence

    def owned_frame(self, value):
        result = frame(value)
        self.addCleanup(result.close_ultra_activity)
        return result

    def test_actual_full_and_cached_methods_have_same_causal_source_trajectory(self):
        value = decoder(self)
        cached, reference = self.owned_frame(value), self.owned_frame(value)
        cache = None
        for length in (2, 3, 4):
            tokens = torch.tensor([[4, 8, 12, 16][:length]])
            left, cache, _state = advance(value, cached, tokens, cache=cache)
            right, _none, _state = advance(value, reference, tokens, cached=False)
            torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-12)
        for scope in (cached, reference):
            session = scope.state_for(value)[R.ACTIVITY_FIELD].sessions[value._ultra_cortical_region.owner_id]
            self.assertEqual(session.frontier, 4)
            self.assertEqual(session.cursor.next_index, 4)
            self.assertEqual(len(session.history.keys), 4)
        cache.close()

    def test_unselected_actual_result_cannot_advance_accepted_activity(self):
        value = decoder(self)
        scope = self.owned_frame(value)
        _logits, _cache, first = advance(value, scope, torch.tensor([[4, 8]]), cached=False, commit=False)
        _logits, _cache, selected = advance(value, scope, torch.tensor([[4, 8]]), cached=False, commit=False)
        activity = scope.state_for(value)[R.ACTIVITY_FIELD]
        self.assertFalse(activity.sessions)
        R.commit_generation_result(selected)
        session = activity.sessions[value._ultra_cortical_region.owner_id]
        self.assertEqual(session.cursor.next_index, 2)
        with self.assertRaisesRegex(ValueError, "stale"):
            R.commit_generation_result(first)
        first._ultra_cortical_trial.close()

    def test_eviction_and_parameter_cache_recompute_do_not_readmit_tokens(self):
        value = decoder(self)
        scope = self.owned_frame(value)
        _logits, cache, _state = advance(value, scope, torch.tensor([[4, 8, 12]]))
        cache.close()
        _logits, cache, _state = advance(value, scope, torch.tensor([[8, 12, 16]]), start=1)
        session = scope.state_for(value)[R.ACTIVITY_FIELD].sessions[value._ultra_cortical_region.owner_id]
        self.assertEqual((session.frontier, session.cursor.next_index), (4, 4))
        cache.close()
        _logits, _none, _state = advance(value, scope, torch.tensor([[8, 12, 16]]), start=1, cached=False)
        self.assertEqual(scope.state_for(value)[R.ACTIVITY_FIELD].sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 4)

    def test_exact_memory_observation_and_internal_cycle_have_separate_once_only_ids(self):
        value = decoder(self)
        scope = self.owned_frame(value)
        proof = dict(requestId="r1", snapshotId="s1", snapshotSha256="a" * 64, encodingSha256="b" * 64,
            brainId="b", turnId="t")
        advance(value, scope, torch.tensor([[4, 8]]), cached=False)
        tokens = torch.tensor([[101, 102, 4, 8]])
        advance(value, scope, tokens, exact_count=2, exact_proof=proof, observations=("tool:1",), cached=False)
        activity = scope.state_for(value)[R.ACTIVITY_FIELD]
        session = activity.sessions[value._ultra_cortical_region.owner_id]
        self.assertEqual(session.cursor.next_index, 5)
        advance(value, scope, tokens, exact_count=2, exact_proof=proof, observations=("tool:1",), cached=False)
        self.assertEqual(activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 5)
        activity.internal_cycle()
        advance(value, scope, tokens, exact_count=2, exact_proof=proof, observations=("tool:1",), cached=False)
        self.assertEqual(activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 6)

    def test_frontier_and_real_history_are_forked_in_actual_invocation_snapshots(self):
        value = decoder(self)
        original = self.owned_frame(value)
        advance(value, original, torch.tensor([[4, 8]]), cached=False)
        snapshot = original.snapshot()
        restored = I.GenerationInvocation(((name, owner) for name, owner in value.named_modules()
            if isinstance(owner, I.GenerationMetadataOwner)), restored=snapshot)
        self.addCleanup(restored.close_ultra_activity)
        snapshot[""][R.ACTIVITY_FIELD].close()
        advance(value, restored, torch.tensor([[4, 8, 12]]), cached=False)
        a = original.state_for(value)[R.ACTIVITY_FIELD].sessions[value._ultra_cortical_region.owner_id]
        b = restored.state_for(value)[R.ACTIVITY_FIELD].sessions[value._ultra_cortical_region.owner_id]
        self.assertEqual((a.cursor.next_index, b.cursor.next_index), (2, 3))
        self.assertNotEqual(a.history.keys, b.history.keys)

    def test_resource_refusal_is_before_any_accepted_source_publication(self):
        value = decoder(self)
        scope = self.owned_frame(value)
        advance(value, scope, torch.tensor([[4, 8]]), cached=False)
        activity = scope.state_for(value)[R.ACTIVITY_FIELD]
        before = activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index
        self.ledger.deny = "cortical readout index"
        with self.assertRaises(T.UltraTemporalPause):
            advance(value, scope, torch.tensor([[4, 8, 12]]), cached=False)
        self.ledger.deny = None
        self.assertEqual(activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, before)
        advance(value, scope, torch.tensor([[4, 8, 12]]), cached=False)
        self.assertEqual(activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 3)

    def test_real_best_pick_scope_not_just_policy_toggle_drives_dendritic_state(self):
        value = decoder(self)
        value._ultra_cortical_region.best_pick_enabled = True
        ordinary, search = self.owned_frame(value), self.owned_frame(value)
        search.ultra_best_pick_branch_id = "best-pick:actual-branch"
        tokens = torch.tensor([[4, 8, 12, 16]])
        advance(value, ordinary, tokens, cached=False)
        advance(value, search, tokens, cached=False)
        key = value._ultra_cortical_region.owner_id
        a = ordinary.state_for(value)[R.ACTIVITY_FIELD].sessions[key].cursor
        b = search.state_for(value)[R.ACTIVITY_FIELD].sessions[key].cursor
        self.assertTrue(torch.equal(a.states["I"]["branch0"], torch.zeros_like(a.states["I"]["branch0"])))
        self.assertFalse(torch.equal(b.states["I"]["branch0"], a.states["I"]["branch0"]))

    def test_actual_generate_suspends_and_exact_typed_codec_resumes_without_source_replay(self):
        value = decoder(self)
        prompt = torch.tensor([[4, 8]])
        options = dict(max_new_tokens=3, printable_only=False, seed=5, top_k=1, use_cache=False)
        expected, expected_entropy = value.generate(prompt, **options)
        calls = []
        with self.assertRaises(N.NativeGenerationSuspended) as raised:
            value.generate(prompt, **options, activity_callback=lambda *_: calls.append(1),
                suspension_check=lambda: len(calls) == 1)
        original = raised.exception.cursor
        self.addCleanup(original.close)
        self.assertEqual(original.ultra_activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 2)
        codec = importlib.import_module(PACKAGE + ".execution_state_codec")
        directory = Path(self.temporary.name) / "activity-wire"
        directory.mkdir()
        writer = codec.ExecutionStateWriter(directory)
        tree = writer.encode(original)
        self.assertEqual(tree["kind"], "ultra-generation-v1")
        original.close()
        reader = codec.ExecutionStateReader(directory, writer.files, pager=None, device="cpu")
        self.addCleanup(reader.close)
        restored = reader.decode(tree)
        self.addCleanup(restored.close)
        with self.assertRaisesRegex(ValueError, "verified bound"):
            value.generate(prompt, **options, resume_cursor=restored)
        restored.bind_verified_cache(value)
        reader.release()
        actual, actual_entropy = value.generate(prompt, **options, resume_cursor=restored)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual_entropy, expected_entropy)

    def test_actual_resource_pause_transfers_frontier_without_allocating_a_copy(self):
        value = decoder(self)
        prompt = torch.tensor([[4, 8]])
        options = dict(max_new_tokens=3, printable_only=False, seed=5, top_k=1, use_cache=False)
        expected, entropy = value.generate(prompt, **options)
        def after_first(*_args):
            self.ledger.deny = "cortical readout index"
        with self.assertRaises(N.NativeGenerationSuspended) as raised:
            value.generate(prompt, **options, activity_callback=after_first)
        cursor = raised.exception.cursor
        self.addCleanup(cursor.close)
        self.assertIsInstance(raised.exception.resource_pause, T.UltraTemporalPause)
        self.assertEqual(cursor.ultra_activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 2)
        self.assertEqual(cursor.ultra_activity.pending["generatedLength"], 3)
        self.ledger.deny = None
        actual, actual_entropy = value.generate(prompt, **options, resume_cursor=cursor)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual_entropy, entropy)

    def test_ordinary_cursor_encoding_keeps_its_exact_field_tree_and_has_no_ultra_marker(self):
        G = importlib.import_module(PACKAGE + ".generation_cursor")
        codec = importlib.import_module(PACKAGE + ".execution_state_codec")
        generator = torch.Generator().manual_seed(3)
        ordinary = G.NativeGenerationCursor(torch.tensor([[4, 8]]), 2, None, None, [], generator.get_state(),
            None, 2, 2, 3, {"context_capacity": 12}, {})
        directory = Path(self.temporary.name) / "ordinary-wire"
        directory.mkdir()
        writer = codec.ExecutionStateWriter(directory)
        encoded = writer.encode(ordinary)
        self.assertEqual(encoded["kind"], "generation")
        expected_fields = ("generated", "input_length", "memory_bias", "cache", "entropies", "rng_state",
            "text_boundaries", "last_text_boundary", "emission_start", "token_budget", "options", "metadata",
            "resumed_conditioning", "window_start", "exact_context_tokens", "exact_context_proof", "pending_activity")
        self.assertEqual(tuple(vars(ordinary)), expected_fields)
        self.assertEqual(tuple(key for key, _value in encoded["fields"]["entries"]), expected_fields)
        self.assertNotIn("ultra_activity", vars(ordinary))

    def test_connected_and_nested_actual_overrides_use_all_region_cursors_once(self):
        children = [decoder(self) for _index in range(3)]
        for value in (connected(children[:2]), connected((connected(children[:2]), children[2]))):
            cached, reference = self.owned_frame(value), self.owned_frame(value)
            cache = None
            for length in (2, 3, 4):
                tokens = torch.tensor([[4, 8, 12, 16][:length]])
                a, cache, _state = advance(value, cached, tokens, cache=cache)
                b, _none, _state = advance(value, reference, tokens, cached=False)
                torch.testing.assert_close(a, b, rtol=1e-7, atol=1e-9)
            cache.close()
            for scope in (cached, reference):
                sessions = scope.state_for(value)[R.ACTIVITY_FIELD].sessions
                self.assertEqual(len(sessions), len(R._regions(value)))
                self.assertTrue(all(session.cursor.next_index == 4 and session.frontier == 4 for session in sessions.values()))
            # Eviction replays only historical readouts, never source admission.
            advance(value, cached, torch.tensor([[8, 12, 16, 20]]), start=1, cached=False)
            self.assertTrue(all(session.cursor.next_index == 5 for session in cached.state_for(value)[R.ACTIVITY_FIELD].sessions.values()))

    def test_actual_factory_execution_gate_covers_compute_but_never_generator_yield(self):
        B = importlib.import_module(PACKAGE + ".ultra_native_construction")
        backend = B.UltraNativeConstruction("native:runtime:domain", seed=41, resources=self.ledger.hooks())
        self.addCleanup(backend.close)
        result = backend.build(lambda: decoder(self, region=backend.construct_cortical_region(1), defer_eval=True))
        self.addCleanup(result.close)
        value, domain = result.module, result.registry_domain
        value.eval()
        calls = []
        value.global_workspace.probe = lambda: calls.append(domain.execution_status()["activeReadLeases"])
        iterator = value._generate_scoped_iter(torch.tensor([[4, 8]]), max_new_tokens=2,
            printable_only=False, seed=5, top_k=1, use_cache=False)
        try:
            next(iterator)
            self.assertTrue(calls and min(calls) > 0)
            self.assertEqual(domain.execution_status()["activeReadLeases"], 0)
            self.assertIsNone(I.current_generation_invocation())
        finally:
            iterator.close()
        self.assertEqual(domain.execution_status()["activeReadLeases"], 0)

    def test_changed_learned_generation_refuses_selected_old_probe(self):
        value = decoder(self)
        scope = self.owned_frame(value)
        _logits, _cache, neural = advance(value, scope, torch.tensor([[4, 8]]), cached=False, commit=False)
        owner = value._ultra_cortical_region.projection_owners[0]
        owner.set_extra_state(owner.get_extra_state())
        with self.assertRaisesRegex(RuntimeError, "changed before"):
            R.commit_generation_result(neural)
        self.assertFalse(scope.state_for(value)[R.ACTIVITY_FIELD].sessions)
        neural._ultra_cortical_trial.close()

    def test_reserve_callbacks_cannot_close_or_change_active_accepted_or_private_state(self):
        value = decoder(self)
        scope = self.owned_frame(value)
        advance(value, scope, torch.tensor([[4, 8]]), cached=False)
        activity = scope.state_for(value)[R.ACTIVITY_FIELD]
        errors = []
        def probe(_purpose):
            trial = R._TRIAL.get()
            if trial is None or trial._phase != "forward": return
            for operation in (activity.close, activity.internal_cycle, trial.commit, trial.close,
                    trial.candidate.close):
                try: operation()
                except RuntimeError: errors.append(1)
                else: self.fail("resource callback inherited a cortical publication capability")
        self.ledger.callback = probe
        advance(value, scope, torch.tensor([[4, 8, 12]]), cached=False)
        self.ledger.callback = None
        self.assertTrue(errors)
        self.assertEqual(activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 3)

    def test_actual_training_forward_joins_control_and_projection_commit_once(self):
        value = decoder(self)
        value.train()
        tokens = torch.tensor([[4, 8, 12, 16], [7, 11, 0, 0]])
        mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
        region = value._ultra_cortical_region
        with N.packed_online_step((value,), max_scratch_synapses=100):
            output = value.forward(tokens, labels=tokens, attention_mask=mask)
            output["loss"].backward()
            self.assertEqual(region.control_owner.revision, 0)
        self.assertEqual(region.control_owner.revision, 1)
        self.assertTrue(all(owner.revision == 1 for owner in region.projection_owners))
        self.assertTrue(torch.equal(output["hidden"][1, 2:], torch.zeros_like(output["hidden"][1, 2:])))

    def test_read_only_actual_forward_never_requires_or_mutates_learning(self):
        value = decoder(self)
        region = value._ultra_cortical_region
        before = region.control_owner.get_extra_state()
        with torch.no_grad():
            output = value.forward(torch.tensor([[4, 8, 12, 16]]))
        self.assertEqual(output["hidden"].shape, (1, 4, 1))
        self.assertEqual(region.control_owner.get_extra_state(), before)
        self.assertTrue(all(owner.revision == 0 for owner in region.projection_owners))

    def test_actual_staged_best_pick_worker_delivers_only_its_joined_activity(self):
        K = importlib.import_module(PACKAGE + ".cooperative_generation")
        value = decoder(self)
        value._ultra_cortical_region.best_pick_enabled = True
        left = K.CooperativeNativeGeneration(value, torch.tensor([[4, 8]]), max_new_tokens=2,
            printable_only=False, top_k=1, seed=3, use_cache=False, staged_forwards=True,
            best_pick_branch_id="best-pick:left")
        right = K.CooperativeNativeGeneration(value, torch.tensor([[4, 8]]), max_new_tokens=2,
            printable_only=False, top_k=1, seed=4, use_cache=False, staged_forwards=True,
            best_pick_branch_id="best-pick:right")
        self.addCleanup(left.close); self.addCleanup(right.close)
        for session in (left, right):
            event = session.advance()
            request = event["forwardRequest"]
            request.run(lambda: False)
            if request.error is not None: raise request.error
            activity = session.invocation.state_for(value)[R.ACTIVITY_FIELD]
            self.assertFalse(activity.sessions)
            session.advance()
            self.assertEqual(activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 2)
        self.assertIsNone(I.current_generation_invocation())
        a = left.invocation.state_for(value)[R.ACTIVITY_FIELD]
        b = right.invocation.state_for(value)[R.ACTIVITY_FIELD]
        self.assertNotEqual(a.branch_id, b.branch_id)
        self.assertIsNot(a.sessions[value._ultra_cortical_region.owner_id].cursor,
            b.sessions[value._ultra_cortical_region.owner_id].cursor)

    def test_native_paged_real_readouts_survive_closed_export_and_verified_resume(self):
        W = importlib.import_module(PACKAGE + ".working_attention_paging")
        codec = importlib.import_module(PACKAGE + ".execution_state_codec")
        root = Path(self.temporary.name)
        pager = W.WorkingAttentionPager(root / "readout-old", resident_budget_bytes=0,
            scratch_budget_bytes=65536, device_tile_budget_bytes=65536, page_tokens=2)
        self.addCleanup(pager.close)
        value = decoder(self)
        value.configure_working_attention(pager)
        prompt = torch.tensor([[4, 8]])
        options = dict(max_new_tokens=3, printable_only=False, seed=5, top_k=1, use_cache=False)
        expected, entropy = value.generate(prompt, **options)
        calls = []
        with self.assertRaises(N.NativeGenerationSuspended) as raised:
            value.generate(prompt, **options, activity_callback=lambda *_: calls.append(1),
                suspension_check=lambda: len(calls) == 1)
        original = raised.exception.cursor
        self.addCleanup(original.close)
        history = original.ultra_activity.sessions[value._ultra_cortical_region.owner_id].history
        self.assertIs(type(history.sequence), W.PagedTensorSequence)
        self.assertFalse(history.values)
        directory = root / "readout-wire"; directory.mkdir()
        writer = codec.ExecutionStateWriter(directory)
        tree = writer.encode(original)
        original.close()
        self.assertEqual(pager.status()["livePages"], 0)
        pager.close()
        restored_pager = W.WorkingAttentionPager(root / "readout-restored", resident_budget_bytes=0,
            scratch_budget_bytes=65536, device_tile_budget_bytes=65536, page_tokens=2)
        self.addCleanup(restored_pager.close)
        value.configure_working_attention(restored_pager)
        reader = codec.ExecutionStateReader(directory, writer.files, pager=restored_pager, device="cpu")
        self.addCleanup(reader.close)
        restored = reader.decode(tree)
        self.addCleanup(restored.close)
        restored.bind_verified_cache(value)
        reader.release()
        actual, actual_entropy = value.generate(prompt, **options, resume_cursor=restored)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual_entropy, entropy)
        self.assertEqual(restored_pager.status()["livePages"], 0)

    def test_postadoption_retirement_fault_reports_committed_source_and_keeps_retry(self):
        value = decoder(self)
        scope = self.owned_frame(value)
        _logits, _cache, neural = advance(value, scope, torch.tensor([[4, 8]]), cached=False, commit=False)
        activity = scope.state_for(value)[R.ACTIVITY_FIELD]
        self.ledger.release_failure = "pending source descriptor"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            R.commit_generation_result(neural)
        self.assertTrue(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, activity)
        self.assertEqual(activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 2)
        self.assertTrue(activity._retired)
        self.ledger.release_failure = None
        activity.retry_cleanup()
        self.assertFalse(activity._retired)
        R.commit_generation_result(neural)  # No second admission.
        self.assertEqual(activity.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 2)

    def test_resident_readout_release_fault_retains_exact_data_and_charge_until_retry(self):
        value = decoder(self)
        baseline = dict(self.ledger.held)
        scope = self.owned_frame(value)
        advance(value, scope, torch.tensor([[4, 8, 12]]), cached=False)
        activity = scope.state_for(value)[R.ACTIVITY_FIELD]
        history = activity.sessions[value._ultra_cortical_region.owner_id].history
        self.ledger.release_failure = "resident cortical readout"
        with self.assertRaises(T.UltraTemporalCleanupError): activity.close()
        self.assertTrue(history._retired)
        self.assertTrue(any(type(owner) is R._OwnedReadout and owner.tensor is not None and owner.lease is not None
            for owner, _payload in history._retired))
        self.ledger.release_failure = None
        activity.close()
        self.assertEqual(self.ledger.held, baseline)

    def test_portable_state_owns_independent_resident_values_through_shared_capture_lifetime(self):
        value = decoder(self)
        scope = self.owned_frame(value)
        advance(value, scope, torch.tensor([[4, 8, 12]]), cached=False)
        activity = scope.state_for(value)[R.ACTIVITY_FIELD]
        captured = activity.portable()
        sibling = captured.fork()
        self.addCleanup(sibling.close)
        activity.close(); captured.close()
        restored = sibling.bind_verified(value)
        self.addCleanup(restored.close)
        self.assertEqual(restored.sessions[value._ultra_cortical_region.owner_id].cursor.next_index, 3)
        sibling.close()
        self.assertTrue(restored.sessions[value._ultra_cortical_region.owner_id].history.read("g:2", torch.device("cpu")).isfinite().all())

    def test_changed_ultra_implementation_seal_refuses_before_any_cursor_adoption(self):
        value = decoder(self)
        scope = self.owned_frame(value)
        advance(value, scope, torch.tensor([[4, 8]]), cached=False)
        captured = scope.state_for(value)[R.ACTIVITY_FIELD].portable()
        self.addCleanup(captured.close)
        seal = importlib.import_module(PACKAGE + ".ultra_execution_compatibility")
        old_digest = seal._digest
        def changed(path):
            return "0" * 64 if path.name == "ultra_torch_cortex.py" else old_digest(path)
        before = set(value._ultra_cortical_region._cursors)
        with patch.object(seal, "_digest", changed):
            with self.assertRaisesRegex(ValueError, "changed source"):
                captured.bind_verified(value)
        self.assertEqual(set(value._ultra_cortical_region._cursors), before)

    def test_verified_bind_refuses_changed_source_during_final_ledger_admission(self):
        value = decoder(self)
        activity = R.UltraGenerationActivity(value, invocation_id="portable:owned-activity")
        self.addCleanup(activity.close)
        activity.source_prefix, activity.source_namespace = ("1" * 64,), "portable:original-turn"
        admitted = dict(self.ledger.held)
        for field, replacement in (("sourcePrefix", ("2" * 64,)), ("sourceNamespace", "portable:other-turn")):
            with self.subTest(field=field):
                captured = activity.portable()
                try:
                    moved = []

                    def move_source(purpose):
                        if purpose == "Ultra restored invocation event ledger":
                            captured.state[field] = replacement
                            moved.append(purpose)

                    self.ledger.callback = move_source
                    try:
                        with self.assertRaisesRegex(ValueError, "identities changed before verified restore"):
                            captured.bind_verified(value)
                    finally:
                        self.ledger.callback = None
                    self.assertEqual(len(moved), 1)
                finally:
                    captured.close()
                self.assertEqual(self.ledger.held, admitted)

    def test_exported_seal_uses_actual_runtime_abi_and_one_explicit_ultra_dependency_table(self):
        value = decoder(self)
        seal = importlib.import_module(PACKAGE + ".ultra_execution_compatibility")
        captured = seal.capture_ultra_execution_compatibility(value)
        declaration = captured["declaration"]
        self.assertEqual(set(declaration["sources"]), set(seal.ULTRA_EXECUTION_SOURCES))
        self.assertEqual(declaration["nativeKernelAbi"], 2)
        self.assertEqual(len(declaration["projectionExecutors"]), 36)
        self.assertTrue(all(status["backend"] == "bounded-packed-reference" and status["kernelSha256"] is None
            for _owner, status in declaration["projectionExecutors"]))
        self.assertEqual(seal.require_ultra_execution_compatibility(captured["sha256"], value), captured)
        legacy = importlib.import_module(PACKAGE + ".execution_compatibility").capture_execution_compatibility("cpu")
        self.assertNotIn("ultraGenerationProtocol", legacy["declaration"])
        self.assertNotIn("ultra_torch_cortex.py", legacy["declaration"]["kernels"])


del _Fixture

if __name__ == "__main__": unittest.main()
