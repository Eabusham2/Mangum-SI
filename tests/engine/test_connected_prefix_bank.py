"""Connected original loops, tiny typed cortex and optional RAM custody.

No Brain/full-decoder constructors, learned-model workflow or provider runs.
Pure prefix operators are inert tensors; NativeRegion.condition, joined
generation and every Ultra cortical/history transaction remain actual code.
"""
from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager
import gc
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_exact_prefix_reuse as B
from . import test_prefix_feature_bank as F


@contextmanager
def observe_connected_calls(case, traces):
    """Count live transitions, without a profile hook that forbids reuse.

    These wrappers surround only work that MUST still run, never a cached
    pure operator or selection/source authority. Every original body is
    called once. The joined method remains its actual canonical code.
    """
    with ExitStack() as held:
        for owner, name, field in ((case.Z.NativeRegion, "condition", "condition"),
                (case.Z.RegionExchange, "forward", "exchange"), (case.G.UltraForwardTrial, "apply", "cortex")):
            original = getattr(owner, name)
            def counted(self, *args, _body=original, _field=field, **kwargs):
                traces[_field] = traces.get(_field, 0) + 1
                return _body(self, *args, **kwargs)
            held.enter_context(patch.object(owner, name, counted))
        runtime = importlib.import_module(case.Z.__package__ + ".standard_connected_runtime")
        original_routes = runtime.connected_standard_routes
        joined = case.Z.ConnectedOmniDecoder._generation_step_bounded.__code__
        def routes(*args, **kwargs):
            if sys._getframe(1).f_code is joined:
                traces["joined"] = traces.get("joined", 0) + 1
            return original_routes(*args, **kwargs)
        held.enter_context(patch.object(runtime, "connected_standard_routes", routes))
        yield


class OptionalPrefixAdmissionCases(unittest.TestCase):
    def setUp(self):
        from . import test_ultra_torch_cortex
        self.O = test_ultra_torch_cortex
        package = self.O.PACKAGE
        self.C = importlib.import_module(package + ".exact_prefix_reuse")
        self.features = importlib.import_module(package + ".prefix_feature_bank")
        self.offload = importlib.import_module(package + ".offload")
        test = self
        class Ledger:
            calls, writing, deny = 0, False, False
            def reserve(ledger, *_args, **_options):
                ledger.calls += 1; ledger.writing = True
                try:
                    if ledger.deny:
                        ledger.deny = False
                        raise test.offload.SharedQuotaPause("inert atomic admission", {})
                    return SimpleNamespace(release=lambda: None)
                finally: ledger.writing = False
        self.ledger = Ledger()
        self.optional, self.always_pressure, self.samples = True, False, []
        class Policy(self.offload.ResourcePolicy):
            def status(policy, **options):
                test.samples.append(options)
                return dict(memoryPressure=test.always_pressure or test.optional,
                    systemRamBudgetBytes=100, admissionResidentMemoryBytes=10,
                    ramAdmissionVerified=True, separateOwnerMemoryAccounting=False)
        self.policy = object.__new__(Policy)
        self.policy.shared_resource_owner_id = "inert-prefix-policy"
        self.policy._shared_ledger_lock = __import__("threading").RLock()
        self.policy._shared_ledger_instance, self.policy._shared_owner_registered = self.ledger, True
        self.brain = SimpleNamespace(resource_policy=self.policy)
        self.scope = self.C.ExactPrefixRequest(self.brain)
        self.token = self.C._REQUEST.set(self.scope)
        self.addCleanup(self.C._REQUEST.reset, self.token)
        self.addCleanup(self.scope.close)
    def retain(self, *, callback=None):
        test = self
        class OptionalEntry:
            def close(entry):
                test.assertFalse(test.ledger.writing)
                if callback is not None: callback()
                test.optional = False
        self.scope.entry = OptionalEntry()
    def test_pressure_retires_only_optional_custody_then_fresh_admits_once(self):
        self.retain()
        lease = self.policy.reserve_ram(4, "real next inert operation")
        lease.release()
        self.assertEqual((len(self.samples), self.ledger.calls), (2, 1))
        self.assertTrue(all(row == dict(estimated_ram_bytes=4, fresh_memory_sample=True) for row in self.samples))
        self.assertIsNone(self.scope.entry)
    def test_atomic_refusal_reclaims_after_transaction_unwinds_before_one_retry(self):
        self.optional = False; self.ledger.deny = True; self.retain()
        lease = self.policy.reserve_ram(4); lease.release()
        self.assertEqual((len(self.samples), self.ledger.calls), (2, 2))
    def test_real_ceiling_still_pauses_after_single_retry(self):
        self.retain(); self.always_pressure = True
        with self.assertRaises(self.offload.NeuralStateResourcePause): self.policy.reserve_ram(4)
        self.assertEqual((len(self.samples), self.ledger.calls), (2, 0))
    def test_no_cache_or_foreign_policy_keeps_original_single_admission(self):
        with self.assertRaises(self.offload.NeuralStateResourcePause): self.policy.reserve_ram(4)
        self.assertEqual(len(self.samples), 1)
        self.retain(); self.scope.policy = object()
        with self.assertRaises(self.offload.NeuralStateResourcePause): self.policy.reserve_ram(4)
        self.assertEqual(len(self.samples), 2); self.assertIsNotNone(self.scope.entry)
    def test_optional_copy_refuses_then_unwinds_before_retirement_and_ordinary_work(self):
        self.retain()
        @self.C.optional_prefix_work
        def optional_copy():
            try: self.policy.reserve_ram(4, "optional copy")
            finally: self.assertIsNotNone(self.scope.entry)
        with self.assertRaises(self.offload.NeuralStateResourcePause): optional_copy()
        self.assertIsNone(self.scope.entry)
        lease = self.policy.reserve_ram(4, "ordinary operation"); lease.release()
        self.assertEqual((len(self.samples), self.ledger.calls), (2, 1))
    def test_reentrant_cleanup_cannot_repeat_admission_or_retire_live_materialization(self):
        def callback():
            with self.assertRaises(self.offload.NeuralStateResourcePause): self.policy.reserve_ram(4, "cleanup callback")
        self.retain(callback=callback)
        borrowed = self.features.FeatureAttempt(self.scope, SimpleNamespace(), lookup_ns=0, key=None,
            cache=SimpleNamespace(length=32, close=lambda: None), materialized=SimpleNamespace(close=lambda: None))
        self.scope.partial_features = borrowed
        lease = self.policy.reserve_ram(4); lease.release()
        self.assertIs(self.scope.partial_features, borrowed)
        self.assertIsNotNone(borrowed.cache); self.assertIsNotNone(borrowed.materialized)
        self.assertEqual((len(self.samples), self.ledger.calls), (3, 1))
    def test_retired_template_cannot_discharge_a_surviving_tensor_view(self):
        test = self
        value = torch.arange(4, dtype=torch.float32)
        class Lease:
            def release(_self): test.optional = False
        owner = self.C._StorageLease(Lease(), value)
        view = value[1:]
        class Entry:
            def __init__(_self): _self.value = value
            def close(_self): _self.value = None; owner.release()
        self.scope.entry = Entry()
        del value
        with self.assertRaises(self.offload.NeuralStateResourcePause): self.policy.reserve_ram(4)
        self.assertEqual((len(self.samples), self.ledger.calls), (2, 0))
        self.assertTrue(self.optional)
        del view
        gc.collect()
        importlib.import_module(self.O.PACKAGE + ".generation_history").retry_generation_history_cleanup()
        self.assertFalse(self.optional)
        lease = self.policy.reserve_ram(4); lease.release()


class ConnectedPureStageCases(unittest.TestCase):
    # Reuse only the tiny helper lifecycle, not previously passed tests.
    cleanup_prefix = F.UltraFeatureBankCases.cleanup_prefix
    def setUp(self):
        F.UltraFeatureBankCases.setUp(self)
        self.Z = importlib.import_module(self.U.PACKAGE + ".connected_regions")
        self.K = importlib.import_module(self.U.PACKAGE + ".connected_prefix_bank")
        self.nodes, self.leaves = [], []
        self.decoder = self.graph(nested=False)
        self.brain.decoder = self.decoder
    def native_region(self, child, number):
        value = object.__new__(self.Z.NativeRegion); torch.nn.Module.__init__(value)
        value.decoder, value.config = child, child.config
        value.identity = self.Z.RegionIdentity("region:" + str(number), "parent:" + str(number), "a" * 64)
        value.memory_bridge = value.recall_projection = value.idea_adapter = torch.nn.Identity()
        class Liquid(torch.nn.Module):
            def forward(_self, incoming, state):
                return state * .5 + incoming * .125, {"threshold_offset": incoming.new_zeros(incoming.shape[0])}
        value.liquid = Liquid()
        value.router = torch.nn.Module(); value.router.neurons = child.config.d_model
        value.router.input_projection = value.router.output_projection = torch.nn.Identity()
        value.router.population = SimpleNamespace(membrane=torch.zeros(child.config.d_model), leak=.5, threshold=.5)
        value.router.synapses = SimpleNamespace(recurrent=lambda current: current * .125)
        value.register_buffer("liquid_state", torch.zeros(1, child.config.d_model, dtype=torch.float64))
        object.__setattr__(value, "_recall", None)
        return value
    def join(self, children):
        value = self.Rfixture.connected(children)
        value.regions = torch.nn.ModuleList(self.native_region(child, len(self.nodes) * 10 + i)
            for i, child in enumerate(children))
        class Bridge(torch.nn.Module):
            def __init__(_self, width): super().__init__(); _self.width = width
            def forward(_self, hidden): return hidden.sum(-1, keepdim=True).expand(*hidden.shape[:-1], _self.width) * .01
        for field in ("workspace_exchange", "cortical_exchange"):
            exchange = object.__new__(self.Z.RegionExchange); torch.nn.Module.__init__(exchange)
            exchange.widths = value.widths
            exchange.bridges = torch.nn.ModuleDict({f"r{s}_to_r{t}": Bridge(value.widths[t])
                for t in range(len(children)) for s in range(len(children)) if t != s})
            setattr(value, field, exchange)
        value.working_attention_pager = self.pager; value.config.max_seq_len = 64
        value.eval(); self.nodes.append(value)
        return value
    def graph(self, *, nested):
        self.nodes, self.leaves = [], []
        E, W, D = F._operator_types(self.Rfixture.N, self.P, self.clock)
        for index in range(3 if nested else 2):
            leaf = self.Rfixture.decoder(self,
                region=self.region("connected:prefix:" + str(len(self.regions)), width=1, best_pick=True))
            leaf.embedding, leaf.global_workspace = E(1, torch.float64), W(self.pager)
            leaf.blocks = torch.nn.ModuleList([D(self.pager)])
            leaf.working_attention_pager = self.pager; leaf.config.max_seq_len = 64
            leaf.eval(); self.leaves.append(leaf)
        return self.join((self.join(self.leaves[:2]), self.leaves[2])) if nested else self.join(self.leaves)
    def prepare(self, branch, *, tokens=None):
        frame = self.Rfixture.frame(self.decoder); self.frames.append(frame)
        window = torch.tensor([[1, 3, 4, 5]], dtype=torch.long) if tokens is None else tokens
        with frame.activate(), torch.no_grad():
            activity = self.G.UltraGenerationActivity(self.decoder, invocation_id="connected:fixed-source", branch_id=branch)
            frame.state_for(self.decoder)[self.G.ACTIVITY_FIELD] = activity
            activity.prepare(window, generated_length=window.shape[1], window_start=0)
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
            return logits, {key: (self.U.activity(session.cursor), session.frontier, session.history.keys)
                for key, session in activity.sessions.items()}
    def run_pair(self, *, mutate=None):
        first, left = self.prepare("left")
        second, right = self.prepare("right")
        traces = {}
        observed = {}
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)), self.K.connected_prefix_wave(self.brain, (first, second)) as wave:
                first.run(lambda: False)
                self.assertIsNone(first.error)
                if mutate is not None: mutate(wave, first)
                second.run(lambda: False)
                self.assertIsNone(second.error)
                observed.update(hits=wave.hits, timing=wave.last_timing, entries=len(wave.entries))
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), observe_connected_calls(self, traces):
            self.C.request_prefix_reuse(run)(self.brain)
        return first, left, second, right, observed, traces
    def assert_state_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key in left:
            self.assertEqual(left[key][1:], right[key][1:])
            for role in left[key][0]:
                for name in left[key][0][role]:
                    self.assertTrue(torch.equal(left[key][0][role][name], right[key][0][role][name]))
    def test_flat_original_conditions_exchanges_and_typed_cortical_trials_all_execute(self):
        baseline, activity = self.prepare("reference"); baseline.run(lambda: False)
        expected, expected_state = self.consume(baseline, activity)
        before = sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves)
        first, left, second, right, observed, traces = self.run_pair()
        self.assertEqual(observed["hits"], 16)
        self.assertEqual(sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves) - before, 16)
        self.assertEqual(traces, dict(joined=2, condition=16, exchange=16, cortex=16))
        a, sa = self.consume(first, left); b, sb = self.consume(second, right)
        self.assertTrue(torch.equal(expected, a) and torch.equal(a, b))
        self.assert_state_equal(expected_state, sa); self.assert_state_equal(sa, sb)
        sampler = importlib.import_module(self.U.PACKAGE + ".native_token_sampling")
        for seed in (0, 19, 101):
            old, current = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)
            opts = dict(temperature=.75, top_k=3, noise=.1, text_boundaries=None, remaining_tokens=4)
            aa, bb = sampler.sample_native_token(expected, old, **opts), sampler.sample_native_token(b, current, **opts)
            self.assertTrue(torch.equal(aa[0], bb[0])); self.assertEqual(aa[1:], bb[1:])
            self.assertTrue(torch.equal(old.get_state(), current.get_state()))
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_local_callbacks_on_original_nested_pure_bodies_keep_complete_connected_work(self):
        from .test_execution_instrumentation import monitored
        import types
        original = self.Z.ConnectedOmniDecoder._generation_step_bounded.__code__
        bodies = tuple(code for code in original.co_consts if type(code) is types.CodeType
            and code.co_name in {"workspace_body", "block_body"})
        self.assertEqual(len(bodies), 2)
        for code in bodies:
            with self.subTest(code=code.co_name):
                calls = []
                before = sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves)
                with monitored(code, sys.monitoring.events.LINE, lambda *_args: calls.append(1)) as (m, tool):
                    m.set_local_events(tool, code, m.events.LINE)
                    first, left, second, right, observed, traces = self.run_pair()
                self.assertEqual(observed["hits"], 0)
                self.assertTrue(calls)
                self.assertEqual(sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves) - before, 32)
                self.assertEqual(traces, dict(joined=2, condition=16, exchange=16, cortex=16))
                a, sa = self.consume(first, left); b, sb = self.consume(second, right)
                self.assertTrue(torch.equal(a, b)); self.assert_state_equal(sa, sb)
    def test_nested_children_execute_and_only_pure_leaf_stages_reuse(self):
        self.decoder = self.graph(nested=True); self.brain.decoder = self.decoder
        baseline, activity = self.prepare("reference"); baseline.run(lambda: False)
        expected, state = self.consume(baseline, activity)
        first, left, second, right, observed, traces = self.run_pair()
        self.assertGreater(observed["hits"], 0)
        self.assertEqual(traces, dict(joined=10, condition=32, exchange=32, cortex=24))
        a, sa = self.consume(first, left); b, sb = self.consume(second, right)
        self.assertTrue(torch.equal(expected, a) and torch.equal(a, b))
        self.assert_state_equal(state, sa); self.assert_state_equal(sa, sb)
    def test_changed_live_temporal_condition_declines_downstream_block_reuse(self):
        def change(_wave, _request): self.decoder.regions[0].liquid_state.add_(.25)
        first, left, second, right, observed, _traces = self.run_pair(mutate=change)
        self.assertGreater(observed["hits"], 0); self.assertLess(observed["hits"], 16)
        _a, _sa = self.consume(first, left)
        actual, actual_state = self.consume(second, right)
        baseline, activity = self.prepare("new-reference"); baseline.run(lambda: False)
        expected, expected_state = self.consume(baseline, activity)
        self.assertTrue(torch.equal(actual, expected)); self.assert_state_equal(actual_state, expected_state)
    def test_measured_stage_snapshot_loss_keeps_original_work_and_typed_state(self):
        self.policy.costs["connected pure stage reference metadata"] = 3_000_000
        before = sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves)
        first, left, second, right, observed, _traces = self.run_pair()
        self.assertEqual(observed["hits"], 0)
        self.assertEqual(sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves) - before, 32)
        a, sa = self.consume(first, left); b, sb = self.consume(second, right)
        self.assertTrue(torch.equal(a, b)); self.assert_state_equal(sa, sb)
    def test_optional_restore_refusal_recomputes_original_work_once(self):
        def refuse(_wave, _first): self.policy.reject = "exact prefix owned small tensor"
        before = sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves)
        try: first, left, second, right, observed, _trace = self.run_pair(mutate=refuse)
        finally: self.policy.reject = None
        self.assertEqual(observed["hits"], 0)
        self.assertEqual(sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves) - before, 32)
        a, sa = self.consume(first, left); b, sb = self.consume(second, right)
        self.assertTrue(torch.equal(a, b)); self.assert_state_equal(sa, sb)
    def test_failed_original_pure_operation_is_never_replayed_as_fallback(self):
        first, _left = self.prepare("failed")
        second, _right = self.prepare("not-run")
        calls = []
        pause = importlib.import_module(self.U.PACKAGE + ".offload").NeuralStateResourcePause
        def fail(block, _hidden, _cache):
            calls.append(block)
            raise pause("actual original pure operation pause", {})
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)), self.K.connected_prefix_wave(self.brain, (first, second)):
                first.run(lambda: False)
                self.assertIsNotNone(first.error)
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), patch.object(type(self.leaves[0].blocks[0]), "forward_cached", fail):
            self.C.request_prefix_reuse(run)(self.brain)
        self.assertEqual(calls, [self.leaves[0].blocks[0]])
    def test_cleanup_cost_can_retire_an_apparent_stage_win(self):
        reserve = self.policy.reserve_ram
        def delayed_release(size, label):
            lease = reserve(size, label)
            if label == "connected pure stage reference metadata":
                release = lease.release
                def slow(): self.clock.advance(3_000_000); release()
                lease.release = slow
            return lease
        self.policy.reserve_ram = delayed_release
        first, left, second, right, observed, _trace = self.run_pair()
        self.assertEqual(observed["hits"], 16)
        self.assertEqual(observed["timing"]["cleanupNs"], 3_000_001)
        self.assertEqual(observed["timing"]["decision"], "declined-observed-connected-complete-overhead")
        a, sa = self.consume(first, left); b, sb = self.consume(second, right)
        self.assertTrue(torch.equal(a, b)); self.assert_state_equal(sa, sb)


class ConnectedSourceContractCases(unittest.TestCase):
    def test_actual_connected_standard_cohort_is_not_substituted_by_the_pure_stage_helper(self):
        root = Path(__file__).resolve().parents[2] / "engine/omni_core"
        source = ast.parse((root / "connected_regions.py").read_text())
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "ConnectedOmniDecoder")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_generation_step_bounded")
        calls = [n for n in ast.walk(method) if isinstance(n, ast.Call)]
        names = [n.func.attr for n in calls if isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "standard_cohort"]
        for expected in ("require_window", "begin", "push", "finish", "abort_after_forward"):
            self.assertIn(expected, names)
        bank = (root / "connected_prefix_bank.py").read_text()
        self.assertNotIn(".push(", bank); self.assertNotIn(".commit(", bank); self.assertNotIn(".publish(", bank)
        writes = [target for node in ast.walk(ast.parse(bank)) if isinstance(node, ast.Assign)
            for target in node.targets if isinstance(target, ast.Attribute) and target.attr == "pending"]
        self.assertEqual(writes, [])


if __name__ == "__main__": unittest.main()
