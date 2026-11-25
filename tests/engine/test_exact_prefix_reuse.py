"""Actual prefix loop/COW components with raw tensors, never a neural model.

The native Basic authority resolver is source-checked separately. Tiny tensor
operators stand in for learned projections so this fixture constructs no
Brain, OmniDecoder, native domain, learned module, checkpoint or provider.
"""
from __future__ import annotations

import ast
import copy
import gc
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_cached_activity_ownership as C


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "exact_prefix_raw_components"
package = ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
model = ModuleType(PACKAGE + ".model")
for name in ("_DecoderInferenceCache", "_WorkspaceInferenceChunk", "_AttentionInferenceCache"):
    setattr(model, name, getattr(C.CACHE, name))
model.OmniDecoder = type("UnconstructedDecoderType", (), {})
sys.modules[model.__name__] = model
sys.modules[PACKAGE + ".working_attention_paging"] = C.PAGER
offload = ModuleType(PACKAGE + ".offload"); offload.NeuralStateResourcePause = C.Pause
sys.modules[offload.__name__] = offload
P = importlib.import_module(PACKAGE + ".exact_prefix_reuse")
H = importlib.import_module(PACKAGE + ".generation_history")
L = importlib.import_module(PACKAGE + ".residual_loop")


def actual_bounded_step():
    path = ROOT / "engine/omni_core/model.py"
    source = ast.parse(path.read_text())
    cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "OmniDecoder")
    method = copy.deepcopy(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_generation_step_bounded"))
    method.decorator_list = []
    extracted = ModuleType(PACKAGE + ".actual_loop")
    extracted.__dict__.update({"__package__": PACKAGE, "__file__": str(path), "torch": torch,
        "acceleration_enabled": importlib.import_module(PACKAGE + ".acceleration").acceleration_enabled,
        "restore_exact_prefill": P.restore_exact_prefill, "remember_exact_prefill": P.remember_exact_prefill,
        "_DecoderInferenceCache": model._DecoderInferenceCache,
        "decoder_layer_loop_policy": L.decoder_layer_loop_policy, "current_layer_loop_policy": L.current_layer_loop_policy,
        "_register_original_fixture_definitions": P.register_native_pure_helpers})
    sys.modules[extracted.__name__] = extracted
    namespace = vars(extracted)
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    # Record the extracted loop at its test-only definition boundary. The
    # app's native-code witness must not grant that authority after first use.
    exec("assert _register_original_fixture_definitions(globals())", namespace)
    return namespace[method.name]


class Workspace:
    training = False
    def __init__(self, pager): self.pager = pager
    def causal_summaries(self, hidden, *, _inference_cache):
        _inference_cache.append(model._WorkspaceInferenceChunk(
            C.PAGER.SavedActivityTensor(self.pager, torch.ones(1, 1, 2)),
            C.PAGER.SavedActivityTensor(self.pager, torch.ones(1, 1, 1)),
            C.PAGER.SavedActivityTensor(self.pager, torch.zeros(1, 1, 2))))
        return hidden * .25
    def causal_step(self, hidden, _cache): return hidden * .25


class Block:
    training = False
    def __init__(self, pager):
        self.pager, self.calls = pager, 0
        self.clock = None
        self.attention = SimpleNamespace(training=False)
    def forward_cached(self, hidden, layer):
        self.calls += 1
        if self.clock is not None: self.clock.advance(500)
        values = hidden.unsqueeze(1)
        if layer is None:
            layer = model._AttentionInferenceCache(self.pager.sequence(values), self.pager.sequence(values * 2))
        else:
            layer.key.append(values); layer.value.append(values * 2)
        previous = layer.key.read(0, layer.key.length, torch.device("cpu")).sum()
        return hidden * .75 + previous * .001, layer


class TinyRawOwner:
    training = False
    _generation_step_bounded = actual_bounded_step()
    def __init__(self, pager):
        self.pager, self.config, self._modules = pager, SimpleNamespace(max_seq_len=128), {}
        self.global_workspace, self.blocks = Workspace(pager), [Block(pager)]
        self.epoch, self.embedding_calls, self.expert_calls, self.readout_calls = 0, 0, 0, 0
        self.clock = None
    def _working_pager(self): return self.pager
    def _generation_signature(self, cue):
        return ("raw-fixture", self.epoch, None if cue is None else (id(cue), cue._version))
    def _prefill_block_tokens(self, _batch): return 4
    def _prefill_block_bytes(self, _batch, _tokens): return 1024
    def named_modules(self):
        return iter((("", self), ("workspace", self.global_workspace), ("block", self.blocks[0])))
    def embedding(self, ids):
        self.embedding_calls += 1
        if self.clock is not None: self.clock.advance(1000)
        return torch.stack((ids.float(), ids.float() + .25), dim=-1)
    def workspace_strength(self): return .125
    def memory_strength(self): return .25
    def memory_projection(self, cue): return cue
    def _apply_experts(self, hidden, *, pooled_hidden):
        self.expert_calls += 1
        return hidden + pooled_hidden[:, None] * .125, None
    def final_norm(self, hidden): return hidden * .5
    def language_head(self, hidden):
        self.readout_calls += 1
        return torch.cat((hidden, hidden.sum(-1, keepdim=True)), dim=-1)


class Clock:
    """Inert cost observations, never a neural/hardware speed benchmark."""
    def __init__(self): self.now = 0
    def __call__(self):
        result = self.now
        self.now += 1
        return result
    def advance(self, amount): self.now += amount


# Explicitly trusted inert operators for this constructor-free fixture only.
# Production eligibility uses native source-definition registration instead.
P._register_canonical_pure(TinyRawOwner, Workspace, Block)
importlib.import_module(PACKAGE + ".prefix_code_closure").pin_external_wrappers()


class ObservedPolicy(C.Policy):
    def __init__(self, clock):
        super().__init__()
        self.clock, self.costs, self.admissions = clock, {}, []
    def reserve_ram(self, size, label):
        self.clock.advance(self.costs.get(label, 0))
        self.admissions.append(label)
        return super().reserve_ram(size, label)


class ExactPrefixReuseCases(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="omni-exact-prefix-component-")
        self.clock = Clock()
        self.policy = ObservedPolicy(self.clock)
        self.pager = C.make_pager(self.temporary.name, self.policy, hot=0)
        self.decoder = TinyRawOwner(self.pager)
        self.decoder.clock = self.decoder.blocks[0].clock = self.clock
        self.brain = SimpleNamespace(decoder=self.decoder, resource_policy=self.policy)
        self.window, self.cue = torch.arange(32, dtype=torch.long).reshape(1, -1), torch.tensor([[.5, -.25]])
        self.caches = []

    def tearDown(self):
        for cache in self.caches: cache.close()
        self.caches.clear()
        self.pager.close()
        gc.collect(); H.retry_generation_history_cleanup()
        self.temporary.cleanup()

    def resolve(self, decoder, window, cue, signature):
        scope = P._REQUEST.get()
        if scope is None or scope.closed: return None
        code = P._code(decoder)
        if code is None: return None
        source = (signature, decoder._prefill_block_tokens(window.shape[0]), code, P._execution(),
            id(self.pager), id(self.policy), tuple(window.shape), str(window.dtype), str(window.device),
            id(self.brain.__dict__.get("fresh_attention_boundary")))
        return scope, P.NativePrefixOps(decoder, window, cue, source, self.pager, self.policy, brain=self.brain)

    def step(self, window=None, cue=None, cache=None):
        with torch.no_grad(), self.pager.activate():
            value, owned = self.decoder._generation_step_bounded(
                self.window if window is None else window, self.cue if cue is None else cue, cache)
        self.caches.append(owned)
        return value, owned

    def request(self, body):
        with patch.object(P, "_ops", self.resolve), patch.object(P, "_clock_ns", self.clock):
            return P.request_prefix_reuse(lambda _brain: body())(self.brain)

    def test_acceleration_off_runs_both_prefixes_without_an_optional_owner(self):
        retired = []
        self.brain._exact_prefix_retirements = [SimpleNamespace(close=lambda: retired.append(True))]
        def body():
            self.assertIsNone(P._REQUEST.get())
            self.assertEqual(retired, [True])
            self.assertEqual(self.brain._exact_prefix_retirements, [])
            first, one = self.step()
            blocks = self.decoder.blocks[0].calls
            second, two = self.step(window=self.window.clone())
            self.assertGreater(self.decoder.blocks[0].calls, blocks)
            self.assertTrue(torch.equal(first, second))
            self.assertTrue(torch.equal(one.neural_state, two.neural_state))

        scope = importlib.import_module(PACKAGE + ".acceleration").acceleration_scope
        with scope(False), patch.object(P, "ExactPrefixRequest",
                side_effect=AssertionError("Acceleration Off entered exact prefix reuse")):
            self.request(body)

    def test_actual_loop_reuses_prefix_but_runs_experts_readout_and_sampling_normally(self):
        baseline, original = self.step()
        expected_state = original.neural_state.clone()
        reference_rng = torch.Generator().manual_seed(412)
        expected = C.SAMPLING.sample_native_token(baseline, reference_rng, temperature=.8, top_k=2, noise=.1,
            text_boundaries=None, remaining_tokens=4)
        def body():
            first, cache = self.step()
            prefix_calls = self.decoder.embedding_calls, self.decoder.blocks[0].calls
            experts = self.decoder.expert_calls
            second, reused = self.step(window=self.window.clone())
            self.assertEqual((self.decoder.embedding_calls, self.decoder.blocks[0].calls), prefix_calls)
            self.assertEqual(self.decoder.expert_calls, experts + 1)
            self.assertTrue(torch.equal(first, baseline) and torch.equal(second, baseline))
            self.assertTrue(torch.equal(reused.neural_state, expected_state))
            actual_rng = torch.Generator().manual_seed(412)
            actual = C.SAMPLING.sample_native_token(second, actual_rng, temperature=.8, top_k=2, noise=.1,
                text_boundaries=None, remaining_tokens=4)
            self.assertTrue(torch.equal(actual[0], expected[0])); self.assertEqual(actual[1:], expected[1:])
            self.assertTrue(torch.equal(actual_rng.get_state(), reference_rng.get_state()))
            self.assertEqual(P._REQUEST.get().hits, 1)
            return cache, reused
        self.request(body)
        self.assertIsNone(P._REQUEST.get())

    def test_python_profile_and_trace_preserve_original_prefix_work(self):
        for setter, getter in ((sys.setprofile, sys.getprofile), (sys.settrace, sys.gettrace)):
            with self.subTest(setter=setter.__name__):
                def body():
                    expected, _cache = self.step()
                    before = self.decoder.embedding_calls, self.decoder.blocks[0].calls
                    previous = getter()
                    try:
                        setter(lambda *_args: None)
                        actual, _reused = self.step()
                    finally: setter(previous)
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertGreater(self.decoder.embedding_calls, before[0])
                    self.assertGreater(self.decoder.blocks[0].calls, before[1])
                    self.assertEqual(P._REQUEST.get().hits, 0)
                self.request(body)

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_local_method_helper_and_original_caller_monitoring_never_skip_effects(self):
        from .test_execution_instrumentation import monitored
        for function in (Block.forward_cached, Workspace.causal_summaries, TinyRawOwner._generation_step_bounded):
            with self.subTest(code=function.__qualname__):
                calls = []
                def body():
                    expected, _cache = self.step()
                    before = self.decoder.embedding_calls, self.decoder.blocks[0].calls
                    with monitored(function.__code__, sys.monitoring.events.CALL, lambda *_args: calls.append(1)) as (m, tool):
                        m.set_local_events(tool, function.__code__, m.events.CALL)
                        actual, _original = self.step()
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertGreater(self.decoder.embedding_calls, before[0])
                    self.assertGreater(self.decoder.blocks[0].calls, before[1])
                    self.assertTrue(calls)
                    self.assertEqual(P._REQUEST.get().hits, 0)
                self.request(body)

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_freed_local_monitor_still_runs_original_prefix_and_is_not_a_cache_hit(self):
        from .test_execution_instrumentation import monitored
        calls = []
        def body():
            expected, _cache = self.step()
            before = self.decoder.embedding_calls, self.decoder.blocks[0].calls
            with monitored(Block.forward_cached.__code__, sys.monitoring.events.LINE,
                    lambda *_args: calls.append(1)) as (m, tool):
                m.set_local_events(tool, Block.forward_cached.__code__, m.events.LINE)
                m.free_tool_id(tool)
                self.assertIsNone(m.get_tool(tool))
                actual, _original = self.step()
            self.assertTrue(torch.equal(actual, expected))
            self.assertGreater(self.decoder.embedding_calls, before[0])
            self.assertGreater(self.decoder.blocks[0].calls, before[1])
            self.assertTrue(calls)
            self.assertEqual(P._REQUEST.get().hits, 0)
        self.request(body)

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_local_admission_helper_callbacks_keep_original_prefix_work(self):
        from .test_execution_instrumentation import monitored
        functions = (type(self.pager).admit_compute, type(self.policy).reserve_ram)
        for function in functions:
            with self.subTest(code=function.__qualname__):
                calls = []
                def body():
                    expected, _cache = self.step()
                    before = self.decoder.embedding_calls, self.decoder.blocks[0].calls
                    with monitored(function.__code__, sys.monitoring.events.LINE, lambda *_args: calls.append(1)) as (m, tool):
                        m.set_local_events(tool, function.__code__, m.events.LINE)
                        actual, _original = self.step()
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertGreater(self.decoder.embedding_calls, before[0])
                    self.assertGreater(self.decoder.blocks[0].calls, before[1])
                    self.assertTrue(calls); self.assertEqual(P._REQUEST.get().hits, 0)
                self.request(body)

    def test_cow_cache_continuation_matches_and_does_not_edit_template_or_other_branch(self):
        def body():
            _first, cache = self.step()
            _second, reused = self.step()
            template = P._REQUEST.get().entry.fork.cache
            old_pages = tuple(template.attention[0].key.pages)
            extended = torch.cat((self.window, torch.tensor([[7]])), dim=1)
            left, left_cache = self.step(window=extended, cache=cache)
            right, right_cache = self.step(window=extended, cache=reused)
            self.assertTrue(torch.equal(left, right))
            self.assertEqual(template.attention[0].key.length, 32)
            self.assertEqual(tuple(template.attention[0].key.pages), old_pages)
            self.assertEqual(left_cache.length, 33); self.assertEqual(right_cache.length, 33)
            return template
        template = self.request(body)
        self.assertTrue(template.attention[0].key._closed)

    def test_full_input_values_cue_versions_and_learned_epochs_invalidate(self):
        def body():
            self.step()
            for change in (lambda: self.window[0, 2].add_(3), lambda: self.cue.add_(.125),
                           lambda: setattr(self.decoder, "epoch", self.decoder.epoch + 1)):
                before = self.decoder.embedding_calls
                change()
                self.step()
                self.assertGreater(self.decoder.embedding_calls, before)
            self.assertEqual(P._REQUEST.get().hits, 0)
        self.request(body)

    def test_runtime_thread_change_does_not_reuse_previous_reduction_path(self):
        original = torch.get_num_threads()
        def body():
            self.step()
            before = self.decoder.embedding_calls
            torch.set_num_threads(1 if original != 1 else 2)
            self.step()
            self.assertGreater(self.decoder.embedding_calls, before)
            self.assertEqual(P._REQUEST.get().hits, 0)
        try: self.request(body)
        finally: torch.set_num_threads(original)

    def test_tampered_private_statistic_is_rejected_before_reuse(self):
        def body():
            expected, _cache = self.step()
            P._REQUEST.get().entry.fork.cache.hidden_sum.add_(100)
            before = self.decoder.embedding_calls
            actual, _cache = self.step()
            self.assertGreater(self.decoder.embedding_calls, before)
            self.assertTrue(torch.equal(expected, actual))
        self.request(body)

    def test_cue_value_proof_catches_shared_memory_change_without_tensor_version(self):
        def body():
            self.step()
            version = self.cue._version
            self.cue.numpy()[0, 0] += .75
            self.assertEqual(self.cue._version, version)
            before = self.decoder.embedding_calls
            actual, _cache = self.step()
            self.assertGreater(self.decoder.embedding_calls, before)
            with patch.object(P, "_ops", return_value=None):
                expected, _cache = self.step()
            self.assertTrue(torch.equal(expected, actual))
        self.request(body)

    def test_float_cue_proof_distinguishes_signed_zero_bytes(self):
        self.cue.zero_()
        def body():
            self.step()
            self.cue.numpy()[0, 0] = -0.0
            before = self.decoder.embedding_calls
            self.step()
            self.assertGreater(self.decoder.embedding_calls, before)
            self.assertEqual(P._REQUEST.get().hits, 0)
        self.request(body)

    def test_cold_page_tamper_recomputes_original_prefix_instead_of_returning_bad_cache(self):
        def body():
            expected, _cache = self.step()
            template = P._REQUEST.get().entry.fork.cache
            identifier = template.attention[0].key.pages[0]
            path = self.pager._pages[identifier].path
            with path.open("r+b") as stream:
                original = stream.read(1); stream.seek(0); stream.write(bytes([original[0] ^ 1]))
            before = self.decoder.embedding_calls
            actual, _cache = self.step()
            self.assertGreater(self.decoder.embedding_calls, before)
            self.assertTrue(torch.equal(expected, actual))
        self.request(body)

    def test_optional_admission_refusal_preserves_full_prefix_and_output(self):
        expected, _cache = self.step()
        self.policy.reject = "exact prefix owned small tensor"
        def body():
            actual, cache = self.step()
            self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(cache.length, 32)
            self.assertIsNone(P._REQUEST.get().entry)
        self.request(body)

    def test_pressure_retirement_clears_reuse_without_touching_accepted_cache(self):
        def body():
            expected, cache = self.step()
            template = P._REQUEST.get().entry.fork.cache
            P.retire_exact_prefixes(self.brain)
            self.assertIsNone(P._REQUEST.get().entry)
            self.assertTrue(template.attention[0].key._closed)
            self.assertFalse(cache.attention[0].key._closed)
            before = self.decoder.embedding_calls
            actual, _cache = self.step()
            self.assertGreater(self.decoder.embedding_calls, before)
            self.assertTrue(torch.equal(expected, actual))
        self.request(body)

    def test_wave_gate_is_only_multiple_fresh_same_request_work(self):
        requests = tuple(SimpleNamespace(use_cache=True, cache=None) for _ in range(2))
        with P.basic_prefix_wave(self.brain, requests): self.assertIsNone(P._WAVE.get())
        def body():
            with P.basic_prefix_wave(self.brain, requests): self.assertEqual(P._WAVE.get(), (self.brain, requests))
            with P.basic_prefix_wave(self.brain, requests[:1]): self.assertIsNone(P._WAVE.get())
            self.assertIsNone(P._WAVE.get())
        self.request(body)

    def test_observed_snapshot_loss_bypasses_further_same_prefix_capture_without_extra_forwards(self):
        self.policy.costs["exact prefix source identity metadata"] = 20_000
        def body():
            expected, _cache = self.step()
            scope = P._REQUEST.get()
            self.assertIsNone(scope.entry)
            self.assertEqual(scope.last_timing["decision"], "declined-observed-snapshot-overhead")
            captured = self.policy.admissions.count("exact prefix source identity metadata")
            before = self.decoder.embedding_calls
            actual, _cache = self.step()
            self.assertEqual(self.decoder.embedding_calls - before, 8)
            self.assertEqual(self.policy.admissions.count("exact prefix source identity metadata"), captured)
            self.assertEqual(self.decoder.expert_calls, 2)
            self.assertTrue(torch.equal(actual, expected))
        self.request(body)

    def test_observed_restore_loss_consumes_valid_result_once_then_uses_ordinary_path(self):
        def body():
            expected, _cache = self.step()
            scope = P._REQUEST.get()
            self.assertIsNotNone(scope.entry)
            self.policy.costs["exact prefix immutable page proof"] = 20_000
            before = self.decoder.embedding_calls
            actual, _cache = self.step()
            self.assertEqual(self.decoder.embedding_calls, before)
            self.assertEqual(scope.hits, 1)
            self.assertIsNone(scope.entry)
            self.assertEqual(scope.last_timing["decision"], "declined-observed-restore-overhead")
            self.assertEqual(scope.last_timing["extraModelForwards"], 0)
            self.assertTrue(torch.equal(actual, expected))
            actual, _cache = self.step()
            self.assertEqual(self.decoder.embedding_calls - before, 8)
            self.assertEqual(self.decoder.expert_calls, 3)
            self.assertTrue(torch.equal(actual, expected))
        self.request(body)

    def test_observed_win_and_tie_guard_use_same_prefix_costs_not_token_count(self):
        self.assertFalse(P._worth_reusing(1000, 1000))
        self.assertFalse(P._worth_reusing(1000, 970))
        self.assertFalse(P._worth_reusing(0, 0))
        self.assertTrue(P._worth_reusing(1000, 969))
        def body():
            self.step(); self.step()
            scope = P._REQUEST.get()
            measured = scope.last_timing
            self.assertEqual(measured["decision"], "observed-prefix-reuse-win")
            self.assertGreater(measured["referencePrefixNs"], measured["setupNs"] + measured["restoreNs"])
            self.assertIsNotNone(scope.entry)
        self.request(body)

    def test_decline_hint_is_request_only_and_changed_source_may_qualify_again(self):
        self.policy.costs["exact prefix source identity metadata"] = 20_000
        def body():
            self.step()
            scope = P._REQUEST.get()
            self.assertIsNotNone(scope.declined_key)
            self.policy.costs.clear()
            self.decoder.epoch += 1
            self.step(); self.step()
            self.assertEqual(scope.last_timing["decision"], "observed-prefix-reuse-win")
            return scope
        scope = self.request(body)
        self.assertTrue(scope.closed)
        self.assertIsNone(P._REQUEST.get())

    def test_actual_gate_requires_owner_lane_exact_request_and_native_basic_binding(self):
        frame = object()
        invocation = importlib.import_module(PACKAGE + ".generation_invocation")
        domain = SimpleNamespace(policy=self.policy)
        basic = ModuleType(PACKAGE + ".basic_generation")
        basic.basic_generation_domain = lambda _decoder: domain
        factory = ModuleType(PACKAGE + ".basic_native_factory")
        factory.basic_brain_binding = lambda _domain: (self.brain, None)
        request = SimpleNamespace(use_cache=True, cache=None, decoder=self.decoder, window=self.window,
            cue=self.cue, running=True, done=False, invocation=frame, signature=self.decoder._generation_signature(self.cue))
        scope = P.ExactPrefixRequest(self.brain)
        token = P._REQUEST.set(scope)
        try:
            with patch.dict(sys.modules, {basic.__name__: basic, factory.__name__: factory}), \
                    patch.object(model, "OmniDecoder", TinyRawOwner), \
                    patch.object(invocation, "current_generation_invocation", lambda: frame), \
                    P.basic_prefix_wave(self.brain, (request, copy.copy(request))), torch.no_grad():
                signature = self.decoder._generation_signature(self.cue)
                self.assertIsNotNone(P._ops(self.decoder, self.window, self.cue, signature))
                domain._learning_step = object()
                self.assertIsNone(P._ops(self.decoder, self.window, self.cue, signature))
                domain._learning_step = None
                request.done = True
                # Both actual request identities must be retired before this
                # same input can no longer borrow the live invocation seam.
                for item in P._WAVE.get()[1]: item.done = True
                self.assertIsNone(P._ops(self.decoder, self.window, self.cue, signature))
                for item in P._WAVE.get()[1]: item.done = False
                self.decoder.training = True
                self.assertIsNone(P._ops(self.decoder, self.window, self.cue, signature))
                self.decoder.training = False
                self.decoder._modules["standard_regional"] = object()
                self.assertIsNone(P._ops(self.decoder, self.window, self.cue, signature))
                self.decoder._modules.clear()
                self.decoder._forward_hooks = {1: object()}
                self.assertIsNone(P._ops(self.decoder, self.window, self.cue, signature))
                self.decoder._forward_hooks.clear()
                self.brain.unlearningSourceFence = {"state": "selecting"}
                self.assertIsNone(P._ops(self.decoder, self.window, self.cue, signature))
        finally:
            P._REQUEST.reset(token)
            scope.close()

    def test_class_replacement_before_first_capture_keeps_original_effects_running(self):
        original = Workspace.causal_summaries
        effects = []
        def replacement(owner, hidden, *, _inference_cache):
            effects.append(owner)
            return original(owner, hidden, _inference_cache=_inference_cache)
        def run():
            self.step(); self.step()
            self.assertIsNone(P._REQUEST.get().entry)
            self.assertEqual(P._REQUEST.get().hits, 0)
        before = self.decoder.embedding_calls
        with patch.object(Workspace, "causal_summaries", replacement): self.request(run)
        self.assertEqual(effects, [self.decoder.global_workspace, self.decoder.global_workspace])
        self.assertEqual(self.decoder.embedding_calls - before, 16)

    def test_inplace_method_code_mutation_invalidates_without_changing_function_identity(self):
        function, original = Workspace.causal_summaries, Workspace.causal_summaries.__code__
        changed = original.replace(co_consts=tuple(.5 if type(value) is float and value == .25 else value for value in original.co_consts))
        self.assertIsNot(changed, original)
        identity = id(function)
        def run():
            first, _cache = self.step()
            function.__code__ = changed
            second, _cache = self.step()
            self.assertEqual(id(Workspace.causal_summaries), identity)
            self.assertIsNone(P._code(self.decoder))
            self.assertEqual(P._REQUEST.get().hits, 0)
            self.assertFalse(torch.equal(first, second))
        before = self.decoder.embedding_calls
        try: self.request(run)
        finally: function.__code__ = original
        self.assertEqual(self.decoder.embedding_calls - before, 16)

    def test_unknown_custom_operator_never_acquires_native_purity_from_first_use(self):
        effects = []
        class Unknown(Workspace):
            def causal_summaries(owner, hidden, *, _inference_cache):
                effects.append(owner)
                return super().causal_summaries(hidden, _inference_cache=_inference_cache)
        self.decoder.global_workspace = Unknown(self.pager)
        def run():
            self.step(); self.step()
            self.assertIsNone(P._REQUEST.get().entry)
            self.assertEqual(P._REQUEST.get().hits, 0)
        self.request(run)
        self.assertEqual(effects, [self.decoder.global_workspace, self.decoder.global_workspace])

    def test_cpu_autocast_and_active_backend_extension_keep_original_path(self):
        def run():
            self.step(); self.step()
            self.assertIsNone(P._REQUEST.get().entry)
            self.assertEqual(P._REQUEST.get().hits, 0)
        before = self.decoder.embedding_calls
        with torch.autocast("cpu", dtype=torch.bfloat16): self.request(run)
        self.assertEqual(self.decoder.embedding_calls - before, 16)
        backend = importlib.import_module(PACKAGE + ".trusted_backend_extensions")
        before = self.decoder.embedding_calls
        with patch.object(backend, "current_backend_fingerprint", lambda: "a" * 64): self.request(run)
        self.assertEqual(self.decoder.embedding_calls - before, 16)

    def test_torch_dispatch_and_function_modes_retain_original_intercepted_operations(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.overrides import TorchFunctionMode
        seen = []
        class Dispatch(TorchDispatchMode):
            def __torch_dispatch__(self, function, _types, args=(), kwargs=None):
                seen.append(function); return function(*args, **(kwargs or {}))
        class Function(TorchFunctionMode):
            def __torch_function__(self, function, _types, args=(), kwargs=None):
                seen.append(function); return function(*args, **(kwargs or {}))
        for mode in (Dispatch(), Function()):
            def run():
                self.step(); self.step()
                self.assertIsNone(P._REQUEST.get().entry); self.assertEqual(P._REQUEST.get().hits, 0)
            before = self.decoder.embedding_calls
            with mode: self.request(run)
            self.assertEqual(self.decoder.embedding_calls - before, 16)
        self.assertTrue(seen)

    def test_custom_or_requested_native_observation_is_not_assumed_suppressed(self):
        native = importlib.import_module(PACKAGE + ".native_core_paging")
        pager = object.__new__(native.NativeCorePager)
        pager._observation_requests = {"decoder.embedding": (0, 1)}
        self.decoder.global_workspace._native_core_pager = pager
        self.assertIsNone(P._code(self.decoder))
        with native.suppress_native_activity_observation():
            self.assertIsNotNone(P._code(self.decoder))
            pager.observe_output = lambda *_args: None
            self.assertIsNone(P._code(self.decoder))
            del pager.observe_output
            pager._observation_requests = object()
            self.assertIsNone(P._code(self.decoder))

    def test_native_factory_prefix_types_register_without_constructing_a_decoder(self):
        from . import test_standard_regional as S
        from . import test_ultra_torch_cortex as U
        for package in (S.PACKAGE, U.PACKAGE):
            common = importlib.import_module(package + ".exact_prefix_reuse")
            native = importlib.import_module(package + ".model")
            required = [(native, name) for name in ("OmniDecoder", "GlobalWorkspace", "DecoderBlock",
                "CausalSelfAttention", "SwiGLU", "RotaryEmbedding", "RMSNorm", "PackedAdaptiveBitLinear",
                "PackedAdaptiveTernaryEmbedding", "PackedAdaptiveTernaryScalar")]
            required += [(importlib.import_module(package + "." + filename), name) for filename, names in (
                ("basic_packed_owner", ("BasicPackedOwner",)), ("basic_tables", ("BasicPackedEmbedding",)),
                ("basic_gains", ("BasicRMSNorm", "BasicPackedScalar")),
                ("ultra_torch", ("UltraPackedEmbedding", "UltraPackedLinear", "UltraTorchMatrixOwner")),
                ("ultra_torch_ops", ("UltraRMSNorm", "UltraPackedScalar", "UltraPackedGain")),
                ("nap_memory", ("NapMemoryLevel", "NapLowRankExpert")),
                ("packed_connections", ("PackedContactPage", "PooledParallelConnections"))) for name in names]
            for module, name in required:
                cls = getattr(module, name)
                self.assertTrue(all(common.canonical_pure_type(cls, field) for field in common._PURE_METHODS), (package, name))
        source = (ROOT / "engine/omni_core/exact_prefix_reuse.py").read_text()
        self.assertIn('("embedding", "global_workspace", "workspace_strength", "memory_projection", "memory_strength", "blocks")', source)
        self.assertNotIn('"experts", "standard_regional"', source)

    def test_basic_chat_source_retires_observed_phase_before_private_generation(self):
        source = (ROOT / "engine/omni_core/basic_sensory_learning.py").read_text()
        self.assertIn("with basic_operation_session(brain)", source)
        learning = (ROOT / "engine/omni_core/basic_learning.py").read_text()
        self.assertIn("self.stack,self.parent,self.previous,self.operation=None,None,None,None", learning)
        self.assertIn("self.stack.close()", learning)
        tree = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AdaptiveBrain")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "chat")
        calls = [n for n in ast.walk(method) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        saved = [n.lineno for n in calls if n.func.attr == "_save_observed_neural_boundary"]
        generated = [n.lineno for n in calls if n.func.attr == "generate"]
        self.assertTrue(saved and generated and min(saved) < min(generated))

    def test_native_storage_promises_outlive_scope_while_cow_result_is_retained(self):
        def body():
            self.step()
            _logits, cache = self.step()
            return cache
        retained = self.request(body)
        self.assertFalse(retained.attention[0].key._closed)
        self.assertTrue(any(not lease.released for lease in self.policy.leases))
        for cache in self.caches: cache.close()
        del cache
        self.caches.clear()
        del retained
        gc.collect(); H.retry_generation_history_cleanup()
        self.assertTrue(all(lease.released for lease in self.policy.leases))

    def test_source_wires_current_basic_factory_actual_serial_wave_and_real_bounded_loop(self):
        source = (ROOT / "engine/omni_core/basic_brain_factory.py").read_text()
        self.assertIn('roots["decoder"] = OmniDecoder(config)', source)
        source = (ROOT / "engine/omni_core/generation_forward.py").read_text()
        self.assertIn("self.decoder._generation_step_bounded(self.window, self.cue, self.cache)", source)
        source = (ROOT / "engine/omni_core/best_work_wave.py").read_text()
        self.assertIn("with basic_prefix_wave(brain, requests):", source)
        tree = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        for name in ("chat", "resume_chat"):
            method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
            self.assertIn("request_prefix_reuse", [item.id for item in method.decorator_list if isinstance(item, ast.Name)])


if __name__ == "__main__": unittest.main()
