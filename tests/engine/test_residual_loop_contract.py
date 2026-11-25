"""Pure math and inert cache/owner controls, never a neural model/brain.

Small tensors are arithmetic values only. Attention cache control is extracted
from production AST and called on a SimpleNamespace, not an nn.Module.
"""
from __future__ import annotations

import ast
from contextlib import nullcontext
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

import torch

CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
PACKAGE = "inert_residual_loop_package"
package = types.ModuleType(PACKAGE); package.__path__ = [str(CORE)]; sys.modules[PACKAGE] = package


def load(name):
    full = PACKAGE + "." + name
    if full in sys.modules: return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, CORE / (name + ".py"))
    module = importlib.util.module_from_spec(spec); sys.modules[full] = module; spec.loader.exec_module(module)
    return module


loop = load("residual_loop")


def policy(**updates):
    return {"version": 1, "method": "anchored-euler", "steps": 2, "width": 4,
        "anchor": .5, "cache": "first", "integrationTime": 1, **updates}


class Pages:
    created = []
    def __init__(self, value):
        self.data, self.closed = value, False
        self.created.append(self)
    @property
    def shape(self): return self.data.shape
    def fork(self):
        if self.closed: raise RuntimeError("inert closed page")
        return Pages(self.data)
    def append(self, value):
        if self.closed: raise RuntimeError("inert closed page")
        self.data = torch.cat((self.data, value), dim=-2)
    def close(self): self.closed = True


class Cache:
    def __init__(self, key, value): self.key, self.value = key, value
    def close(self):
        for item in (self.key, self.value):
            if isinstance(item, Pages): item.close()


class Lease:
    def __init__(self, pager): self.pager, self.released = pager, False; pager.held += 1
    def __enter__(self): return self
    def __exit__(self, *_args): self.release()
    def release(self):
        if not self.released: self.pager.held -= 1; self.released = True


class Pager:
    def __init__(self):
        self.held, self.checks, self.admissions, self.refuse, self.stop_at = 0, 0, [], False, None
        self.resource_policy = types.SimpleNamespace(reserve_ram=self.reserve)
    def reserve(self, count, purpose):
        self.admissions.append((count, purpose))
        if self.refuse: raise MemoryError("inert extra-loop admission refused")
        return Lease(self)
    def admit_compute(self, count, purpose, **_options):
        if not self.held: raise AssertionError("loop scratch used before held admission")
    def check_cancelled(self):
        self.checks += 1
        if self.stop_at is not None and self.checks >= self.stop_at: raise InterruptedError("inert stop")
    def sequence(self, value): return Pages(value.detach().clone())


def attention_cached(pager):
    tree = ast.parse((CORE / "model.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "CausalSelfAttention")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward_cached")
    scope = {"torch": torch, "_AttentionInferenceCache": Cache, "PagedTensorSequence": Pages,
        "current_working_attention_pager": lambda: pager}
    body = [ast.parse("from __future__ import annotations").body[0], method]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), "inert-actual-attention-cache", "exec"), scope)
    return scope["forward_cached"]


class Stack:
    def __init__(self, depths=(6,), *, fail=None, nonfinite=None):
        self.depths, self.pager = depths, Pager()
        self.owner = types.SimpleNamespace(training=False)
        self.groups = [[None] * count for count in depths]
        self.events, self.counts, self.fail, self.nonfinite = [], {}, fail, nonfinite
        self.cached = attention_cached(self.pager)
    def apply(self, hidden, depth, slots):
        # Inert regional owner arithmetic plus an exchange. No parameters,
        # trainable module, learned readout or stochastic operation exists.
        result = hidden
        for group, count in enumerate(self.depths):
            if depth >= count: continue
            key = (group, depth); self.counts[key] = self.counts.get(key, 0) + 1
            if self.fail == (depth, self.counts[key]): raise ValueError("inert layer failure")
            def project(value, offset):
                self.events.append((group, depth, offset))
                expanded = value.unsqueeze(1)
                return expanded, expanded, expanded
            def attend(query, keys, values, offset):
                raw = values.data if isinstance(values, Pages) else values
                return raw.mean(dim=-2).squeeze(1).unsqueeze(1)
            attention = types.SimpleNamespace(training=False, _project=project, _attend=attend)
            output, cache = self.cached(attention, result, slots.get(group, depth))
            slots.set(group, depth, cache)
            result = result + output * (.01 * (depth + 1))
            if self.nonfinite == (depth, self.counts[key]): result = result * float("inf")
        return result + .001  # Actual connected placement is source-checked separately.
    def token(self, value, recipe=None):
        return loop.run_cached_layer_stack(self.owner, value, depth=max(self.depths), groups=self.groups,
            apply_depth=self.apply, policy=policy() if recipe is None else recipe, pager=self.pager)
    def close(self):
        for group in self.groups:
            for cache in group:
                if cache is not None: cache.close()


class ResidualLoopContracts(unittest.TestCase):
    def setUp(self): Pages.created = []
    def tearDown(self):
        self.assertTrue(all(page.closed for page in Pages.created), "inert cache owner leaked")

    def test_k2_anchor_matches_explicit_rk_weights_and_two_actual_substeps(self):
        calls = []
        value, report = loop.anchored_euler(2., lambda x, i: calls.append((x, i)) or 2*x+3,
            steps=2, anchor=.5, finite=math.isfinite, cancelled=lambda: None)
        k1 = (2*2.+3)-2.
        y2 = 2. + .5*k1; k2 = (2*y2+3)-y2
        self.assertEqual(value, 2. + .75*k1 + .25*k2)
        self.assertEqual(calls, [(2., 0), (4.5, 1)])
        self.assertEqual(report["dampedSubsteps"], 2)

    def test_total_integration_time_one_and_anchor_endpoints(self):
        for steps in (2, 3):
            for anchor in (0., .5, 1.):
                calls = []
                value, report = loop.anchored_euler(5., lambda x, i: calls.append(i) or x+6.,
                    steps=steps, anchor=anchor, finite=math.isfinite, cancelled=lambda: None)
                self.assertEqual(value, 11.)
                self.assertEqual(len(calls), 1 if anchor == 1 else steps)
                self.assertIsNone(report["fallback"])

    def test_nonfinite_refinement_keeps_finite_anchor_but_first_failure_is_not_hidden(self):
        value, report = loop.anchored_euler(1., lambda x, i: 3. if i == 0 else float("nan"),
            steps=2, anchor=.5, finite=math.isfinite, cancelled=lambda: None)
        self.assertEqual(value, 3.); self.assertEqual(report["fallback"], "nonfinite-refinement")
        with self.assertRaises(FloatingPointError):
            loop.anchored_euler(1., lambda *_: float("inf"), steps=2, anchor=.5,
                finite=math.isfinite, cancelled=lambda: None)

    def test_closed_policy_and_real_shared_depth_eligibility(self):
        value = policy(); normalized = loop.validate_layer_loop_policy(value); value["steps"] = 3
        self.assertEqual(normalized["steps"], 2)
        for changed in (policy(integrationTime=2), policy(steps=True), policy(width=2), policy(cache="none"), policy(anchor=float("nan"))):
            with self.assertRaises(ValueError): loop.validate_layer_loop_policy(changed)
        shallow = types.SimpleNamespace(blocks=[None]*4)
        deep = types.SimpleNamespace(blocks=[None]*6)
        connected = types.SimpleNamespace(blocks=[None]*100, regions=[types.SimpleNamespace(decoder=shallow)])
        self.assertIsNone(loop.decoder_layer_loop_policy(connected, policy()))
        connected.regions.append(types.SimpleNamespace(decoder=types.SimpleNamespace(blocks=[], regions=[types.SimpleNamespace(decoder=deep)])))
        self.assertEqual(loop.decoder_layer_loop_policy(connected, policy()), policy())
        self.assertEqual(loop.resolve_layer_loop_window(5, policy()), (1, 4))
        self.assertEqual(loop.resolve_layer_loop_window(6, policy()), (1, 5))

    def test_scope_blocks_both_auto_routes_not_real_world_callback_and_restores(self):
        planner, paths, scheduler, registry = (load(name) for name in
            ("reply_execution_planner", "decoder_path_execution", "whole_path_scheduler", "operation_auto_registry"))
        calls = []
        callback = planner.world_callback(lambda: calls.append("owner") or False)
        class Decoder: pass
        decoder = Decoder()
        consumer = types.SimpleNamespace(capture_call=lambda *_: self.fail("legacy capture ran"),
            status=lambda: {"phase": "active"}, execute_if_matching=lambda *_: self.fail("legacy lease ran"))
        paths._CONSUMERS[decoder] = lambda: consumer
        wrapped = paths.capture_decoder_prefill(lambda *_: "ordinary-cache")
        self.assertTrue(scheduler.qualification_allowed())
        with loop.layer_loop_scope(policy()):
            self.assertFalse(registry.PRIVATE_OPERATION.get())
            self.assertFalse(scheduler.qualification_allowed())
            self.assertFalse(callback())
            self.assertEqual(wrapped(decoder, None, None, None), "ordinary-cache")
            self.assertEqual(paths.measured_isolated_prefill(decoder, None, None, lambda: "ordinary-full"), "ordinary-full")
            diagnostics = load("parameter_diagnostics")
            with self.assertRaisesRegex(RuntimeError, "cannot mutate"):
                diagnostics._OBSERVERS.get()[0].before_write()
            current = loop.current_layer_loop_policy(); current["steps"] = 3
            self.assertEqual(loop.current_layer_loop_policy()["steps"], 2)
        self.assertIsNone(loop.current_layer_loop_policy())
        self.assertFalse(paths._REPLAY.get()); self.assertTrue(scheduler.qualification_allowed())
        self.assertEqual(calls, ["owner"])

    def test_decode_uses_genuine_past_and_commits_each_layer_once(self):
        stack = Stack()
        try:
            with torch.no_grad():
                for index in range(3): stack.token(torch.tensor([[[float(index+1), .5]]]))
            for cache in stack.groups[0]: self.assertEqual(cache.key.shape[-2], 3)
            for depth in range(6):
                observed = [offset for group, layer, offset in stack.events if group == 0 and layer == depth]
                self.assertEqual(observed, [0, 0, 1, 1, 2, 2] if depth in range(1, 5) else [0, 1, 2])
            self.assertEqual(stack.owner.last_generation_layer_loop["windows"], 3)
            self.assertEqual(stack.pager.held, 0)
        finally: stack.close()

    def test_full_prefill_and_incremental_follow_same_token_cache_law(self):
        value = torch.tensor([[[1., .5], [2., .25], [3., .75]]])
        streamed, full = Stack(), Stack()
        try:
            with torch.no_grad():
                expected = torch.cat([streamed.token(value[:, i:i+1]) for i in range(3)], dim=1)
                actual = loop.run_full_layer_stack(full.owner, value, depth=6, group_depths=(6,),
                    apply_depth=full.apply, policy=policy(), pager=full.pager)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(full.events, streamed.events)
            self.assertEqual(full.pager.held, 0)
        finally: streamed.close(); full.close()

    def test_connected_depth_exchanges_and_heterogeneous_layers_are_not_flattened(self):
        stack = Stack((6, 3))
        try:
            with torch.no_grad(): stack.token(torch.tensor([[[1., .5]]]))
            for group in stack.groups:
                for cache in group: self.assertEqual(cache.key.shape[-2], 1)
            self.assertEqual(stack.counts[(0, 4)], 2)
            self.assertEqual(stack.counts[(1, 2)], 2)
            self.assertNotIn((1, 3), stack.counts)
        finally: stack.close()

    def test_late_nonfinite_stage_discards_its_cache_and_records_anchor_fallback(self):
        stack = Stack(nonfinite=(1, 2))
        try:
            with torch.no_grad(): value = stack.token(torch.tensor([[[1., .5]]]))
            self.assertTrue(torch.isfinite(value).all())
            self.assertEqual(stack.owner.last_generation_layer_loop["finiteAnchorFallbacks"], 1)
            self.assertEqual(stack.owner.last_generation_layer_loop["lastFallback"], "nonfinite-refinement")
            self.assertTrue(all(torch.isfinite(cache.key.data).all() for cache in stack.groups[0]))
            self.assertTrue(all(cache.key.shape[-2] == 1 for cache in stack.groups[0]))
        finally: stack.close()

    def test_cancellation_and_kernel_failure_do_not_promote_speculative_cache(self):
        for stop in (False, True):
            stack = Stack(fail=None if stop else (1, 2))
            if stop: stack.pager.stop_at = 6
            try:
                with torch.no_grad(), self.assertRaises(InterruptedError if stop else ValueError):
                    stack.token(torch.tensor([[[1., .5]]]))
                self.assertTrue(all(cache is None for cache in stack.groups[0][1:5]))
                self.assertEqual(stack.pager.held, 0)
            finally: stack.close()

    def test_training_grad_and_extra_memory_refusal_never_enter_loop_window(self):
        for mode in ("training", "grad", "memory"):
            stack = Stack(); stack.owner.training = mode == "training"; stack.pager.refuse = mode == "memory"
            try:
                with torch.enable_grad() if mode == "grad" else torch.no_grad():
                    with self.assertRaises(MemoryError if mode == "memory" else RuntimeError):
                        stack.token(torch.tensor([[[1., .5]]]))
                self.assertNotIn((0, 1), stack.counts)
            finally: stack.close()

    def test_disabled_helper_and_production_ordinary_branches_keep_original_operations(self):
        calls = []
        result = loop.run_cached_layer_stack(types.SimpleNamespace(), 0., depth=3, groups=[],
            apply_depth=lambda x, i, _slots: calls.append(i) or x+i+1, policy=None, pager=None)
        self.assertEqual(result, 6.); self.assertEqual(calls, [0, 1, 2])
        source = (CORE / "model.py").read_text()
        self.assertIn('return signature if policy is None else', source)
        self.assertIn('if layer_loop is not None: sampling_options["layer_loop"]', source)
        self.assertIn('allowed=allow_cached_execution and layer_loop is None', source)
        tree = ast.parse(source)
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OmniDecoder")
        forward = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "_forward_bounded")
        choice = next(node for node in forward.body if isinstance(node, ast.If) and ast.unparse(node.test) == "loop_policy is not None")
        self.assertEqual(ast.unparse(choice.orelse[0].target), "block")
        self.assertEqual(ast.unparse(choice.orelse[0].iter), "self.blocks")
        connected = (CORE / "connected_regions.py").read_text()
        self.assertIn('return self.cortical_exchange(torch.cat(updated, -1))', connected)
        self.assertIn('groups=[cache.attention[index] if count else []', connected)


if __name__ == "__main__": unittest.main()
