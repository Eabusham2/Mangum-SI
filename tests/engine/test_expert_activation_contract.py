"""Pure gate arithmetic and extracted control flow, never a neural model.

Torch is used only for small arithmetic/derivative tensors. No model class,
checkpoint, training loop, data set, device session or optimizer is created.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import math
import unittest
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
spec = importlib.util.spec_from_file_location("pure_expert_activation", CORE / "expert_activation.py")
gates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gates)


def extract(name, namespace):
    node = copy.deepcopy(next(node for node in ast.walk(ast.parse((CORE / "model.py").read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == name))
    node.decorator_list = []
    node.body = [value for value in node.body if not isinstance(value, (ast.Import, ast.ImportFrom))]
    tree = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "inert-native-expert-control", "exec"), namespace)
    return namespace[name]


class Pager:
    def __init__(self):
        self.admissions, self.boundaries, self.refuse, self.stop_at = [], 0, False, None

    def admit_compute(self, size, label, **_):
        self.admissions.append((size, label))
        if self.refuse: raise RuntimeError("inert resource refusal")

    def check_cancelled(self):
        self.boundaries += 1
        if self.boundaries == self.stop_at: raise InterruptedError("inert Stop")


def owner_for(logits):
    calls, route_calls, parallel_calls = [], [], []
    pager = Pager()
    class Expert:
        def __init__(self, index): self.index = index
        def __call__(self, hidden):
            calls.append(self.index)
            return torch.full_like(hidden, self.index + 1)
    def route(index):
        def apply(_hidden):
            route_calls.append(index)
            return logits[:, index:index + 1]
        return apply
    owner = SimpleNamespace(training=False, experts=[Expert(index) for index in range(logits.shape[1])],
        expert_prototypes=[route(index) for index in range(logits.shape[1])],
        _working_pager=lambda: pager)
    def parallel(*args, **kwargs):
        parallel_calls.append(kwargs)
        return None
    namespace = {"torch": torch, "F": F, "overlapping_expert_gates": gates.overlapping_expert_gates,
        "_packed_router_logits": lambda routes, value: torch.cat([route(value) for route in routes], dim=-1),
        "_ADDITIONAL_EXPERT_SAMPLING": gates._ADDITIONAL_EXPERT_SAMPLING,
        "expert_activation_selection": gates.expert_activation_selection,
        "EXPERT_ACTIVATION_POLICY": gates.EXPERT_ACTIVATION_POLICY,
        "expert_residual": parallel, "TernaryExpert": Expert}
    run = extract("_apply_experts", namespace)
    return owner, run, calls, route_calls, parallel_calls, pager


class ExpertActivationContract(unittest.TestCase):
    def test_grouped_native_router_shares_only_current_input_encoding(self):
        from omni_core import model
        from omni_core.acceleration import acceleration_scope

        # Different learned scales, strengths, and a repeated contact retain
        # their own projection arithmetic even when the input is shared.
        width = 259
        routes = [model.PackedAdaptiveBitLinear(width, 1, scale=(index + 2) / 64).eval()
            for index in range(4)]
        for index, route in enumerate(routes):
            route.set_connection_strengths_(torch.full((1, width), 2 + index, dtype=torch.uint8))
        routes[0].add_parallel_connection_(0, width - 1, sign=-1, strength=16)
        source = torch.randn((2, width), generator=torch.Generator().manual_seed(286))
        quantize = model._quantize_activation_int8
        calls = []
        def count(inputs):
            calls.append(inputs._version)
            return quantize(inputs)

        with torch.no_grad(), patch.object(model, "_quantize_activation_int8", count), \
                patch.object(model, "_ORIGINAL_ROUTE_QUANTIZER", count):
            devices = ("cpu", "mps") if torch.backends.mps.is_available() else ("cpu",)
            for device in devices:
                with self.subTest(device=device):
                    for route in routes: route.to(device)
                    inputs = source.to(device).clone()
                    expected = torch.cat([route(inputs) for route in routes], dim=-1)
                    calls.clear()
                    actual = model._packed_router_logits(routes, inputs)
                    self.assertEqual(len(calls), 1)
                    self.assertTrue(torch.equal(expected.cpu().view(torch.int32), actual.cpu().view(torch.int32)))
                    calls.clear()
                    with acceleration_scope(False):
                        ungrouped = model._packed_router_logits(routes, inputs)
                    self.assertEqual(len(calls), len(routes))
                    self.assertTrue(torch.equal(expected.cpu().view(torch.int32), ungrouped.cpu().view(torch.int32)))

                    def mutate(_module, args, _output):
                        args[0].add_(.125)
                    with routes[1].register_forward_hook(mutate):
                        changed = torch.cat([route(inputs) for route in routes], dim=-1)
                        calls.clear()
                        result = model._packed_router_logits(routes, source.to(device).clone())
                        self.assertEqual(len(calls), 2)
                        self.assertTrue(torch.equal(changed.cpu().view(torch.int32), result.cpu().view(torch.int32)))
                    def stop(*_):
                        raise InterruptedError("Stop")
                    with routes[1].register_forward_pre_hook(stop):
                        with self.assertRaises(InterruptedError): model._packed_router_logits(routes, inputs)
                    self.assertIsNone(model._ROUTER_PROJECTION_GROUP.get())

    def test_binary_sparsemax_forward_is_exact_and_not_a_probability_competition(self):
        values = torch.tensor([[-2., -1., -.5, 0., .5, 1., 2.]])
        expected = torch.tensor([[0., 0., .25, .5, .75, 1., 1.]])
        self.assertTrue(torch.equal(gates.overlapping_expert_gates(values), expected))
        with torch.no_grad():
            self.assertTrue(torch.equal(gates.overlapping_expert_gates(values), expected))

    def test_no_fixed_top_k_and_complete_inactivity_are_both_possible(self):
        with torch.no_grad():
            for count in (1, 9, 37):
                active, _ = gates.expert_activation_selection(gates.overlapping_expert_gates(torch.zeros((2, count))), gradient_enabled=False)
                self.assertEqual(active, tuple(range(count)))
                active, _ = gates.expert_activation_selection(gates.overlapping_expert_gates(torch.full((2, count), -2.)), gradient_enabled=False)
                self.assertEqual(active, ())

    def test_closed_gate_has_declared_surrogate_gradient_and_can_reactivate(self):
        score = torch.tensor([[-2.]], requires_grad=True)
        output = gates.overlapping_expert_gates(score)
        self.assertEqual(output.item(), 0.)
        (output * 3).sum().backward()
        sigmoid = 1. / (1. + math.exp(2.))
        self.assertAlmostEqual(score.grad.item(), 3 * sigmoid * (1 - sigmoid), places=6)
        with torch.no_grad():
            self.assertGreater(gates.overlapping_expert_gates(torch.tensor([[0.]])).item(), 0.)

    def test_zero_output_growth_keeps_existing_forward_and_has_live_outward_derivative(self):
        scores = torch.tensor([[0., .5]], requires_grad=True)
        values = torch.tensor([[2., 3.]])
        original = (gates.overlapping_expert_gates(scores) * values).sum()
        added_score = torch.tensor([[0.]], requires_grad=True)
        zero_outward = torch.tensor([[0.]], requires_grad=True)
        extended = (gates.overlapping_expert_gates(torch.cat((scores, added_score), 1)) * torch.cat((values, zero_outward), 1)).sum()
        self.assertTrue(torch.equal(original, extended))
        extended.backward()
        self.assertEqual(zero_outward.grad.item(), .5)

    def test_mask_identity_includes_rows_even_when_union_is_unchanged(self):
        first = torch.tensor([[1., 0.], [0., 1.]])
        second = torch.tensor([[0., 1.], [1., 0.]])
        a, identity_a = gates.expert_activation_selection(first, gradient_enabled=False)
        b, identity_b = gates.expert_activation_selection(second, gradient_enabled=False)
        self.assertEqual(a, b)
        self.assertNotEqual(identity_a, identity_b)
        dense, _ = gates.expert_activation_selection(torch.zeros((2, 4)), gradient_enabled=True)
        self.assertEqual(dense, (0, 1, 2, 3))

    def test_invalid_gate_inputs_fail_without_silent_activation(self):
        for invalid in (torch.tensor([[float("nan")]]), torch.tensor([[float("inf")]]), torch.zeros(2), torch.ones((1, 2), dtype=torch.int64)):
            with self.assertRaises(ValueError): gates.overlapping_expert_gates(invalid)
        with self.assertRaises(ValueError): gates.expert_activation_selection(torch.tensor([[-1.]]), gradient_enabled=False)
        with self.assertRaises(ValueError): gates.expert_activation_selection(torch.tensor([[1.]]), gradient_enabled="false")

    def test_empty_topology_clears_prior_activation_status(self):
        owner, run, calls, _, _, pager = owner_for(torch.empty((1, 0)))
        owner.last_expert_activation = {"scheduledExperts": 20}
        hidden = torch.zeros((1, 1, 1))
        output, routing = run(owner, hidden)
        self.assertIs(output, hidden)
        self.assertIsNone(routing)
        self.assertEqual(owner.last_expert_activation["scheduledExperts"], 0)
        self.assertEqual(calls, []); self.assertEqual(pager.admissions, [])

    def test_actual_apply_skips_wholly_inactive_experts_and_preserves_order(self):
        owner, run, calls, route_calls, parallel, pager = owner_for(torch.tensor([[-2., 0., 1.]]))
        hidden = torch.zeros((1, 2, 2))
        with torch.no_grad(): output, routing = run(owner, hidden)
        self.assertEqual(route_calls, [0, 1, 2])
        self.assertEqual(calls, [1, 2])
        self.assertEqual(parallel[0]["active_indices"], (1, 2))
        self.assertTrue(torch.equal(output, torch.full_like(hidden, 4.)))
        self.assertEqual(owner.last_expert_activation["skippedExperts"], 1)
        self.assertTrue(pager.admissions)

    def test_literal_serial_expression_retires_each_expert_temporary_before_add(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        owner, run, calls, _, _, _ = owner_for(torch.tensor([[-2., 0., 1.]]))
        references, pending, at_add = [], [], []
        def observed(expert):
            def apply(hidden):
                result = expert(hidden)
                reference = weakref.ref(result)
                references.append(reference)
                pending.append(reference)
                return result
            return apply
        owner.experts = [observed(expert) for expert in owner.experts]
        class Lifetime(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                if pending and str(function) == "aten.add.Tensor":
                    at_add.append(pending.pop(0)() is None)
                return function(*args, **(kwargs or {}))
        with torch.no_grad(), Lifetime():
            actual, _ = run(owner, torch.zeros((1, 2, 2)))
        self.assertEqual(calls, [1, 2])
        self.assertEqual(at_add, [True, True])
        self.assertTrue(all(reference() is None for reference in references))
        self.assertTrue(torch.equal(actual, torch.full_like(actual, 4.)))

    def test_actual_apply_uses_batch_union_without_claiming_per_row_skips(self):
        owner, run, calls, _, _, _ = owner_for(torch.tensor([[0., -2., -3.], [-2., 0., -3.]]))
        hidden = torch.zeros((2, 1, 1))
        with torch.no_grad(): output, _ = run(owner, hidden)
        self.assertEqual(calls, [0, 1])
        self.assertTrue(torch.equal(output, torch.tensor([[[.5]], [[1.]]])))

    def test_actual_apply_all_closed_executes_no_experts_or_parallel_trials(self):
        owner, run, calls, _, parallel, _ = owner_for(torch.full((2, 3), -2.))
        hidden = torch.ones((2, 1, 1))
        with torch.no_grad(): output, _ = run(owner, hidden)
        self.assertIs(output, hidden)
        self.assertEqual(calls, [])
        self.assertEqual(parallel, [])

    def test_gradient_enabled_path_evaluates_closed_experts_for_relearning(self):
        scores = torch.tensor([[-2., 0.]], requires_grad=True)
        owner, run, calls, _, _, _ = owner_for(scores)
        output, _ = run(owner, torch.zeros((1, 1, 1)))
        output.sum().backward()
        self.assertEqual(calls, [0, 1])
        self.assertGreater(scores.grad[0, 0].item(), 0.)
        self.assertEqual(owner.last_expert_activation["mode"], "dense-surrogate-learning")

    def test_resource_refusal_and_stop_precede_unadmitted_work(self):
        owner, run, calls, route_calls, _, pager = owner_for(torch.zeros((1, 3)))
        pager.refuse = True
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "resource refusal"):
            run(owner, torch.zeros((1, 1, 1)))
        self.assertEqual(calls, []); self.assertEqual(route_calls, [])
        pager.refuse, pager.stop_at = False, 2
        with torch.no_grad(), self.assertRaises(InterruptedError): run(owner, torch.zeros((1, 1, 1)))
        self.assertEqual(calls, [0])

    def test_cache_identity_changes_for_policy_and_topology(self):
        # This extracted owner has a native pager and no contact buffers;
        # only the production import's inert identity declaration is needed.
        def no_contact_cache(*_args): return False
        namespace = {"EXPERT_ACTIVATION_POLICY": gates.EXPERT_ACTIVATION_POLICY,
            # The extracted function strips imports; this inert owner has no
            # Basic domain, regional runtime or active layer-loop policy.
            "basic_generation_signature": lambda _owner: None,
            "decoder_layer_loop_policy": lambda _owner, _policy: None,
            "current_layer_loop_policy": lambda: None,
            "layer_loop_identity": lambda: None,
            "canonical_contact_sort_cache": no_contact_cache,
            "_CANONICAL_CONTACT_SORT_CACHE": no_contact_cache,
            "_CANONICAL_CONTACT_SORT_CODE": no_contact_cache.__code__}
        signature = extract("_generation_signature", namespace)
        native = SimpleNamespace(mutation_revision=4)
        owner = SimpleNamespace(parameters=lambda: (), blocks=(), native_core_pager=native,
            _working_pager=lambda: None, config=SimpleNamespace(max_seq_len=16),
            global_workspace=SimpleNamespace(slots=4, query_chunk_slots=4), experts=[], expert_prototypes=[], _modules={})
        initial = signature(owner, None)
        owner.experts.append(object()); owner.expert_prototypes.append(object())
        grown = signature(owner, None)
        self.assertNotEqual(initial, grown)
        namespace["EXPERT_ACTIVATION_POLICY"] = "next-policy"
        self.assertNotEqual(grown, signature(owner, None))

    def test_exact_resume_seals_helpers_and_growth_zeros_only_new_outward_map(self):
        tree = ast.parse((CORE / "execution_compatibility.py").read_text())
        names = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "source_names" for target in node.targets))
        declared = ast.literal_eval(names.value)
        self.assertIn("expert_activation.py", declared)
        self.assertIn("parallel_experts.py", declared)
        growth = next(node for node in ast.walk(ast.parse((CORE / "model.py").read_text()))
            if isinstance(node, ast.FunctionDef) and node.name == "_grow_expert_impl")
        body = ast.unparse(growth)
        self.assertIn("if not expert.network.down._native_loading_checkpoint:", body)
        self.assertIn("expert.network.down.fill_ternary_(0)", body)
        self.assertNotIn("expert.network.up.fill_ternary_(0)", body)


class CausalExpertSharingContract(unittest.TestCase):
    """Shared prefix arithmetic with inert scoring, not a neural-model test."""

    def test_native_prompt_fusion_keeps_each_masked_prefix_and_never_mutates_borrowed_state(self):
        from omni_core import expert_activation as production

        generator = torch.Generator().manual_seed(187)
        hidden = torch.randn((2, 16, 257), generator=generator, dtype=torch.float32)
        hidden[:, 0, 0] = -0.
        hidden[:, 1, 0] = torch.finfo(hidden.dtype).tiny / 2
        hidden[:, 3:6, 3] = torch.tensor([1e10, 1., -1e10])
        mask = torch.rand((2, 16), generator=generator) > .3
        previous = torch.randn((2, 257), generator=generator, dtype=hidden.dtype)
        prior = previous.clone()
        calls = []
        def apply(value, *, pooled_hidden):
            calls.append(value.clone())
            return value + pooled_hidden.unsqueeze(1), pooled_hidden
        owner = SimpleNamespace(experts=(object(),), _apply_experts=apply)
        def run():
            return production.causal_expert_sequence(owner, hidden, attention_mask=mask,
                previous_sum=previous, previous_count=7)
        with torch.no_grad():
            with patch.object(production, "_prompt_prefix_fusion", return_value=False):
                expected = run()
            calls.clear()
            self.assertTrue(production._prompt_prefix_fusion(hidden, previous, mask, hidden.shape[1]))
            actual = run()
        self.assertEqual(len(calls), hidden.shape[1])
        self.assertTrue(torch.equal(torch.cat(calls, dim=1), hidden))
        for value, reference in zip(actual, expected):
            self.assertTrue(torch.equal(value.view(torch.int32), reference.view(torch.int32)))
        self.assertTrue(torch.equal(previous.view(torch.int32), prior.view(torch.int32)))

    def test_empty_experts_preserve_the_original_single_call_and_mask(self):
        hidden = torch.tensor([[[1., 2.], [3., 4.]]], dtype=torch.float64)
        mask = torch.tensor([[True, False]])
        calls = []
        def apply(value, **options):
            calls.append((value, options))
            return value, None
        result, route = gates.causal_expert_sequence(SimpleNamespace(experts=[], _apply_experts=apply),
            hidden, attention_mask=mask)
        self.assertIs(result, hidden)
        self.assertIsNone(route)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0], hidden)
        self.assertIs(calls[0][1]["attention_mask"], mask)
        self.assertEqual(set(calls[0][1]), {"attention_mask"})

    def test_masked_prefixes_cached_suffix_and_input_gradients_match(self):
        original_rng = torch.get_rng_state().clone()
        hidden = torch.tensor([[[1., 2.], [3., 4.], [9., 8.], [7., 6.]],
            [[2., 4.], [4., 6.], [6., 8.], [100., 200.]]], dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[True, True, False, True], [True, True, True, False]])
        def apply(value, *, pooled_hidden):
            return value + pooled_hidden.unsqueeze(1), pooled_hidden
        arithmetic = SimpleNamespace(experts=[object()], _apply_experts=apply)
        output, routes = gates.causal_expert_sequence(arithmetic, hidden, attention_mask=mask)
        expected = torch.tensor([[[1., 2.], [2., 3.], [2., 3.], [11. / 3., 4.]],
            [[2., 4.], [3., 5.], [4., 6.], [4., 6.]]], dtype=torch.float64)
        self.assertTrue(torch.equal(routes, expected))
        self.assertTrue(torch.equal(output, hidden + expected))
        prefix, prefix_routes = gates.causal_expert_sequence(arithmetic, hidden[:, :2], attention_mask=mask[:, :2])
        previous = hidden[:, :2].sum(dim=1)
        before = previous.detach().clone()
        suffix, suffix_routes = gates.causal_expert_sequence(arithmetic, hidden[:, 2:], attention_mask=mask[:, 2:],
            previous_sum=previous, previous_count=2)
        joined = torch.cat((prefix, suffix), dim=1)
        self.assertTrue(torch.equal(joined, output))
        self.assertTrue(torch.equal(torch.cat((prefix_routes, suffix_routes), dim=1), routes))
        self.assertTrue(torch.equal(previous, before))
        full_gradient = torch.autograd.grad(output.sum(), hidden, retain_graph=True)[0]
        split_gradient = torch.autograd.grad(joined.sum(), hidden)[0]
        torch.testing.assert_close(full_gradient, split_gradient, atol=1e-12, rtol=1e-12)
        changed = hidden.detach().clone()
        changed[:, -1] += 1000
        changed_output, changed_routes = gates.causal_expert_sequence(arithmetic, changed, attention_mask=mask)
        self.assertTrue(torch.equal(changed_output[:, :-1], output[:, :-1]))
        self.assertTrue(torch.equal(changed_routes[:, :-1], routes[:, :-1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), original_rng))

    def test_both_existing_adapters_delegate_all_fields_and_keep_no_route_behavior(self):
        hidden = torch.tensor([[[2.], [4.]]], dtype=torch.float64)
        previous = torch.tensor([[6.]], dtype=torch.float64)
        mask = torch.tensor([[False, True]])
        for filename, name in (("standard_regional.py", "causal_standard_experts"),
                ("ultra_native_cortical_runtime.py", "causal_experts")):
            tree = ast.parse((CORE / filename).read_text())
            self.assertTrue(any(isinstance(node, ast.ImportFrom) and node.module == "expert_activation"
                and any(value.name == "causal_expert_sequence" for value in node.names) for node in tree.body))
            node = next(value for value in tree.body if isinstance(value, ast.FunctionDef) and value.name == name)
            namespace = {"causal_expert_sequence": gates.causal_expert_sequence}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), filename, "exec"), namespace)
            seen = []
            def apply(value, *, pooled_hidden):
                seen.append(pooled_hidden.detach().clone())
                return value + pooled_hidden.unsqueeze(1), None
            output, routes = namespace[name](SimpleNamespace(experts=[object()], _apply_experts=apply), hidden,
                attention_mask=mask, previous_sum=previous, previous_count=2)
            self.assertIsNone(routes)
            self.assertEqual(len(seen), 2)
            self.assertTrue(torch.equal(seen[0], torch.tensor([[3.]], dtype=torch.float64)))
            self.assertTrue(torch.equal(seen[1], torch.tensor([[10. / 3.]], dtype=torch.float64)))
            self.assertTrue(torch.equal(output, hidden + torch.stack(seen, dim=1)))


if __name__ == "__main__":
    unittest.main()
