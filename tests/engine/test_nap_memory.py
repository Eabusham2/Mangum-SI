"""Tiny actual native16 A/B operators and route arithmetic, never a brain.

There is intentionally no full decoder, construction of a saved instance,
native topology adoption, training loop or model-quality claim in this test.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types
import unittest

import torch


PACKAGE = "_omni_nap_memory_components"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
N = importlib.import_module(PACKAGE + ".model")
M = importlib.import_module(PACKAGE + ".nap_memory")


class NapMemoryTests(unittest.TestCase):
    def pair(self):
        with N.native_packed_initialization(torch.Generator().manual_seed(7)):
            expert = M.NapLowRankExpert(2, 1)
            route = N.PackedAdaptiveBitLinear(2, 1, bias=False)
        expert.a.fill_ternary_(1); expert.b.fill_ternary_(0); route.fill_ternary_(0)
        expert.eval(); route.eval()
        return expert, route

    def level(self, interval=2):
        level = M.NapMemoryLevel(2, 1, interval)
        expert, route = self.pair()
        # This is a standalone operator fixture, NOT production native growth.
        level.experts.append(expert); level.routes.append(route)
        level.eval()
        return level, expert, route

    def test_exact_two_native_factors_and_zero_b_identity(self):
        level, expert, route = self.level()
        self.assertEqual(set(expert._modules), {"a", "b"})
        self.assertIs(type(expert.a), N.PackedAdaptiveBitLinear)
        self.assertIs(type(expert.b), N.PackedAdaptiveBitLinear)
        self.assertEqual((expert.a.in_features, expert.a.out_features), (2, 1))
        self.assertEqual((expert.b.in_features, expert.b.out_features), (1, 2))
        self.assertEqual(tuple(expert.parameters()), ())
        value = torch.tensor([[[.3, .7], [.2, .1]]])
        with torch.no_grad(): self.assertTrue(torch.equal(level(value), value))

    def test_ab_contribution_and_existing_overlap_are_actual_native_computations(self):
        level, expert, route = self.level()
        expert.b.fill_ternary_(1)
        value = torch.tensor([[[.3, .7], [.2, .1]]])
        with torch.no_grad():
            expected = value + expert.b(expert.a(value)) * .5
            self.assertTrue(torch.equal(level(value), expected))

    def test_low_rank_expert_reads_receiving_ffn_input_even_when_base_output_zero(self):
        level, expert, route = self.level()
        expert.b.fill_ternary_(1)
        parent = torch.nn.Module(); parent.nap_levels = torch.nn.ModuleList((level,))
        inputs = torch.tensor([[[.3, .7]]]); base = torch.zeros_like(inputs)
        with torch.no_grad():
            result = M.apply_nap_memory(parent, base, inputs=inputs)
            expected = expert(inputs) * .5
            self.assertTrue(torch.equal(result, expected))
            self.assertTrue(bool(result.ne(0).any()))

    def test_frozen_native_factors_keep_exact_input_gradient_without_writes(self):
        level, expert, _route = self.level()
        expert.b.fill_ternary_(1)
        originals = tuple(t.clone() for node in expert.modules()
            if type(node) is N.PackedAdaptiveBitLinear for t in node.authoritative_packed_tensors())
        source = torch.tensor([[[.4, .3]]], requires_grad=True)
        level(source).sum().backward()
        # The level retains an identity input path, plus the real A/B adjoint.
        self.assertTrue(torch.isfinite(source.grad).all())
        self.assertTrue((source.grad != 0).all())
        after = tuple(t for node in expert.modules()
            if type(node) is N.PackedAdaptiveBitLinear for t in node.authoritative_packed_tensors())
        self.assertTrue(all(torch.equal(left, right) for left, right in zip(originals, after)))

    def test_ordinary_training_keeps_added_contacts_frozen_but_original_ffn_trainable(self):
        with N.native_packed_initialization(torch.Generator().manual_seed(17)):
            parent = N.SwiGLU(2, 2)
        level, expert, route = self.level()
        parent.nap_levels = torch.nn.ModuleList((level,))
        parent.train(True)
        self.assertTrue(parent.up.training); self.assertTrue(parent.down.training)
        self.assertFalse(level.training)
        self.assertTrue(all(not child.training for child in level.modules()))
        # The explicit native step selects leaf owners after freezing its
        # complete graph; normal parent training cannot implicitly do this.
        expert.a.training = True
        self.assertTrue(expert.a.training)
        parent.train(True)
        self.assertFalse(expert.a.training)

    def test_absent_memory_is_exact_identity_without_new_owners(self):
        original = torch.nn.Module()
        value = torch.tensor([[[1., 2.]]])
        self.assertIs(M.apply_nap_memory(original, value), value)
        self.assertEqual(original._modules, {})

    def test_ordinary_ffn_without_nap_keeps_exact_old_tensor_arithmetic(self):
        with N.native_packed_initialization(torch.Generator().manual_seed(11)):
            ordinary = N.SwiGLU(2, 2)
        ordinary.eval()
        value = torch.tensor([[[.3, -.2], [.1, .4]]])
        with torch.no_grad():
            gate, hidden = ordinary.up(value).chunk(2, dim=-1)
            expected = ordinary.down(torch.nn.functional.silu(gate) * hidden)
            self.assertTrue(torch.equal(ordinary(value), expected))
        self.assertNotIn("nap_levels", ordinary._modules)

    def test_reset_temporary_mask_preserves_permanent_base_and_zero_identity(self):
        level, expert, route = self.level()
        temporary, temporary_route = self.pair()
        level.experts.append(temporary); level.routes.append(temporary_route)
        level.active_experts = (0,)
        value = torch.tensor([[[.2, .4]]], requires_grad=True)
        result = level(value)
        self.assertTrue(torch.equal(result, value))
        self.assertEqual(len(level.experts), 2)  # Not destructive topology deletion.
        with torch.no_grad(): self.assertTrue(torch.equal(level(value), value))
        for invalid in ((), [0], (0, 0), (1,), (True,)):
            level.active_experts = invalid
            with self.assertRaises(RuntimeError): level(value)

    def test_multiple_levels_are_ordered_and_preserve_old_parent_children(self):
        parent = torch.nn.Module()
        parent.up, parent.down = torch.nn.Identity(), torch.nn.Identity()
        original = parent.up, parent.down
        first, expert, _route = self.level(interval=2)
        second, _expert2, _route2 = self.level(interval=4)
        expert.b.fill_ternary_(1)
        parent.nap_levels = torch.nn.ModuleList((first, second))
        value = torch.tensor([[[.2, .4]]])
        with torch.no_grad(): self.assertTrue(torch.equal(M.apply_nap_memory(parent, value), second(first(value))))
        self.assertEqual((parent.up, parent.down), original)

    def test_random_extra_route_only_exists_in_exact_private_sampling_scope(self):
        participant, stranger = torch.nn.Module(), torch.nn.Module()
        gates = torch.tensor([[0., .2, 0.], [.3, 0., .4]])
        self.assertIs(M.dream_extra_route(participant, gates), gates)
        calls = []
        def draw(stop): calls.append(stop); return 2
        with M.nap_dream_routes((participant,), draw_index=draw) as scope, torch.no_grad():
            result = M.dream_extra_route(participant, gates)
            self.assertTrue(torch.equal(result, torch.tensor([[0., .2, 1.], [.3, 0., 1.]])))
            self.assertIs(M.dream_extra_route(stranger, gates), gates)
            self.assertEqual(scope.report()["expertDraws"], 2)
        self.assertIs(M.dream_extra_route(participant, gates), gates)
        self.assertEqual(calls, [3, 3])
        self.assertTrue(torch.equal(gates, torch.tensor([[0., .2, 0.], [.3, 0., .4]])))

    def test_dream_scope_rejects_training_nested_foreign_draw_and_stop(self):
        participant = torch.nn.Module()
        gates = torch.zeros((1, 2))
        with M.nap_dream_routes((participant,), draw_index=lambda stop: 0):
            with self.assertRaisesRegex(RuntimeError, "not a training"):
                M.dream_extra_route(participant, gates)
            with self.assertRaisesRegex(RuntimeError, "recursively"):
                with M.nap_dream_routes((participant,), draw_index=lambda stop: 0): pass
        for value in (True, -1, 2, .5):
            with M.nap_dream_routes((participant,), draw_index=lambda stop, value=value: value), torch.no_grad():
                with self.assertRaises(RuntimeError): M.dream_extra_route(participant, gates)
        with M.nap_dream_routes((participant,), draw_index=lambda stop: 0, cancelled=lambda: True), torch.no_grad():
            with self.assertRaises(InterruptedError): M.dream_extra_route(participant, gates)
        self.assertIs(M.dream_extra_route(participant, gates), gates)

    def test_intervals_and_native_pair_geometry_are_explicit(self):
        self.assertEqual(M.validate_update_intervals((1000, 5000, 10000)), (1000, 5000, 10000))
        for value in ((), (1, 1), (2, 3), (True, 2), (0, 2), (1., 2)):
            with self.assertRaises(ValueError): M.validate_update_intervals(value)
        for width, rank in ((0, 1), (2, 3), (True, 1), (2, 0)):
            with self.assertRaises(ValueError): M.NapLowRankExpert(width, rank)
        level, _expert, _route = self.level()
        level.routes = torch.nn.ModuleList()
        with self.assertRaises(RuntimeError): level(torch.zeros((1, 2)))


if __name__ == "__main__": unittest.main()
