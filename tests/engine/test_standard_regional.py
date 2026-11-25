"""Tiny actual native16 operators; never a brain/decoder constructor or trainer."""
from __future__ import annotations

import gc
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


PACKAGE = "_omni_standard_regional_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
R = importlib.import_module(PACKAGE + ".standard_regional")
L = importlib.import_module(PACKAGE + ".standard_regional_layout")
N = importlib.import_module(PACKAGE + ".model")


class Pressure(RuntimeError): pass


class Ledger:
    def __init__(self):
        self.held, self.serial = {}, 0
        self.fail = self.on_reserve = self.on_release = None
        self.release_fault = False
    def reserve(self, size, purpose):
        if self.on_reserve is not None: self.on_reserve(size, purpose)
        if self.fail is not None and self.fail in purpose: raise Pressure(purpose)
        self.serial += 1
        token = self.serial
        self.held[token] = size
        ledger = self
        class Lease:
            def release(self):
                if ledger.on_release is not None: ledger.on_release()
                if ledger.release_fault: raise Pressure("retirement acknowledgement missing")
                if token not in ledger.held: raise AssertionError("resource lease released twice")
                del ledger.held[token]
        return Lease()


class StandardRegionalCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.ledger, self.modules, self.states = Ledger(), [], []
        self.addCleanup(self.close)
    def close(self):
        self.ledger.on_reserve = self.ledger.on_release = None
        self.ledger.release_fault = False
        for state in reversed(self.states): state.close()
        gc.collect()
        for module in reversed(self.modules): module.retry_cleanup(); module.close()
        self.assertEqual(self.ledger.held, {})
    def module(self, **options):
        value = R.StandardRegionalRevisiting(2, reserve=self.ledger.reserve,
            generator=torch.Generator(device="cpu").manual_seed(19), **options)
        self.modules.append(value)
        with torch.no_grad():
            for layer in value.modules():
                if type(layer) is N.PackedAdaptiveBitLinear: layer.fill_ternary_(1)
            value.input["r1"].fill_ternary_(-1)
        return value
    def state(self, owner, batch=1):
        value = owner.initial_state(batch, device=torch.device("cpu"), dtype=torch.float32)
        self.states.append(value); return value
    def keep(self, state): self.states.append(state); return state

    def decoder_shell(self):
        # This executes only tiny existing operators. The complete decoder
        # constructor remains forbidden even while its real forward is used.
        with patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("complete decoder constructor forbidden")):
            decoder = object.__new__(N.OmniDecoder); torch.nn.Module.__init__(decoder)
            decoder.config = SimpleNamespace(d_model=2, max_seq_len=16, gradient_checkpointing=False)
            decoder.native_core_pager = None
            with N.native_packed_initialization(torch.Generator().manual_seed(11)):
                decoder.embedding = N.PackedAdaptiveTernaryEmbedding(8, 2, padding_idx=0)
                decoder.global_workspace = N.GlobalWorkspace(2, 2, iterations=1)
                decoder.workspace_strength = N.PackedAdaptiveTernaryScalar(.12)
                decoder.memory_projection = N.PackedAdaptiveBitLinear(2, 2)
                decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.15)
                decoder.blocks = torch.nn.ModuleList()
                decoder.experts = torch.nn.ModuleList([N.TernaryExpert(2, 4)])
                decoder.expert_prototypes = torch.nn.ModuleList([N.PackedAdaptiveBitLinear(2, 1)])
                decoder.final_norm = N.RMSNorm(2)
                decoder.language_head = N.PackedAdaptiveBitLinear(2, 8)
                decoder.action_policy = N.ActionPolicyHead(2)
            decoder.eval()
            return decoder

    def test_layout_matches_actual_native16_payload_and_has_no_float_learned_parameters(self):
        owner = self.module()
        self.assertEqual(len(list(L.standard_regional_layout(2))), 11)
        self.assertEqual(list(owner.parameters()), [])
        projections = [value for value in owner.modules() if type(value) is N.PackedAdaptiveBitLinear]
        counts = L.standard_regional_inventory(2)
        self.assertEqual(len(projections), counts["owners"])
        self.assertEqual(sum(value._packed_forward_weight.numel() for value in projections), counts["packedSignBytes"])
        self.assertEqual(sum(value._connection_state.numel() for value in projections), counts["connectionStateBytes"])
        self.assertTrue(all(value._connection_state.dtype == torch.uint8 for value in projections))
        self.assertEqual(L.standard_regional_inventory(3)["packedSignBytes"], 45)
        for arguments in ((0, 2), (2, 1), (True, 2), (10**12, 2)):
            with self.assertRaises(ValueError): L.standard_regional_geometry(*arguments)

    @torch.no_grad()
    def test_learned_native16_neuron_gates_have_distinct_response_history_and_causal_influence(self):
        owner, inputs = self.module(), torch.tensor([[.4, .4]])
        state = self.state(owner)
        levels = torch.tensor([[-1, 0], [1, 0], [-1, 0], [1, 0]], dtype=torch.int8)
        owner.dynamics["r0"]._packed_forward_weight.copy_(N.pack_ternary_weight(levels))
        first, current = owner.step(inputs, state); self.keep(current)
        self.assertNotEqual(current.recent_input[0, 0, 0].item(), current.recent_input[0, 0, 1].item())
        self.assertNotEqual(current.activity[0, 0, 0].item(), current.activity[0, 0, 1].item())
        historical = current.fork(); self.keep(historical)
        historical.recent_input.add_(.7)
        a, next_a = owner.step(inputs, current); self.keep(next_a)
        b, next_b = owner.step(inputs, historical); self.keep(next_b)
        self.assertFalse(torch.equal(a, b)); self.assertFalse(torch.equal(next_a.recent_input, next_b.recent_input))
        owner.dynamics["r0"].fill_ternary_(-1)
        changed, next_changed = owner.step(inputs, state); self.keep(next_changed)
        self.assertFalse(torch.equal(first, changed))
        self.assertEqual(list(owner.parameters()), [])

    @torch.no_grad()
    def test_two_independent_compartments_only_compute_for_best_pick_and_keep_retained_state(self):
        from unittest.mock import patch
        owner, inputs = self.module(), torch.tensor([[.4, .2]])
        state = self.state(owner)
        owner.branches["r0"]._packed_forward_weight.copy_(N.pack_ternary_weight(
            torch.tensor([[1, 1], [1, 1], [-1, -1], [-1, -1]], dtype=torch.int8)))
        with patch.object(owner.branches["r0"], "forward", side_effect=AssertionError("ordinary work must not compute compartments")):
            ordinary, normal = owner.step(inputs, state); self.keep(normal)
        self.assertIsNone(normal.branches)
        active, compartment = owner.step(inputs, state, best_pick=True); self.keep(compartment)
        self.assertFalse(torch.equal(compartment.branches[:, 0, 0], compartment.branches[:, 0, 1]))
        self.assertFalse(torch.equal(active, ordinary))
        before = compartment.branches.clone()
        _output, retained = owner.step(inputs, compartment, best_pick=False); self.keep(retained)
        self.assertTrue(torch.equal(before, retained.branches))
        owner.branches["r0"].fill_ternary_(0)
        different, revised = owner.step(inputs, state, best_pick=True); self.keep(revised)
        after, normal_after = owner.step(inputs, state, best_pick=False); self.keep(normal_after)
        self.assertFalse(torch.equal(active, different)); self.assertTrue(torch.equal(ordinary, after))

    def test_construction_uses_private_rng_and_cleans_preconstruction_pressure(self):
        before = torch.random.get_rng_state().clone()
        self.module()
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        ledger = Ledger(); ledger.fail = "constructor scratch"
        generator = torch.Generator().manual_seed(27); original = generator.get_state().clone()
        with self.assertRaises(Pressure):
            R.StandardRegionalRevisiting(2, reserve=ledger.reserve, generator=generator)
        gc.collect()
        self.assertEqual(ledger.held, {})
        self.assertTrue(torch.equal(original, generator.get_state()))

    @torch.no_grad()
    def test_real_peer_feedback_returns_to_original_region_during_revisiting(self):
        owner, inputs = self.module(), torch.tensor([[.2, -.05]])
        state = self.state(owner)
        _output, both = owner.step(inputs, state); self.keep(both)
        owner.bridge["r0_to_r1"].fill_ternary_(0)
        _output, cut = owner.step(inputs, state); self.keep(cut)
        # r0 reads the identical original r1 in round1. Only subsequent
        # r1→r0 feedback can reflect cutting the opposite r0→r1 connection.
        self.assertFalse(torch.equal(both.activity[:, 0], cut.activity[:, 0]))
        self.assertTrue(torch.equal(state.activity, torch.zeros_like(state.activity)))
        self.assertEqual((both.position, cut.position, state.position), (1, 1, 0))

    @torch.no_grad()
    def test_learned_attention_and_prior_history_change_actual_later_output(self):
        owner, inputs = self.module(), torch.tensor([[.3, .2]])
        state = self.state(owner)
        first, prior = owner.step(inputs, state); self.keep(prior)
        historical, next_state = owner.step(inputs, prior); self.keep(next_state)
        self.assertFalse(torch.equal(first, historical))
        owner.query.fill_ternary_(-1)
        different, other = owner.step(inputs, prior); self.keep(other)
        self.assertFalse(torch.equal(historical, different))

    @torch.no_grad()
    def test_full_prefix_stepwise_and_restored_resume_are_causal_and_equal(self):
        owner = self.module()
        values = torch.tensor([[[.2, .1], [-.1, .3], [.4, -.2], [.05, .2]]])
        full, final = owner.sequence(values); self.keep(final)
        prefix, saved = owner.sequence(values[:, :2]); self.keep(saved)
        restored = owner.restore_state(saved.record()); self.keep(restored)
        suffix, resumed = owner.sequence(values[:, 2:], state=restored); self.keep(resumed)
        self.assertTrue(torch.equal(full, torch.cat((prefix, suffix), dim=1)))
        self.assertTrue(torch.equal(final.activity, resumed.activity))
        changed = values.clone(); changed[:, 2:] += 9
        future, future_state = owner.sequence(changed); self.keep(future_state)
        self.assertTrue(torch.equal(full[:, :2], future[:, :2]))
        self.assertNotEqual(saved.activity.data_ptr(), restored.activity.data_ptr())
        self.assertEqual((final.position, resumed.position, saved.position), (4, 4, 2))

    @torch.no_grad()
    def test_private_fork_mask_and_foreign_restore_do_not_rewrite_source(self):
        owner = self.module(); source = self.state(owner, 2)
        _, candidate = owner.step(torch.ones(2, 2), source, valid=torch.tensor([True, False])); self.keep(candidate)
        self.assertTrue(torch.equal(candidate.activity[1], source.activity[1]))
        fork = candidate.fork(); self.keep(fork)
        fork.activity[0].zero_()
        self.assertFalse(torch.equal(candidate.activity, fork.activity))
        record = dict(candidate.record(), owner="another-runtime")
        with self.assertRaises(ValueError): owner.restore_state(record)
        with self.assertRaises(RuntimeError): owner.close()

    @torch.no_grad()
    def test_resource_refusal_and_recursive_admission_leave_original_frontier(self):
        owner, source = self.module(), None
        source = self.state(owner); original = source.activity.clone(); held = dict(self.ledger.held)
        self.ledger.fail = "transition scratch"
        with self.assertRaises(Pressure): owner.step(torch.ones(1, 2), source)
        self.assertEqual(self.ledger.held, held)
        self.assertTrue(torch.equal(source.activity, original)); self.assertEqual(source.position, 0)
        self.ledger.fail = None
        self.ledger.on_reserve = lambda *_args: owner.step(torch.ones(1, 2), source)
        with self.assertRaisesRegex(RuntimeError, "recursively"): owner.step(torch.ones(1, 2), source)
        self.assertEqual(self.ledger.held, held)

    @torch.no_grad()
    def test_failed_release_retains_charge_and_explicit_retry_owns_it(self):
        owner = self.module(); source = self.state(owner)
        self.ledger.release_fault = True
        with self.assertRaises(R.StandardRegionalCleanupError) as raised: source.close()
        self.assertIs(raised.exception.retirement_owner, owner)
        self.assertTrue(self.ledger.held)
        self.ledger.release_fault = False
        owner.retry_cleanup(); source.close()

    @torch.no_grad()
    def test_actual_unbound_decoder_forward_is_causal_with_new_registered_owner(self):
        decoder, owner = self.decoder_shell(), self.module()
        decoder.standard_regional = owner
        prefix, full = torch.tensor([[1, 3]]), torch.tensor([[1, 3, 6, 4]])
        first = N.OmniDecoder._forward_bounded(decoder, prefix, memory_bias=torch.tensor([.1, -.2]))
        all_values = N.OmniDecoder._forward_bounded(decoder, full, memory_bias=torch.tensor([.1, -.2]))
        self.assertTrue(torch.equal(first["logits"], all_values["logits"][:, :2]))
        self.assertTrue(torch.equal(first["expert_routing"], all_values["expert_routing"][:, :2]))
        self.assertEqual(owner.owner_id, "decoder.standard_regional")
        self.assertFalse(hasattr(decoder, "_ultra_cortical_region"))

    @torch.no_grad()
    def test_no_registered_module_keeps_original_forward_and_unowned_regional_cache_fails_closed(self):
        decoder, ids = self.decoder_shell(), torch.tensor([[1, 2]])
        original = N.OmniDecoder._forward_bounded(decoder, ids)["logits"]
        decoder.standard_regional = self.module()
        with self.assertRaisesRegex(RuntimeError, "invocation-owned"):
            N.OmniDecoder._generation_step_bounded(decoder, ids, None, None)
        del decoder.standard_regional
        restored = N.OmniDecoder._forward_bounded(decoder, ids)["logits"]
        self.assertTrue(torch.equal(original, restored))

    def test_eval_input_adjoint_owns_graph_activity_without_updating_learned_bytes(self):
        owner = self.module().eval(); source = self.state(owner)
        before = {name: tensor.clone() for name, tensor in owner.named_buffers() if "packed_forward_weight" in name or "connection_state" in name}
        inputs = torch.tensor([[.2, .3]], requires_grad=True)
        output, candidate = owner.step(inputs, source); self.keep(candidate)
        gradient, = torch.autograd.grad(output.sum(), inputs)
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertTrue(bool(gradient.ne(0).any()))
        self.assertTrue(all(torch.equal(before[name], value) for name, value in owner.named_buffers() if name in before))
        source.close(); candidate.close()
        with self.assertRaisesRegex(RuntimeError, "derivative activity"): owner.close()
        del output, candidate, gradient
        gc.collect()
        owner.close()

    @torch.no_grad()
    def test_real_execution_codec_roundtrip_keeps_exact_private_frontier_and_rejects_foreign_owner(self):
        codec = importlib.import_module(PACKAGE + ".execution_state_codec")
        owner = self.module(); inputs = torch.tensor([[[.2, .1], [.3, -.2]]])
        _output, source = owner.sequence(inputs); self.keep(source)
        with tempfile.TemporaryDirectory(prefix="omni-standard-regional-state-") as directory:
            writer = codec.ExecutionStateWriter(directory)
            tree = writer.encode(source)
            self.assertEqual(tree["kind"], "standard-regional-state-v2")
            reader = codec.ExecutionStateReader(directory, writer.files, pager=None, device="cpu")
            try:
                image = reader.decode(tree)
                self.assertIs(type(image), R.StandardRegionalStateImage)
                restored = image.bind_verified(owner); self.keep(restored)
                self.assertEqual(restored.position, source.position)
                self.assertTrue(torch.equal(restored.activity, source.activity))
                self.assertNotEqual(restored.activity.data_ptr(), source.activity.data_ptr())
                changed = image.record(); changed["owner"] = "unrelated-owner"
                foreign = R.StandardRegionalStateImage(changed)
                try:
                    with self.assertRaises(ValueError): foreign.bind_verified(owner)
                finally: foreign.close()
                with self.assertRaises(ValueError): reader.decode(dict(tree, unknown=True))
            finally: reader.close()


if __name__ == "__main__": unittest.main()
