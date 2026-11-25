"""Owned cache and real Basic packed readout, without a brain constructor."""

import threading
import unittest
from unittest.mock import patch

import torch

from omni_core import basic_generation, basic_native_factory, model
from omni_core.basic_ternary_layout import BasicOwnerLayout
from omni_core.generation_history import retry_generation_history_cleanup
from omni_core.generation_invocation import GenerationInvocation
from omni_core.native_token_sampling import sample_native_token
from omni_core.utf8_text_boundary import Utf8TextBoundary
from omni_core.working_attention_paging import WorkingAttentionPager

from . import test_basic_nd_linear as basic
from .test_working_attention_paging import FixedTable, decoder_method_fixture


class BasicPortableLookaheadCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        basic.BasicNdLinearCases.setUpClass()
        cls.addClassCleanup(basic.BasicNdLinearCases.doClassCleanups)

    @torch.no_grad()
    def test_exact_readout_and_seeded_sampler_over_two_owned_successors(self):
        fixture = basic.BasicNdLinearCases()
        fixture.addCleanup = self.addCleanup
        fixture.setUp()
        declaration = basic_native_factory.BasicMatrixDeclaration(
            "decoder.language_head", BasicOwnerLayout(261, 8, True), 0.125)
        domain = basic_native_factory.BasicNativeDomain.native_linear_component(
            fixture.policy, fixture.pager("born"), (declaration,), seed=9103, kernel_directory=fixture.native)
        fixture.domains.append(domain)
        pager = WorkingAttentionPager(fixture.directory / "activity", resident_budget_bytes=65536,
            scratch_budget_bytes=65536, device_tile_budget_bytes=65536,
            resource_policy=fixture.policy, compute_device=torch.device("cpu"), page_tokens=8)
        fixture.activities.append(pager)
        domain.bind_working_pager(pager)
        decoder = decoder_method_fixture(pager)
        decoder.config.max_seq_len = 32
        decoder.config.vocab_size = 261
        decoder.embedding = FixedTable(torch.rand((261, 8), generator=torch.Generator().manual_seed(9)))
        decoder.language_head = next(iter(domain._owners.values()))
        decoder.eval()
        prefix = torch.tensor([[1, 68, 69, 68, 69]], dtype=torch.long)
        stopped = threading.Event()
        before_rng = torch.get_rng_state().clone()

        # A matrix component lacks six-root Basic host authority. Replace
        # ONLY that signature claim in this fixture, not the real forwards,
        # cache, packed operator, reservations, sampler, or verifier.
        def signature(owner):
            self.assertIs(owner, decoder)
            return tuple((id(value), value._version) for value in decoder.language_head.buffers())

        def draw(logits, rng, boundary, remaining):
            token, score, entropy = sample_native_token(logits, rng, temperature=.9, top_k=4, noise=.1,
                                                         text_boundaries=[boundary], remaining_tokens=remaining)
            result = int(token.item())
            boundary.accept(result)
            return result, score, entropy

        def kv(cache):
            return tuple(source.read(0, cache.length, torch.device("cpu")).clone()
                         for layer in cache.attention for source in (layer.key, layer.value))

        with patch.object(basic_generation, "basic_generation_signature", signature):
            expected, proposal, window = [], [], prefix
            rng, boundary = torch.Generator().manual_seed(23), Utf8TextBoundary()
            frame = GenerationInvocation((("decoder", decoder),))
            with frame.activate():
                prior = None
                try:
                    for remaining in (4, 3, 2):
                        logits, prior = decoder._generation_step(window, None, prior)
                        sample = draw(logits, rng, boundary, remaining)
                        expected.append((logits.clone(), decoder.last_generation_neural_state.clone(),
                            prior.hidden_sum.clone(), sample, rng.get_state().clone(), kv(prior)))
                        if remaining > 2:
                            self.assertTrue(3 <= sample[0] <= 258, "expected literal fixture draft")
                            proposal.append(sample[0])
                            window = torch.cat((window, torch.tensor([[sample[0]]])), dim=1)
                finally:
                    if prior is not None: prior.close()

            from omni_core.portable_lookahead import NativeLookaheadRound

            rng, boundary = torch.Generator().manual_seed(23), Utf8TextBoundary()
            frame = GenerationInvocation((("decoder", decoder),))
            with frame.activate():
                logits, cache = decoder._generation_step(prefix, None, None)
                current, round_ = cache, None
                try:
                    self.assertEqual(draw(logits, rng, boundary, 4), expected[0][3])
                    round_ = NativeLookaheadRound(decoder, prefix, None, cache, tuple(proposal),
                        stopped.is_set, reserve=fixture.policy.reserve_ram)
                    self.assertEqual(cache.length, prefix.shape[1])
                    self.assertTrue(torch.equal(rng.get_state(), expected[0][4]))
                    first = torch.cat((prefix, torch.tensor([[proposal[0]]])), dim=1)
                    wrong = first.clone()
                    wrong[0, -1] = 68 if proposal[0] != 68 else 69
                    self.assertIsNone(round_.take(wrong, cache))
                    stopped.set()
                    self.assertIsNone(round_.take(first, cache))
                    stopped.clear()
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(kv(cache), expected[0][5])))
                    window = prefix
                    for index, token in enumerate(proposal, 1):
                        window = torch.cat((window, torch.tensor([[token]])), dim=1)
                        logits, successor, state = round_.take(window, current)
                        current.close()
                        current = successor
                        self.assertTrue(torch.equal(logits, expected[index][0]))
                        self.assertTrue(torch.equal(state, expected[index][1]))
                        self.assertTrue(torch.equal(current.hidden_sum, expected[index][2]))
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(kv(current), expected[index][5])))
                        self.assertEqual(draw(logits, rng, boundary, 4 - index), expected[index][3])
                        self.assertTrue(torch.equal(rng.get_state(), expected[index][4]))
                finally:
                    if round_ is not None: round_.close()
                    current.close()

            from omni_core import portable_lookahead

            receipts, selected = [], []

            def observed(logits, generator, **sampling):
                result = sample_native_token(logits, generator, **sampling)
                receipts.append((int(result[0].item()), *result[1:], generator.get_state().clone()))
                return result

            def select(component, window, cue, cache, pick, boundary, remaining, *, ultra):
                # Inject only the winning choice; the live decoder still
                # executes, consumes, samples and retires real prepared rows.
                if selected: return None
                self.assertIs(component, decoder)
                self.assertFalse(ultra)
                self.assertEqual(int(pick.item()), proposal[0])
                candidate = NativeLookaheadRound(component, window, cue, cache, tuple(proposal),
                    stopped.is_set, reserve=fixture.policy.reserve_ram)
                selected.append(candidate)
                return candidate

            with patch.object(model, "sample_native_token", observed):
                stock = decoder.generate(prefix, max_new_tokens=4, top_k=4, noise=.1, seed=23)
                stock_receipts, receipts = receipts, []
                with patch.object(portable_lookahead, "maybe_native_lookahead", select):
                    staged = decoder.generate(prefix, max_new_tokens=4, top_k=4, noise=.1, seed=23,
                                              allow_cached_execution=True)
            self.assertTrue(torch.equal(stock[0], staged[0]))
            self.assertEqual(stock[1], staged[1])
            self.assertEqual(len(stock_receipts), len(receipts))
            for ordinary, speculative in zip(stock_receipts, receipts):
                self.assertEqual(ordinary[:3], speculative[:3])
                self.assertTrue(torch.equal(ordinary[3], speculative[3]))
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0].next, 2)
            self.assertEqual(selected[0].rows, [])
            del stock, staged  # Release the real response-history tensor views before quota cleanup.
            retry_generation_history_cleanup()
        self.assertTrue(torch.equal(torch.get_rng_state(), before_rng))

