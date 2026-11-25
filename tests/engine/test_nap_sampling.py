"""Private sampling boundary tests with an inert decoder-call facade.

No real decoder/brain is constructed or run. These verify exact operands,
scope cleanup, forbidden mutations and binary-judge handling, not model
sampling capability, semantic accuracy, training or full integration.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import math
from pathlib import Path
import sys
import types
import unittest

import torch


PACKAGE = "_omni_nap_sampling_components"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
G = importlib.import_module(PACKAGE + ".generation_invocation")
N = importlib.import_module(PACKAGE + ".nap_sampling")
O = importlib.import_module(PACKAGE + ".nap_objectives")
S = importlib.import_module(PACKAGE + ".native_token_sampling")


class Tokenizer:
    def encode(self, text, *, add_bos, add_eos):
        return ([256] if add_bos else []) + list(text.encode("utf-8")) + ([257] if add_eos else [])
    def decode(self, tokens): return bytes(value for value in tokens if value < 256).decode("utf-8")


class Decoder(G.GenerationMetadataOwner, torch.nn.Module):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.child = torch.nn.Identity(); self.child.eval()
        self.last_generation_stop_reason = "original-visible-reply"
        self.calls, self.next_text, self.next_reason, self.corrupt = [], "1", "eos", False
        self.revision, self.mutate_during_generation = 0, False
    def _generation_signature(self, memory_bias, *, learned_only=False):
        # Inert native-version contract: this facade is NOT a real decoder.
        return (self.revision, self.training, self.child.training)
    def generate(self, ids, **kwargs):
        self.calls.append((ids.clone(), kwargs))
        self.last_generation_stop_reason = self.next_reason
        if self.mutate_during_generation: self.revision += 1
        prefix = ids.clone()
        if self.corrupt: prefix[0, 0] = 0
        return torch.cat((prefix, torch.tensor([list(self.next_text.encode("utf-8"))], dtype=torch.long)), dim=1), []


class NapSamplingTests(unittest.TestCase):
    def facade(self):
        decoder = Decoder()
        held = []
        @contextmanager
        def reserve(size, label):
            held.append((size, label))
            try: yield None
            finally: held.pop()
        facade = types.SimpleNamespace(decoder=decoder, tokenizer=Tokenizer(), device=torch.device("cpu"),
            config=types.SimpleNamespace(vocab_size=258, max_seq_len=2048),
            resource_policy=types.SimpleNamespace(reserve_ram=reserve),
            _trainable_modules=lambda: (decoder,), parameter_checksum=lambda: "a" * 64)
        return facade, held

    def test_exact_existing_decoder_call_and_private_metadata_modes_cleanup(self):
        facade, held = self.facade()
        result = N.sample_same_brain(facade, [256, 65], max_new_tokens=4, seed=7, temperature=.8)
        self.assertEqual(result.prompt_tokens, (256, 65)); self.assertEqual(result.completion_tokens, (49,))
        self.assertEqual(result.text, "1"); self.assertEqual(result.source_revision_sha256, N.policy_source_identity(facade))
        self.assertEqual(facade.decoder.last_generation_stop_reason, "original-visible-reply")
        self.assertTrue(facade.decoder.training); self.assertFalse(facade.decoder.child.training)
        self.assertIsNone(G.current_generation_invocation()); self.assertEqual(held, [])
        _ids, options = facade.decoder.calls[0]
        self.assertEqual((options["max_new_tokens"], options["top_k"], options["noise"], options["seed"]), (4, 0, 0., 7))
        self.assertFalse(options["use_cache"])

    def test_oversized_context_refuses_before_decoder_without_shortening(self):
        facade, held = self.facade(); facade.config.max_seq_len = 4
        with self.assertRaisesRegex(ValueError, "no input was truncated"):
            N.sample_same_brain(facade, [256, 65, 66], max_new_tokens=2, seed=1, temperature=1.)
        self.assertEqual(facade.decoder.calls, []); self.assertEqual(held, [])

    def test_invalid_boolean_nonfinite_and_vocab_operands_are_not_coerced(self):
        facade, _held = self.facade()
        for override in ({"max_new_tokens": True}, {"seed": True}, {"temperature": float("nan")},
                         {"temperature": 0}, {"prompt_tokens": [True]}, {"prompt_tokens": [999]}):
            values = dict(prompt_tokens=[256, 65], max_new_tokens=2, seed=1, temperature=1.)
            values.update(override)
            with self.subTest(override=override), self.assertRaises(ValueError): N.sample_same_brain(facade, **values)
        self.assertEqual(facade.decoder.calls, [])

    def test_source_prefix_corruption_and_empty_result_fail_without_leaking_state(self):
        facade, held = self.facade(); facade.decoder.corrupt = True
        with self.assertRaisesRegex(RuntimeError, "prompt prefix"):
            N.sample_same_brain(facade, [256, 65], max_new_tokens=2, seed=1, temperature=1.)
        facade.decoder.corrupt = False; facade.decoder.next_text = ""
        with self.assertRaisesRegex(ValueError, "no completion"):
            N.sample_same_brain(facade, [256, 65], max_new_tokens=2, seed=1, temperature=1.)
        self.assertEqual(held, []); self.assertIsNone(G.current_generation_invocation())
        self.assertEqual(facade.decoder.last_generation_stop_reason, "original-visible-reply")

    def test_parameter_mutation_cannot_return_a_successful_sample(self):
        facade, held = self.facade()
        facade.decoder.mutate_during_generation = True
        with self.assertRaisesRegex(RuntimeError, "changed learned"):
            N.sample_same_brain(facade, [256, 65], max_new_tokens=2, seed=1, temperature=1.)
        self.assertEqual(held, []); self.assertIsNone(G.current_generation_invocation())

    def test_stop_is_not_scored_as_a_completed_judgment(self):
        facade, held = self.facade(); facade.decoder.next_reason = "cancelled"
        with self.assertRaises(InterruptedError):
            N.sample_same_brain(facade, [256, 65], max_new_tokens=2, seed=1, temperature=1.)
        self.assertEqual(held, [])
        calls = len(facade.decoder.calls)
        with self.assertRaises(InterruptedError):
            N.sample_same_brain(facade, [256, 65], max_new_tokens=2, seed=1, temperature=1., cancelled=lambda: True)
        self.assertEqual(len(facade.decoder.calls), calls)

    def test_semantic_verdict_is_actual_binary_output_not_similarity_fallback(self):
        facade, held = self.facade()
        for text, expected in (("1", 1), ("0", 0), (" 1 ", 1)):
            facade.decoder.next_text = text
            self.assertEqual(N.semantic_equivalence(facade, "red", "blue", seed=2, max_new_tokens=8), expected)
        for text in ("yes", "0.9", "10", "equivalent"):
            facade.decoder.next_text = text
            with self.assertRaisesRegex(ValueError, "valid binary verdict"):
                N.semantic_equivalence(facade, "same", "same", seed=2, max_new_tokens=16)
        self.assertEqual(held, [])

    def test_sample_digest_binds_token_boundaries(self):
        one = N.NapSample((1, 2), (3,), "", "eos", 1, "a" * 64, None)
        two = N.NapSample((1,), (2, 3), "", "eos", 1, "a" * 64, None)
        self.assertNotEqual(N.sample_digest(one), N.sample_digest(two))

    def test_on_policy_receipt_rejects_changed_weights_masks_and_graph(self):
        facade, _held = self.facade()
        facade.decoder._packed_structural_fields = ("active_experts",)
        facade.decoder.active_experts = (0,)
        sample = N.sample_same_brain(facade, [256, 65], max_new_tokens=2, seed=1, temperature=1.)
        N.require_sample_source(facade, sample)
        facade.decoder.active_experts = ()
        with self.assertRaisesRegex(ValueError, "resample"): N.require_sample_source(facade, sample)
        facade.decoder.active_experts = (0,)
        facade.decoder.revision += 1
        with self.assertRaisesRegex(ValueError, "resample"): N.require_sample_source(facade, sample)
        facade.decoder.revision -= 1
        facade.decoder.extra = torch.nn.Identity()
        with self.assertRaisesRegex(ValueError, "resample"): N.require_sample_source(facade, sample)

    def test_source_uses_actual_versions_without_whole_brain_hash_or_training_flag_false_positive(self):
        facade, held = self.facade()
        def forbidden(): raise AssertionError("a rollout must not stream whole-brain learned bytes")
        facade.parameter_checksum = forbidden
        sample = N.sample_same_brain(facade, [256, 65], max_new_tokens=2, seed=1, temperature=1.)
        facade.decoder.training = False; facade.decoder.child.training = True
        N.require_sample_source(facade, sample)
        self.assertFalse(facade.decoder.training); self.assertTrue(facade.decoder.child.training)
        self.assertEqual(held, [])

    def test_tensor_backed_native_structural_controls_bind_versions_without_materializing_bytes(self):
        facade, held = self.facade()
        facade.decoder._packed_structural_fields = ("_record_meta",)
        facade.decoder.register_buffer("_record_meta", torch.tensor([1, 2], dtype=torch.long))
        sample = N.sample_same_brain(facade, [256, 65], max_new_tokens=2, seed=1, temperature=1.)
        N.require_sample_source(facade, sample)
        facade.decoder._record_meta[0] = 3
        with self.assertRaisesRegex(ValueError, "resample"): N.require_sample_source(facade, sample)
        self.assertEqual(held, [])

    def test_replayed_policy_matches_real_native_sampler_temperature_utf8_and_budget(self):
        raw = torch.arange(3 * 259, dtype=torch.float32).reshape(3, 259).sin()
        raw[:, 0] = 1000.  # Impossible structural token must not enter the law.
        generator = torch.Generator().manual_seed(19)
        boundary, tokens, probabilities = N.Utf8TextBoundary(), [], []
        for index in range(3):
            token, log_probability, _entropy = S.sample_native_token(raw[index:index + 1], generator,
                temperature=.7, top_k=0, noise=0., text_boundaries=[boundary], remaining_tokens=3-index)
            selected = int(token.item()); tokens.append(selected); probabilities.append(log_probability)
            boundary.accept(selected)
            if boundary.ended: break
        sample = N.NapSample((1,), tuple(tokens), "", "budget", 19, "a" * 64, None, .7, 3)
        actual = N.sample_policy_log_probabilities(raw[:len(tokens)], sample)
        self.assertTrue(torch.allclose(actual[0], torch.tensor(probabilities), atol=1e-6))
        wrong = torch.log_softmax(raw[:len(tokens)], -1).gather(1, torch.tensor(tokens)[:, None])[:, 0]
        self.assertFalse(torch.allclose(actual[0], wrong))

    def test_exact_transformed_policy_gradient_masks_structural_tokens(self):
        raw = torch.full((1, 259), -100., dtype=torch.float64)
        raw[0, 0], raw[0, 68], raw[0, 69] = 100., 0., math.log(3.)
        raw.requires_grad_()
        sample = N.NapSample((1,), (68,), "A", "budget", 1, "a" * 64, None, 2., 1)
        logs = N.sample_policy_log_probabilities(raw, sample)
        loss = O.reinforce_from_sample_log_probabilities(logs, torch.tensor([[True]]), torch.tensor([.6]))
        loss.backward()
        probability = 1. / (1. + math.sqrt(3.))
        self.assertAlmostEqual(float(logs[0, 0]), math.log(probability), places=6)
        self.assertAlmostEqual(float(raw.grad[0, 68]), .6 * (probability - 1) / 2, places=6)
        self.assertAlmostEqual(float(raw.grad[0, 69]), .6 * (1 - probability) / 2, places=6)
        self.assertEqual(float(raw.grad[0, 0]), 0.)

    def test_policy_replay_rejects_dream_routes_bad_utf8_and_tokens_after_eos(self):
        invalid = [N.NapSample((1,), (0,), "", "budget", 1, "a"*64, None, 1., 1),
            N.NapSample((1,), (0xC3+3,), "", "budget", 1, "a"*64, None, 1., 2),
            N.NapSample((1,), (2, 68), "", "eos", 1, "a"*64, None, 1., 2),
            N.NapSample((1,), (68,), "A", "budget", 1, "a"*64, {"dream": True}, 1., 1)]
        for sample in invalid:
            with self.subTest(tokens=sample.completion_tokens), self.assertRaises(ValueError):
                N.sample_policy_log_probabilities(torch.zeros((len(sample.completion_tokens), 259)), sample)


if __name__ == "__main__": unittest.main()
