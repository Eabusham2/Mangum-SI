"""Analytic Sleep-objective components; no model, brain, training or provider.

The module is loaded directly so importing this test cannot initialize the
omni_core package or its neural runtime. Tiny differentiable logit tensors
verify mathematical gradients, not trained-model improvement or integration.
"""
from __future__ import annotations

import importlib.util
import itertools
import math
from pathlib import Path
import sys
import unittest

import torch


_PATH = Path(__file__).resolve().parents[2] / "engine" / "omni_core" / "nap_objectives.py"
_SPEC = importlib.util.spec_from_file_location("_omni_nap_objectives_component", _PATH)
N = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = N
_SPEC.loader.exec_module(N)


def batch(teacher, student, mask):
    return N.DistillationBatch(torch.tensor(teacher, dtype=torch.float64).log().requires_grad_(),
        torch.tensor(student, dtype=torch.float64).log().requires_grad_(), torch.tensor(mask, dtype=torch.bool))


class NapObjectiveTests(unittest.TestCase):
    def test_forward_kl_matches_manual_distribution_and_exact_mask(self):
        value = batch([[[.8, .2], [.1, .9], [.5, .5]]],
                      [[[.5, .5], [.7, .3], [.2, .8]]], [[True, False, True]])
        actual = N.tokenwise_forward_kl(value)
        expected = [.8 * math.log(.8 / .5) + .2 * math.log(.2 / .5), 0.,
                    .5 * math.log(.5 / .2) + .5 * math.log(.5 / .8)]
        self.assertTrue(torch.allclose(actual, torch.tensor([expected], dtype=torch.float64), atol=1e-12))
        actual.sum().backward()
        self.assertIsNone(value.teacher_logits.grad)
        self.assertTrue(torch.equal(value.student_logits.grad[:, 1], torch.zeros((1, 2), dtype=torch.float64)))
        expected_gradient = torch.tensor([[[-.3, .3], [0., 0.], [-.3, .3]]], dtype=torch.float64)
        self.assertTrue(torch.allclose(value.student_logits.grad, expected_gradient, atol=1e-12))

    def test_gkd_weights_independent_sequence_expectations_not_batch_counts(self):
        teacher = batch([[[.8, .2]]], [[[.5, .5]]], [[True]])
        student = batch([[[.6, .4]], [[.6, .4]], [[.6, .4]]],
                        [[[.3, .7]], [[.3, .7]], [[.3, .7]]], [[True], [True], [True]])
        expected_teacher = .8 * math.log(1.6) + .2 * math.log(.4)
        expected_student = .6 * math.log(2) + .4 * math.log(.4 / .7)
        actual = N.gkd_loss(teacher_sampled=teacher, student_sampled=student, student_fraction=.25)
        self.assertAlmostEqual(actual.item(), .75 * expected_teacher + .25 * expected_student, places=12)
        actual.backward()
        self.assertIsNone(teacher.teacher_logits.grad)
        self.assertIsNone(student.teacher_logits.grad)
        self.assertTrue(torch.allclose(student.student_logits.grad[:, 0],
            torch.tensor([[-.025, .025]] * 3, dtype=torch.float64), atol=1e-12))

    def test_gkd_endpoints_do_not_require_or_evaluate_inactive_branch(self):
        value = batch([[[.8, .2]]], [[[.5, .5]]], [[True]])
        expected = N.sequence_distillation_loss(value).item()
        self.assertAlmostEqual(N.gkd_loss(teacher_sampled=value, student_sampled=None, student_fraction=0).item(), expected)
        self.assertAlmostEqual(N.gkd_loss(teacher_sampled=None, student_sampled=value, student_fraction=1).item(), expected)
        for kwargs in ({"teacher_sampled": None, "student_sampled": value, "student_fraction": .5},
                       {"teacher_sampled": value, "student_sampled": value, "student_fraction": 0},
                       {"teacher_sampled": None, "student_sampled": value, "student_fraction": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): N.gkd_loss(**kwargs)

    def test_sequence_reduction_retains_all_scored_tokens_not_token_mean(self):
        value = batch([[[.8, .2], [.8, .2]], [[.8, .2], [.8, .2]]],
                      [[[.5, .5], [.5, .5]], [[.5, .5], [.5, .5]]], [[True, True], [True, False]])
        one = .8 * math.log(1.6) + .2 * math.log(.4)
        self.assertAlmostEqual(N.sequence_distillation_loss(value).item(), 1.5 * one, places=12)

    def test_token_distance_matches_exhaustive_small_reference(self):
        def exact(a, b):
            table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
            for i in range(len(a) + 1): table[i][0] = i
            for j in range(len(b) + 1): table[0][j] = j
            for i in range(1, len(a) + 1):
                for j in range(1, len(b) + 1):
                    table[i][j] = min(table[i-1][j] + 1, table[i][j-1] + 1, table[i-1][j-1] + (a[i-1] != b[j-1]))
            return table[-1][-1]
        words = [tokens for size in range(4) for tokens in itertools.product(range(2), repeat=size)]
        for first, second in itertools.product(words, repeat=2):
            distance = exact(first, second)
            for threshold in range(4):
                self.assertEqual(N.bounded_token_levenshtein(first, second, threshold=threshold),
                    distance if distance <= threshold else threshold + 1)

    def test_long_distance_uses_bounded_band_without_truncating(self):
        original = [3] * 100_000
        changed = original[:-1] + [4]
        self.assertEqual(N.bounded_token_levenshtein(original, changed, threshold=1), 1)
        self.assertEqual(N.bounded_token_levenshtein(original, changed, threshold=0), 1)
        self.assertEqual(N.bounded_token_levenshtein(original, [3], threshold=3), 4)

    def test_lti_uses_binary_semantics_and_thresholded_normalized_token_distance(self):
        references = torch.tensor([[9, 1, 2, 3, -100], [9, 1, 2, 3, -100], [9, 4, 5, 6, -100]])
        samples = torch.tensor([[8, 1, 7, 3, -100], [8, 7, 8, 9, -100], [8, 4, 5, 6, -100]])
        mask = torch.tensor([[False, True, True, True, False]] * 3)
        actual = N.lti_rewards(references, samples, reference_mask=mask, sampled_mask=mask,
            semantic_rewards=torch.tensor([1., 1., 0.], dtype=torch.float64), semantic_weight=.25,
            edit_distance_threshold=1)
        self.assertTrue(torch.allclose(actual, torch.tensor([.75, .25, .75], dtype=torch.float64)))

    def test_empty_completion_limits_and_unequal_lengths(self):
        mask = torch.zeros((1, 0), dtype=torch.bool)
        tokens = torch.zeros((1, 0), dtype=torch.long)
        actual = N.lti_rewards(tokens, tokens, reference_mask=mask, sampled_mask=mask,
            semantic_rewards=torch.tensor([1.]), semantic_weight=.5, edit_distance_threshold=0)
        self.assertEqual(actual.item(), 1.)
        actual = N.lti_rewards(torch.tensor([[1, 2, 3]]), torch.tensor([[1, 3]]),
            reference_mask=torch.ones((1, 3), dtype=torch.bool), sampled_mask=torch.ones((1, 2), dtype=torch.bool),
            semantic_rewards=torch.tensor([0.], dtype=torch.float64), semantic_weight=0., edit_distance_threshold=1)
        self.assertAlmostEqual(actual.item(), 2 / 3, places=12)

    def test_semantic_judge_cannot_be_replaced_by_soft_similarity_or_gradient(self):
        tokens, mask = torch.tensor([[1]]), torch.tensor([[True]])
        for semantic in (torch.tensor([.9]), torch.tensor([float("nan")]), torch.tensor([2.]),
                         torch.tensor([1.], requires_grad=True)):
            with self.subTest(semantic=semantic), self.assertRaisesRegex(ValueError, "binary frozen-judge"):
                N.lti_rewards(tokens, tokens, reference_mask=mask, sampled_mask=mask,
                    semantic_rewards=semantic, semantic_weight=.5, edit_distance_threshold=1)

    def test_reinforce_matches_analytic_gradient_and_detaches_rewards_and_baseline(self):
        logits = torch.tensor([[[math.log(.3), math.log(.7)], [math.log(.4), math.log(.6)], [0., 0.]]],
                              dtype=torch.float64, requires_grad=True)
        rewards = torch.tensor([.9], dtype=torch.float64, requires_grad=True)
        baseline = torch.tensor([.2], dtype=torch.float64, requires_grad=True)
        actual = N.on_policy_reinforce_loss(logits, torch.tensor([[1, 0, -100]]),
            torch.tensor([[True, True, False]]), rewards, baseline=baseline)
        self.assertAlmostEqual(actual.item(), -.7 * (math.log(.7) + math.log(.4)), places=12)
        actual.backward()
        expected = torch.tensor([[[.21, -.21], [-.42, .42], [0., 0.]]], dtype=torch.float64)
        self.assertTrue(torch.allclose(logits.grad, expected, atol=1e-12))
        self.assertIsNone(rewards.grad)
        self.assertIsNone(baseline.grad)

    def test_knowledge_seeding_sign_and_weights_match_paper_maximization(self):
        value = batch([[[.8, .2]]], [[[.3, .7]]], [[True]])
        result = N.knowledge_seeding_loss(value, torch.tensor([[1]]), torch.tensor([.6], dtype=torch.float64),
            distillation_weight=.4)
        kl = .8 * math.log(.8 / .3) + .2 * math.log(.2 / .7)
        pg = -.6 * math.log(.7)
        self.assertAlmostEqual(result.loss.item(), .4 * kl + .6 * pg, places=12)
        self.assertAlmostEqual(result.mean_reward.item(), .6, places=12)
        result.loss.backward()
        expected = torch.tensor([[[-.2 + .108, .2 - .108]]], dtype=torch.float64)
        self.assertTrue(torch.allclose(value.student_logits.grad, expected, atol=1e-12))
        self.assertIsNone(value.teacher_logits.grad)

    def test_invalid_logits_masks_tokens_and_coefficients_fail_explicitly(self):
        good = batch([[[.8, .2]]], [[[.5, .5]]], [[True]])
        bad = [N.DistillationBatch(good.teacher_logits, good.student_logits, torch.tensor([[1]])),
               N.DistillationBatch(good.teacher_logits, good.student_logits, torch.tensor([[False]])),
               N.DistillationBatch(torch.zeros((1, 1, 3)), good.student_logits, good.completion_mask),
               N.DistillationBatch(good.teacher_logits, torch.tensor([[[float("nan"), 0.]]]), good.completion_mask)]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError): N.tokenwise_forward_kl(value)
        for tokens in (torch.tensor([[2]]), torch.tensor([[.5]])):
            with self.assertRaises(ValueError):
                N.on_policy_reinforce_loss(good.student_logits, tokens, good.completion_mask, torch.tensor([1.]))
        for coefficient in (-.1, 1.1, True, float("inf")):
            with self.assertRaises(ValueError):
                N.knowledge_seeding_loss(good, torch.tensor([[0]]), torch.tensor([1.]), distillation_weight=coefficient)
        for first, second, threshold in (([1], [True], 1), ([1], [1], -1), ([1], [1], True)):
            with self.assertRaises(ValueError): N.bounded_token_levenshtein(first, second, threshold=threshold)

    def test_half_precision_kl_is_accumulated_in_float32(self):
        teacher = torch.tensor([[[8., -8.]]], dtype=torch.float16)
        student = torch.tensor([[[0., 0.]]], dtype=torch.float16, requires_grad=True)
        loss = N.sequence_distillation_loss(N.DistillationBatch(teacher, student, torch.tensor([[True]])))
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())


if __name__ == "__main__":
    unittest.main()
