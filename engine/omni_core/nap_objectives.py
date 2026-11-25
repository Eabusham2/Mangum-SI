"""Tensor objectives from Google's Sleep paper, not a neural runtime.

Source: https://arxiv.org/pdf/2606.03979v2, section 3.3, pp. 8--9:
* the GKD mixture immediately before equation (3);
* binary semantic plus thresholded Levenshtein reward, equations (3)--(4);
* the reward-minus-divergence Knowledge Seeding objective after equation (4).

The paper leaves the divergence configurable. These functions implement its
forward-KL specialization. They sum token divergences within each completion
and average independent sequences, matching an expectation over sequences.
There is no implicit length normalization, reward heuristic, cosine surrogate,
PPO clipping, temperature rescaling, or selected hyperparameter default.

Teacher tensors and sampled token identities are stop-gradient. The policy
gradient is a REINFORCE estimator of the paper's reward expectation; its scalar
value is a gradient surrogate, not the expected reward itself. A supplied
baseline must be independent of the sampled completion and is detached here.

Callers must establish genuine on/off-policy provenance, obtain binary labels
from a frozen semantic judge, freeze existing native weights, and own resource,
checkpoint, and publication transactions. Tensor validation cannot establish
those runtime properties. Importing this module imports no Omni model and
starts no learning, sampling, worker, timer, or background activity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DistillationBatch:
    """Aligned next-token logits on the same already sampled token histories.

    ``completion_mask`` excludes prompts, padding and any unscored positions.
    The caller aligns causal logits and targets before entering this module.
    """

    teacher_logits: torch.Tensor
    student_logits: torch.Tensor
    completion_mask: torch.Tensor


@dataclass(frozen=True)
class KnowledgeSeedingLoss:
    loss: torch.Tensor
    divergence_loss: torch.Tensor
    policy_gradient_loss: torch.Tensor
    mean_reward: torch.Tensor


def _fraction(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(label + " must be a finite number in [0, 1]")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(label + " must be a finite number in [0, 1]")
    return value


def _tensor(value: torch.Tensor, label: str, *, dimensions: int) -> torch.Tensor:
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
            or value.is_meta or value.ndim != dimensions):
        raise ValueError(label + " has an invalid tensor layout")
    return value


def _logits(value: torch.Tensor, label: str) -> torch.Tensor:
    value = _tensor(value, label, dimensions=3)
    if (not value.is_floating_point() or any(size < 1 for size in value.shape)
            or not bool(torch.isfinite(value).all())):
        raise ValueError(label + " must contain finite [batch, tokens, vocabulary] logits")
    # Accumulate half/bfloat16 probabilities in float32, retaining float64
    # when provided for reference calculations and numerical verification.
    return value.to(dtype=torch.float64 if value.dtype == torch.float64 else torch.float32)


def _mask(value: torch.Tensor, shape, device, *, nonempty: bool) -> torch.Tensor:
    value = _tensor(value, "completion mask", dimensions=2)
    if value.dtype != torch.bool or tuple(value.shape) != tuple(shape) or value.device != device:
        raise ValueError("completion mask must be an aligned boolean tensor on the logits/tokens device")
    if nonempty and not bool(value.any(dim=1).all()):
        raise ValueError("every sequence needs at least one scored completion token")
    return value


def tokenwise_forward_kl(batch: DistillationBatch) -> torch.Tensor:
    """Return masked KL(teacher || student) at every scored token position.

    There is no derivative through the teacher distribution or through the
    choice of sampled histories. Gradients do reach the student's conditional
    logits. Reduction over sequences is deliberately a separate operation.
    """
    if type(batch) is not DistillationBatch:
        raise ValueError("distillation requires an explicit aligned batch")
    teacher = _logits(batch.teacher_logits, "teacher logits").detach()
    student = _logits(batch.student_logits, "student logits")
    if teacher.shape != student.shape or teacher.device != student.device:
        raise ValueError("teacher and student logits must share shape, vocabulary and device")
    mask = _mask(batch.completion_mask, student.shape[:2], student.device, nonempty=True)
    dtype = torch.promote_types(teacher.dtype, student.dtype)
    teacher_log = F.log_softmax(teacher.to(dtype=dtype), dim=-1)
    student_log = F.log_softmax(student.to(dtype=dtype), dim=-1)
    divergence = (teacher_log.exp() * (teacher_log - student_log)).sum(dim=-1)
    return divergence.masked_fill(~mask, 0.0)


def sequence_distillation_loss(batch: DistillationBatch) -> torch.Tensor:
    """Mean sequence divergence, summing only actual completion positions."""
    return tokenwise_forward_kl(batch).sum(dim=1).mean()


def gkd_loss(*, teacher_sampled: DistillationBatch | None,
             student_sampled: DistillationBatch | None,
             student_fraction: float) -> torch.Tensor:
    """(1-lambda) E_teacher_data[KL] + lambda E_student_samples[KL].

    Each branch is a separately normalized sequence expectation, so unequal
    branch batch sizes cannot silently change lambda. A zero-weight branch
    must be absent and is never evaluated or required to generate samples.
    """
    fraction = _fraction(student_fraction, "student fraction")
    if (teacher_sampled is None) != (fraction == 1.0):
        raise ValueError("teacher-sampled batch is required exactly when its mixture weight is positive")
    if (student_sampled is None) != (fraction == 0.0):
        raise ValueError("student-sampled batch is required exactly when its mixture weight is positive")
    if fraction == 0.0:
        return sequence_distillation_loss(teacher_sampled)
    if fraction == 1.0:
        return sequence_distillation_loss(student_sampled)
    teacher_term = sequence_distillation_loss(teacher_sampled)
    student_term = sequence_distillation_loss(student_sampled)
    if teacher_term.device != student_term.device:
        raise ValueError("GKD expectations must use the same computation device")
    return (1.0 - fraction) * teacher_term + fraction * student_term


def bounded_token_levenshtein(reference: Sequence[int], sampled: Sequence[int],
                             *, threshold: int) -> int:
    """Exact token edit distance up to threshold, otherwise threshold + 1.

    Uses a banded two-row dynamic program: O(min(length, 2*threshold+1))
    auxiliary entries, never a quadratic matrix. No input is truncated.
    Values above the threshold are deliberately indistinguishable because
    equation (4) assigns every such sequence the same zero absolute reward.
    """
    if type(threshold) is not int or threshold < 0:
        raise ValueError("edit-distance threshold must be a nonnegative integer")
    if (not isinstance(reference, (tuple, list)) or not isinstance(sampled, (tuple, list))
            or any(type(value) is not int or value < 0 for values in (reference, sampled) for value in values)):
        raise ValueError("edit distance requires complete nonnegative integer-token sequences")
    if len(reference) < len(sampled):
        reference, sampled = sampled, reference
    rows, columns = len(reference), len(sampled)
    outside = threshold + 1
    if rows - columns > threshold:
        return outside
    if not columns:
        return rows
    previous = {column: column for column in range(min(columns, threshold) + 1)}
    for row in range(1, rows + 1):
        current = {0: row} if row <= threshold else {}
        for column in range(max(1, row - threshold), min(columns, row + threshold) + 1):
            distance = min(previous.get(column, outside) + 1,
                current.get(column - 1, outside) + 1,
                previous.get(column - 1, outside) + (reference[row - 1] != sampled[column - 1]))
            if distance <= threshold:
                current[column] = distance
        if not current:
            return outside
        previous = current
    return previous.get(columns, outside)


def _token_rows(tokens: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
    tokens = _tensor(tokens, "completion tokens", dimensions=2)
    if tokens.dtype != torch.long or tokens.shape[0] < 1:
        raise ValueError("completion tokens must be a nonempty batch of integer token IDs")
    mask = _mask(mask, tokens.shape, tokens.device, nonempty=False)
    if bool((tokens.masked_select(mask) < 0).any()):
        raise ValueError("scored completion token IDs must be nonnegative")
    return [row.masked_select(selected).detach().cpu().tolist() for row, selected in zip(tokens, mask)]


def lti_rewards(reference_tokens: torch.Tensor, sampled_tokens: torch.Tensor, *,
                reference_mask: torch.Tensor, sampled_mask: torch.Tensor,
                semantic_rewards: torch.Tensor, semantic_weight: float,
                edit_distance_threshold: int) -> torch.Tensor:
    """Paper equations (3)--(4), with externally supplied frozen-judge labels.

    Semantic labels must be literal 0/1 and gradient-free. This function does
    not substitute a lexical/embedding similarity for the semantic judge.
    The all-empty exact match has absolute reward 1 (the zero-distance limit);
    a nonempty-vs-empty comparison has absolute reward 0.
    """
    gamma = _fraction(semantic_weight, "semantic weight")
    references = _token_rows(reference_tokens, reference_mask)
    samples = _token_rows(sampled_tokens, sampled_mask)
    if len(references) != len(samples) or reference_tokens.device != sampled_tokens.device:
        raise ValueError("LTI reference and sampled completions must align by sequence and device")
    semantic = _tensor(semantic_rewards, "semantic rewards", dimensions=1)
    if (semantic.shape != (len(samples),) or semantic.device != sampled_tokens.device
            or semantic.is_complex() or semantic.requires_grad
            or not bool(((semantic == 0) | (semantic == 1)).all())):
        raise ValueError("semantic rewards must be aligned, gradient-free binary frozen-judge labels")
    absolute = []
    for reference, sampled in zip(references, samples):
        distance = bounded_token_levenshtein(reference, sampled, threshold=edit_distance_threshold)
        length = max(len(reference), len(sampled))
        absolute.append((1.0 if length == 0 else 1.0 - distance / length)
            if distance <= edit_distance_threshold else 0.0)
    dtype = torch.float64 if semantic.dtype == torch.float64 else torch.float32
    absolute = torch.tensor(absolute, dtype=dtype, device=semantic.device)
    return gamma * semantic.detach().to(dtype=dtype) + (1.0 - gamma) * absolute


def _sampled_log_probabilities(logits: torch.Tensor, sampled_tokens: torch.Tensor,
                               completion_mask: torch.Tensor) -> torch.Tensor:
    logits = _logits(logits, "student policy logits")
    tokens = _tensor(sampled_tokens, "sampled token IDs", dimensions=2)
    if tokens.dtype != torch.long or tokens.shape != logits.shape[:2] or tokens.device != logits.device:
        raise ValueError("sampled token IDs must align with the exact student policy logits")
    mask = _mask(completion_mask, tokens.shape, tokens.device, nonempty=True)
    scored = tokens.masked_select(mask)
    if bool(((scored < 0) | (scored >= logits.shape[-1])).any()):
        raise ValueError("sampled completion token ID lies outside the policy vocabulary")
    # Discrete sampled identities carry no sampling-path derivative; masking
    # before gather also permits conventional -100 padding outside completion.
    safe_tokens = tokens.detach().masked_fill(~mask, 0)
    selected = F.log_softmax(logits, dim=-1).gather(-1, safe_tokens.unsqueeze(-1)).squeeze(-1)
    return selected.masked_fill(~mask, 0.0).sum(dim=1)


def _reward_vector(value: torch.Tensor, like: torch.Tensor, label: str) -> torch.Tensor:
    value = _tensor(value, label, dimensions=1)
    if (not value.is_floating_point() or value.shape != like.shape or value.device != like.device
            or not bool(torch.isfinite(value).all())):
        raise ValueError(label + " must be a finite aligned sequence vector")
    return value.detach().to(dtype=like.dtype)


def on_policy_reinforce_loss(student_logits: torch.Tensor, sampled_tokens: torch.Tensor,
                             completion_mask: torch.Tensor, rewards: torch.Tensor, *,
                             baseline: torch.Tensor | None = None) -> torch.Tensor:
    """Negative reward policy gradient, averaged over actual sampled sequences.

    Sampling must come from this same policy and masks must include only its
    sampled completion. An optional action-independent baseline is detached.
    The sequence log probability is a SUM, not a length-normalized average.
    """
    log_probabilities = _sampled_log_probabilities(student_logits, sampled_tokens, completion_mask)
    advantage = _reward_vector(rewards, log_probabilities, "rewards")
    if baseline is not None:
        advantage = advantage - _reward_vector(baseline, log_probabilities, "baseline")
    return -(advantage * log_probabilities).mean()


def reinforce_from_sample_log_probabilities(sample_log_probabilities: torch.Tensor,
                                             completion_mask: torch.Tensor,
                                             rewards: torch.Tensor, *,
                                             baseline: torch.Tensor | None = None) -> torch.Tensor:
    """Use differentiable log probabilities from the actual transformed policy.

    A native sampler with UTF-8 masks/temperature is NOT the raw-logit policy
    above. Its adapter must reproduce its exact law and supply the chosen
    token log probabilities here. The tensor source/provenance is a caller
    invariant; this function only validates and reduces the actual values.
    """
    values = _tensor(sample_log_probabilities, "sample log probabilities", dimensions=2)
    if (not values.is_floating_point() or not bool(torch.isfinite(values).all())
            or bool((values > 0).any())):
        raise ValueError("sample log probabilities must be finite nonpositive values from the actual policy")
    mask = _mask(completion_mask, values.shape, values.device, nonempty=True)
    sequence = values.masked_fill(~mask, 0.0).sum(dim=1)
    advantage = _reward_vector(rewards, sequence, "rewards")
    if baseline is not None:
        advantage = advantage - _reward_vector(baseline, sequence, "baseline")
    return -(advantage * sequence).mean()


def knowledge_seeding_loss(student_sampled: DistillationBatch,
                           sampled_tokens: torch.Tensor, rewards: torch.Tensor, *,
                           distillation_weight: float,
                           reward_baseline: torch.Tensor | None = None,
                           sample_log_probabilities: torch.Tensor | None = None) -> KnowledgeSeedingLoss:
    """Minimize the negative on-policy Knowledge Seeding objective, section 3.3.

    ``alpha * KL + (1-alpha) * negative_REINFORCE`` estimates the gradient
    of the paper's ``(1-alpha) E[reward] - alpha E[divergence]`` maximization.
    This uses on-policy completions; the preceding mixed GKD phase is exposed
    separately by ``gkd_loss``. Existing native-weight freezing is a caller
    transaction invariant, not something a tensor loss can establish.
    """
    alpha = _fraction(distillation_weight, "distillation weight")
    divergence = sequence_distillation_loss(student_sampled)
    if sample_log_probabilities is not None:
        tokens = _tensor(sampled_tokens, "sampled token IDs", dimensions=2)
        logits = student_sampled.student_logits
        if tokens.dtype != torch.long or tokens.shape != logits.shape[:2] or tokens.device != logits.device:
            raise ValueError("sampled token IDs must align with the exact student policy logits")
        valid = tokens.masked_select(student_sampled.completion_mask)
        if bool(((valid < 0) | (valid >= logits.shape[-1])).any()):
            raise ValueError("sampled completion token ID lies outside the policy vocabulary")
    policy = (on_policy_reinforce_loss(student_sampled.student_logits, sampled_tokens,
        student_sampled.completion_mask, rewards, baseline=reward_baseline)
        if sample_log_probabilities is None else reinforce_from_sample_log_probabilities(
            sample_log_probabilities, student_sampled.completion_mask, rewards, baseline=reward_baseline))
    return KnowledgeSeedingLoss(alpha * divergence + (1.0 - alpha) * policy,
        divergence, policy, rewards.detach().mean())


__all__ = ["DistillationBatch", "KnowledgeSeedingLoss", "tokenwise_forward_kl",
    "sequence_distillation_loss", "gkd_loss", "bounded_token_levenshtein",
    "lti_rewards", "on_policy_reinforce_loss", "reinforce_from_sample_log_probabilities", "knowledge_seeding_loss"]
