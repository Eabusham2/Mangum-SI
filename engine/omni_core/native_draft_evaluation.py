"""Own packed auxiliary drafting research; deliberately not a runtime toggle.

The shared native embedding/readout stay read-only. This bounded candidate
uses parallel local mixing and a predecessor-conditioned selector inspired by
DFlash2, not its foreign weights or complete diffusion backbone. Verification
uses real sequential prefix distributions because growable expert routing
makes one long forward's earlier logits an invalid general verifier.

The legacy q/p evaluator supports only static, no-noise, unmasked research
decoding. TargetOnlySeededSampler separately checks the unchanged native
sampler's exact CPU RNG/UTF-8 law; it does NOT attest target logits, fork a
decoder/cache/activity owner or authorize publication. Live actions, Ponder,
typed commits and cold resume remain on ordinary generate.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import threading

import torch
from torch import nn
from torch.nn import functional as F

from .modalities import PackedTernaryTable
from .model import PackedAdaptiveBitLinear, RMSNorm, SwiGLU
from .native_token_sampling import sample_native_token
from .utf8_text_boundary import Utf8TextBoundary


_BOUNDARY_FIELDS = ("remaining", "minimum", "maximum", "ended")
_BOUNDARY_METHODS = tuple((name, getattr(Utf8TextBoundary, name), getattr(Utf8TextBoundary, name).__code__)
    for name in ("allowed_token_ids", "accept"))


def _boundary_values(boundary):
    if (type(boundary) is not Utf8TextBoundary or set(boundary.__dict__) != set(_BOUNDARY_FIELDS)
            or boundary.byte_offset != 3 or boundary.eos_id != 2
            or any(getattr(getattr(boundary, name), "__func__", None) is not method or method.__code__ is not code
                for name, method, code in _BOUNDARY_METHODS)
            or type(boundary.remaining) is not int or not 0 <= boundary.remaining <= 3
            or type(boundary.minimum) is not int or type(boundary.maximum) is not int
            or not 0x80 <= boundary.minimum <= boundary.maximum <= 0xBF
            or type(boundary.ended) is not bool or boundary.ended and boundary.remaining):
        raise ValueError("seeded research supports only unchanged native UTF-8 boundaries")
    return tuple(getattr(boundary, name) for name in _BOUNDARY_FIELDS)


def _restore_boundary(boundary, values):
    for name, value in zip(_BOUNDARY_FIELDS, values): boundary.__dict__[name] = value


def _prefix_digest(prefix):
    """Data identity only, NEVER a decoder result/permit/source capability."""
    if (type(prefix) is not torch.Tensor or prefix.device.type != "cpu" or prefix.dtype != torch.long
            or prefix.ndim != 2 or prefix.shape[0] != 1 or prefix.shape[1] < 1
            or not prefix.is_contiguous() or prefix.stride(-1) != 1):
        raise ValueError("seeded research requires one original contiguous CPU token prefix")
    version = int(prefix._version)
    result = hashlib.sha256()
    result.update(memoryview(prefix.detach().view(torch.uint8).numpy()))
    if int(prefix._version) != version: raise ValueError("actual target prefix changed during its digest")
    return result


@dataclass(frozen=True)
class SeededTargetPick:
    token: torch.Tensor
    log_probability: float
    entropy: float
    accepted: bool
    correction: bool
    terminal: bool


class TargetOnlySeededSampler:
    """Research-only target-pick coupling, not a decoder/runtime controller.

    The exclusive caller supplies REAL target logits at each actual prefix,
    after its genuine forward/typed-commit boundary. This class cannot certify
    those logits or substitute an activity/cache snapshot. It calls the SAME
    native sampler once, never q/p acceptance or a proposal RNG. Serial use
    saves no target compute and is deliberately not a production speedup.

    Only regular CPU Torch generators and canonical built-in UTF-8 state are
    supported. Device-native/typed ownership needs a separately proved adapter.
    ``remaining_tokens=None`` preserves ordinary unbounded generation: native
    UTF-8 completion sees4 each draw, NOT a four-token output cap.
    """
    def __init__(self, prefix, generator, *, temperature=.7, top_k=0, noise=0.,
                 text_boundaries=None, remaining_tokens=None, stop_event=None, admit=None):
        if (type(generator) is not torch.Generator or generator.device.type != "cpu"
                or remaining_tokens is not None and (type(remaining_tokens) is not int or remaining_tokens < 1)
                or stop_event is not None and type(stop_event) is not threading.Event
                or text_boundaries is not None and (type(text_boundaries) is not list or len(text_boundaries) != 1)):
            raise ValueError("seeded research needs its exclusive CPU sampler/remaining frontier")
        initial = generator.get_state()
        self._original_boundaries = text_boundaries
        self._boundary_owners = () if text_boundaries is None else tuple(text_boundaries)
        self._entry_boundaries = tuple(_boundary_values(value) for value in self._boundary_owners)
        self._prefix = _prefix_digest(prefix)
        self._length = int(prefix.shape[1])
        self._owner, self._initial, self._thread = generator, initial, threading.get_ident()
        if admit is not None: admit(initial.numel() * initial.element_size() * 3 + 4096,
            "strict seeded target sampler research state")
        self._entry_prefix, self._entry_length = self._prefix.copy(), self._length
        self._private = torch.Generator(device="cpu"); self._private.set_state(initial)
        self._boundaries = None if text_boundaries is None else [Utf8TextBoundary()]
        if self._boundaries is not None: _restore_boundary(self._boundaries[0], self._entry_boundaries[0])
        self._remaining, self._stop = remaining_tokens, stop_event
        self._sampling = dict(temperature=float(temperature), top_k=int(top_k), noise=float(noise))
        self.steps = self.accepted = 0
        self.finished = self.closed = self.committed = self.aborted = False
        self._busy = False
        # Admission may invoke owner callbacks. Never adopt a changed
        # prefix, generator, or wire boundary as the entry to a private round.
        if stop_event is not None and stop_event.is_set(): raise DraftEvaluationInterrupted("seeded sampler stopped during admission")
        if admit is not None and (prefix.shape != (1, self._entry_length)
                or _prefix_digest(prefix).digest() != self._entry_prefix.digest()):
            raise ValueError("actual target prefix changed during seeded sampler admission")
        self._require_owner()

    def _require_owner(self):
        if threading.get_ident() != self._thread: raise RuntimeError("seeded sampler crossed its exclusive owner thread")
        if not torch.equal(self._owner.get_state(), self._initial):
            raise RuntimeError("original sampler owner advanced during private verification")
        if self._original_boundaries is not None:
            if (type(self._original_boundaries) is not list or len(self._original_boundaries) != 1
                    or self._original_boundaries[0] is not self._boundary_owners[0]
                    or tuple(_boundary_values(value) for value in self._boundary_owners) != self._entry_boundaries):
                raise RuntimeError("original UTF-8 owner advanced during private verification")

    @torch.no_grad()
    def sample(self, actual_prefix, logits, proposed_token):
        if threading.get_ident() != self._thread: raise RuntimeError("seeded sampler crossed its exclusive owner thread")
        if self._busy: raise RuntimeError("seeded sampler cannot reenter its active transaction")
        if self.closed or self.finished: raise RuntimeError("seeded target round has no unconsumed prefix")
        self._busy = True
        try:
            self._require_owner()
            if self._stop is not None and self._stop.is_set(): raise DraftEvaluationInterrupted("seeded sampler stopped")
            incoming = _prefix_digest(actual_prefix)
            if actual_prefix.shape != (1, self._length) or incoming.digest() != self._prefix.digest():
                raise ValueError("sampler readout is not at the expected actual target prefix")
            if (type(logits) is not torch.Tensor or logits.device.type != "cpu" or not logits.is_floating_point()
                    or logits.ndim != 2 or logits.shape[0] != 1 or not logits.shape[1]
                    or proposed_token is not None and (type(proposed_token) is not int or not 0 <= proposed_token < logits.shape[1])):
                raise ValueError("seeded target pick has another native vocabulary/row")
            remaining = 4 if self._remaining is None else self._remaining - self.steps
            if remaining < 1: raise ValueError("seeded sampler passed the actual remaining-token frontier")
            if self._stop is not None and self._stop.is_set(): raise DraftEvaluationInterrupted("seeded sampler stopped")
            token, likelihood, entropy = sample_native_token(logits, self._private,
                **self._sampling, text_boundaries=self._boundaries, remaining_tokens=remaining)
            token_id = int(token.item())
            if self._boundaries is not None: self._boundaries[0].accept(token_id)
            if self._stop is not None and self._stop.is_set(): raise DraftEvaluationInterrupted("seeded sampler stopped")
            self._prefix.update(memoryview(token.detach().contiguous().view(torch.uint8).numpy()))
            self._length += 1; self.steps += 1
            accepted = proposed_token is not None and token_id == proposed_token
            self.accepted += int(accepted)
            terminal = token_id == 2
            self.finished = (not accepted or terminal or self._remaining is not None and self.steps == self._remaining)
            return SeededTargetPick(token, likelihood, entropy, accepted,
                proposed_token is not None and not accepted, terminal)
        except BaseException:
            self._abort()
            raise
        finally:
            self._busy = False

    def commit(self):
        if threading.get_ident() != self._thread: raise RuntimeError("seeded sampler crossed its exclusive owner thread")
        if self._busy: raise RuntimeError("seeded sampler cannot reenter its active transaction")
        if self.closed or not self.steps: raise RuntimeError("seeded sampler has no completed private picks to commit")
        self._busy = True
        try:
            try:
                self._require_owner()
                if self._stop is not None and self._stop.is_set():
                    raise DraftEvaluationInterrupted("seeded sampler stopped before commit")
                final_rng = self._private.get_state()
                final_boundaries = () if self._boundaries is None else tuple(_boundary_values(value) for value in self._boundaries)
                # Snapshot materialization can itself run an observer. Do not
                # overwrite an original owner that advanced at that boundary.
                if self._stop is not None and self._stop.is_set():
                    raise DraftEvaluationInterrupted("seeded sampler stopped before commit")
                self._require_owner()
                if self._stop is not None and self._stop.is_set():
                    raise DraftEvaluationInterrupted("seeded sampler stopped before commit")
            except BaseException:
                self._abort(); raise
            try:
                self._owner.set_state(final_rng)
                for boundary, values in zip(self._boundary_owners, final_boundaries): _restore_boundary(boundary, values)
            except BaseException:
                self._owner.set_state(self._initial)
                for boundary, values in zip(self._boundary_owners, self._entry_boundaries): _restore_boundary(boundary, values)
                self._abort(); raise
            self.committed = self.closed = True
        finally:
            self._busy = False

    def abort(self):
        if threading.get_ident() != self._thread: raise RuntimeError("seeded sampler crossed its exclusive owner thread")
        if self._busy: raise RuntimeError("seeded sampler cannot reenter its active transaction")
        self._busy = True
        try:
            self._abort()
        finally:
            self._busy = False

    def _abort(self):
        if self.committed or self.closed: return
        self._private.set_state(self._initial)
        if self._boundaries is not None:
            for boundary, values in zip(self._boundaries, self._entry_boundaries): _restore_boundary(boundary, values)
        self._prefix, self._length = self._entry_prefix.copy(), self._entry_length
        self.steps = self.accepted = 0
        self.aborted = self.closed = True

    def __enter__(self): return self
    def __exit__(self, *_args):
        if not self.committed: self.abort()
    def __reduce_ex__(self, _protocol): raise TypeError("sampler ownership cannot be serialized")


class DraftEvaluationInterrupted(RuntimeError):
    pass


def sampling_distribution(logits, temperature, top_k=0):
    """The actual proposal/target law, including its own top-K support."""
    if (logits.ndim != 1 or not logits.is_floating_point() or not bool(torch.isfinite(logits).all())
            or not math.isfinite(temperature) or temperature < 0 or type(top_k) is not int or top_k < 0):
        raise ValueError('draft evaluation sampling inputs are invalid')
    if temperature == 0:
        return F.one_hot(logits.argmax(), logits.numel()).to(dtype=torch.float32)
    scores = logits.float() / temperature
    if 0 < top_k < scores.numel():
        selected, ids = scores.topk(top_k)
        return torch.zeros_like(scores).scatter(0, ids, selected.softmax(-1))
    return scores.softmax(-1)


def _probabilities(value):
    if (value.ndim != 1 or not value.is_floating_point() or not value.numel()
            or not bool(torch.isfinite(value).all()) or bool((value < 0).any())
            or not bool(torch.isfinite(value.sum())) or not bool(value.sum() > 0)):
        raise ValueError('speculative probabilities are invalid')
    return value / value.sum()


def acceptance_and_residual(target, proposal):
    """Leviathan et al. exact acceptance mass and positive residual law.

    Float activities retain ordinary numerical precision; no epsilon changes
    the law and no unmodified-target fallback disguises a zero residual.
    """
    if target.shape != proposal.shape or target.device != proposal.device:
        raise ValueError('proposal and target vocabularies/devices differ')
    p, q = _probabilities(target), _probabilities(proposal)
    overlap = torch.minimum(p, q)
    residual = (p - q).clamp_min(0)
    total = residual.sum()
    return p, q, overlap, None if not bool(total > 0) else residual / total


def verify_proposal(token, target, proposal, generator):
    p, q, _overlap, residual = acceptance_and_residual(target, proposal)
    if type(token) is not int or not 0 <= token < p.numel() or not bool(q[token] > 0):
        raise ValueError('proposed token has no probability under its actual proposal')
    accepted = bool(torch.rand((), generator=generator, device=p.device) * q[token] < p[token])
    if accepted:
        return token, True
    if residual is None:
        raise RuntimeError('a rejection with identical probability laws is impossible')
    return int(torch.multinomial(residual, 1, generator=generator)), False


class NativeDraftRegion(nn.Module):
    """Small packed adapter, sharing the brain's vocabulary and readout.

    No target is registered as a child or held as an alternate model. Every
    learned projection/table here has authoritative signs/integer strengths.
    Token representations enter only as transient shared-embedding activity.
    """
    def __init__(self, dimensions, block_size=4, selector_rank=4, candidate_count=16):
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (dimensions, block_size, selector_rank, candidate_count)):
            raise ValueError('native draft geometry must be positive integers')
        self.dimensions, self.block_size = dimensions, block_size
        self.candidate_count = candidate_count
        self.norm = RMSNorm(dimensions)
        self.context = PackedAdaptiveBitLinear(dimensions, dimensions, bias=False)
        self.positions = PackedTernaryTable(block_size, dimensions, scale=1 / math.sqrt(dimensions))
        self.local_kernels = PackedAdaptiveBitLinear(dimensions, 2, bias=False)
        self.local_base = PackedTernaryTable(2, dimensions, scale=.25)
        self.mix = SwiGLU(dimensions, dimensions * 2)
        self.predecessor = PackedAdaptiveBitLinear(dimensions, selector_rank, bias=False)
        self.successor = PackedAdaptiveBitLinear(dimensions, selector_rank, bias=False)
        self.gate = PackedAdaptiveBitLinear(dimensions, selector_rank, bias=False)

    def scratch_bytes(self, vocabulary, count):
        candidates = min(vocabulary, self.candidate_count)
        return count * (vocabulary * 16 + self.dimensions * (candidates * 16 + 96)) + 131072

    def _features(self, target, hidden, anchor, count):
        if (count < 1 or count > self.block_size or hidden.shape != (1, self.dimensions)
                or anchor.shape != (1,) or hidden.device != anchor.device
                or target.training or target.embedding.training or target.language_head.training
                or target.config.d_model != self.dimensions):
            raise ValueError('native draft requires matching read-only target activity')
        with torch.no_grad():
            anchored = target.embedding(anchor).detach()
        positions = torch.arange(count, device=hidden.device)
        initial = self.context(hidden.detach())[:, None] + self.positions(positions)[None]
        previous = torch.cat((anchored[:, None], initial[:, :-1]), dim=1)
        kernels = self.local_kernels(initial).tanh()
        base = self.local_base(torch.arange(2, device=hidden.device))
        local = initial * (base[0] + kernels[..., :1]) + previous * (base[1] + kernels[..., 1:])
        mixed = initial + self.mix(self.norm(local))
        # Eval target projections pass activity gradients but never learn.
        unary = target.language_head(self.norm(mixed))
        return mixed, unary

    def _scores(self, target, hidden, unary, candidates, predecessor):
        with torch.no_grad():
            before = target.embedding(predecessor).detach()
            successors = target.embedding(candidates).detach()
        edge = self.predecessor(before) * self.gate(hidden)
        return unary + (self.successor(successors) * edge[:, None]).sum(-1)

    @torch.no_grad()
    def propose(self, target, hidden, anchor, count, generator, temperature=.7):
        mixed, logits = self._features(target, hidden, anchor, count)
        unary, candidates = logits.topk(min(self.candidate_count, logits.shape[-1]), dim=-1)
        previous, tokens, probabilities = anchor, [], []
        for position in range(count):
            scores = self._scores(target, mixed[:, position], unary[:, position], candidates[:, position], previous)
            law = sampling_distribution(scores[0], temperature)
            index = torch.multinomial(law, 1, generator=generator)
            previous = candidates[:, position].gather(-1, index.reshape(1, 1)).reshape(1)
            tokens.append(previous[0])
            probabilities.append(torch.zeros(logits.shape[-1], dtype=law.dtype, device=law.device)
                .scatter(0, candidates[0, position], law))
        return torch.stack(tokens), torch.stack(probabilities)

    def teacher_loss(self, target, hidden, anchor, tokens):
        """Own-target unary/path imitation only; no reward/preference loop.

        Inclusion of a missing teacher candidate is training-only. Actual
        proposals never insert a verifier token into the candidate support.
        """
        count = tokens.numel()
        mixed, logits = self._features(target, hidden, anchor, count)
        unary, candidates = logits.topk(min(self.candidate_count, logits.shape[-1]), dim=-1)
        losses, previous = [F.cross_entropy(logits[0], tokens)], anchor
        for position in range(count):
            ids = candidates[:, position].clone()
            scores = unary[:, position].clone()
            match = ids[0].eq(tokens[position])
            if not bool(match.any()):
                ids[0, -1] = tokens[position]
                scores[0, -1] = logits[0, position, tokens[position]]
                label = ids.shape[-1] - 1
            else:
                label = int(torch.nonzero(match, as_tuple=False)[0, 0])
            corrected = self._scores(target, mixed[:, position], scores, ids, previous)
            losses.append(F.cross_entropy(corrected, torch.tensor([label], device=tokens.device)))
            previous = tokens[position:position + 1]
        return torch.stack(losses).mean()


@contextmanager
def private_target_metadata(target):
    fields = ('last_generation_cache_mode', 'last_generation_stop_reason',
              'last_generation_tool_observations', 'last_generation_neural_state')
    absent = object()
    originals = [(module, {field: getattr(module, field, absent) for field in fields}) for module in target.modules()]
    try:
        yield
    finally:
        for module, values in originals:
            for field, value in values.items():
                if value is absent:
                    if hasattr(module, field):
                        delattr(module, field)
                else:
                    setattr(module, field, value)


@dataclass
class DraftRound:
    tokens: torch.Tensor
    proposed: int
    accepted: int
    target_calls: int
    terminal: bool


@torch.no_grad()
def evaluate_round(target, auxiliary, prefix, remaining, *, draft_generator, verifier_generator,
                   temperature=.7, top_k=0, memory_bias=None, stop_check=None, admit=None):
    """One private atomic research round; no published callbacks/effects.

    This deliberately does not reuse a live decoder cache. On interruption,
    both RNGs roll back and every private cache closes. A future production
    hook needs a separately versioned verifier frontier/cursor before enabling.
    """
    if (any(module.training for module in target.modules()) or auxiliary.training or prefix.ndim != 2 or prefix.shape[0] != 1
            or prefix.shape[1] < 1 or type(remaining) is not int or remaining < 1
            or prefix.shape[1] + min(auxiliary.block_size + 1, remaining) > target.config.max_seq_len):
        raise ValueError('draft evaluation needs an admitted static eval frontier')
    draft_state, verifier_state = draft_generator.get_state(), verifier_generator.get_state()
    cache = None
    def boundary():
        if stop_check is not None and stop_check():
            raise DraftEvaluationInterrupted('native draft research stopped at a private boundary')
    try:
        boundary()
        if admit is not None:
            admit(auxiliary.scratch_bytes(target.config.vocab_size, min(auxiliary.block_size, remaining)),
                'native auxiliary drafting research')
        with private_target_metadata(target):
            logits, cache = target._generation_step(prefix, memory_bias, None)
            calls = 1
            hidden = target.last_generation_neural_state
            count = min(auxiliary.block_size, remaining)
            boundary()
            proposals, laws = auxiliary.propose(target, hidden, prefix[:, -1], count,
                draft_generator, temperature)
            output, accepted = [], 0
            for position in range(count):
                boundary()
                token, keep = verify_proposal(int(proposals[position]),
                    sampling_distribution(logits[0], temperature, top_k), laws[position], verifier_generator)
                output.append(token)
                accepted += int(keep)
                if token == 2 or not keep or len(output) == remaining:
                    boundary()
                    return DraftRound(torch.tensor(output, device=prefix.device, dtype=prefix.dtype), count,
                        accepted, calls, token == 2)
                current = torch.cat((prefix, torch.tensor([output], device=prefix.device, dtype=prefix.dtype)), dim=1)
                logits, cache = target._generation_step(current, memory_bias, cache)
                calls += 1
            boundary()
            bonus = int(torch.multinomial(sampling_distribution(logits[0], temperature, top_k), 1,
                generator=verifier_generator))
            output.append(bonus)
            return DraftRound(torch.tensor(output, device=prefix.device, dtype=prefix.dtype), count,
                accepted, calls, bonus == 2)
    except BaseException:
        draft_generator.set_state(draft_state)
        verifier_generator.set_state(verifier_state)
        raise
    finally:
        if cache is not None:
            cache.close()
