"""Explicit direct-core Sleep-objective adaptation, integrated with native RSI.

The runtime entry below is called ONLY inside an existing isolated evolution
candidate. It is not a background mode and does not construct an alternative
deployed model. Explicitly temporary native FFN contacts learn the selected
sources. An immutable same-brain teacher transfers their knowledge into the
candidate's durable native contacts before the sender is reset for reuse.
Established original FFN/bridge contacts and permanent slot zero never reset;
ordinary native plasticity stays intact. Positive dream trials refine the core.

Objectives: https://arxiv.org/pdf/2606.03979v2, sections 3.3--3.4. Direct core
writes supplement the paper's expansion/frozen-backbone placement.
This is not a claim of its original architecture or non-interference property.
Numerical choices not published by the paper are named
in the returned recipe, not attributed to its authors. Final promotion and
rollback remain the existing independent evolution evaluator's responsibility.
"""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import uuid

import torch
from torch.nn import functional as F

from .nap_objectives import DistillationBatch, lti_rewards, tokenwise_forward_kl
from .nap_sampling import (NapPolicyReplay, NapSample, _private_read, policy_source_identity,
    require_sample_source, sample_digest, sample_same_brain, semantic_equivalence)
from .nap_gradients import nap_gradient_step
from .nap_selection import select_nap_dreams
from .nap_snapshot import nap_private_clone
from .nap_development import load_nap_development, iter_nap_development_texts, register_nap_development, _protected
from .nap_core_targets import (select_nap_core_targets, resolve_nap_core_targets,
    require_nap_core_targets, build_nap_parameter_groups, validate_nap_update_intervals)
from .nap_timescales import NapObservationClock
from .unlearning_fence import require_brain_source_fence, reject_source, source_blocked
from .unlearning_replay import literal_span_matcher


METHOD = "google-sleep-v2"


@dataclass(frozen=True)
class NapRecipe:
    """Finite explicit-operation recipe; never ordinary response-token caps."""
    teacher_steps: int = 1
    update_intervals: tuple[int, ...] = (1, 4, 20)
    consolidation_steps: int = 100
    teacher_samples: int = 5
    dream_candidates: int = 5
    dream_greedy: int = 3
    dream_random: int = 1
    inner_steps: int = 1
    generator_steps: int = 1
    distillation_weight: float = .5
    semantic_weight: float = .5
    edit_distance_threshold: int = 32
    rollout_tokens: int = 128
    judge_tokens: int = 8
    temperature: float = 1.

    def validate(self):
        validate_nap_update_intervals(self.update_intervals)
        for name in ("teacher_steps", "consolidation_steps", "teacher_samples", "dream_candidates", "inner_steps",
                     "generator_steps", "rollout_tokens", "judge_tokens"):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= (1 << 53) - 1:
                raise ValueError("Nap recipe needs a positive " + name)
        if self.consolidation_steps % self.update_intervals[-1]:
            raise ValueError("Nap integration observations must end on every declared parameter cadence boundary before dreaming")
        if (type(self.dream_greedy) is not int or type(self.dream_random) is not int
                or self.dream_greedy < 1 or self.dream_random < 0
                or self.dream_greedy + self.dream_random > self.dream_candidates):
            raise ValueError("Nap dream selection counts exceed the actual generated candidates")
        for name in ("distillation_weight", "semantic_weight"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Nap objective coefficient is invalid: " + name)
        if type(self.edit_distance_threshold) is not int or self.edit_distance_threshold < 0:
            raise ValueError("Nap imitation threshold must be a nonnegative integer")
        if type(self.temperature) not in (int, float) or not 0 < self.temperature <= 2:
            raise ValueError("Nap sampling temperature must be finite and positive")
        return self

    def evidence(self):
        return {**asdict(self), "method": METHOD, "gkdStudentFraction": 1.,
            "divergence": "forward-KL", "divergenceReduction": "completion-token-sum/sequence-mean",
            "imitation": "binary-frozen-judge+thresholded-normalized-token-Levenshtein",
            "selection": "GREATS-greedy-Hessian-identity+random-diversity",
            "dreaming": "ReSTEM-with-independent-existing-core-native-trials",
            "placement": "existing-regional-FFN-temporary-native-experts", "paperArchitectureReproduced": False,
            "timescaleScope": "nap-only", "gradientReduction": "sum-within-native-update-window",
            "integrationChoices": ["source-adapted-temporary-same-brain-teacher", "frozen-same-brain-semantic-judge",
                "durable-existing-native-core-and-base-slot-transfer", "existing-overlapping-routing", "native-FFN-low-rank-temporary-capacity",
                "invocation-time-context-gradient-accumulation-not-periodic-wake-stream",
                "existing-regional-FFN-depth-bands", "explicit-final-partial-window-flush", "transfer-then-recycle-only-issued-temporary-slots",
                "interpolation-coefficients-and-edit-threshold", "finite-rollout/selection/inner-step-counts"],
            "authorHyperparametersFullySpecified": False}


def _check(cancelled):
    if cancelled is not None and cancelled(): raise InterruptedError("Nap stopped before its next native effect")


def _sha(text):
    digest = hashlib.sha256()
    for start in range(0, len(text), 65536): digest.update(text[start:start + 65536].encode("utf-8"))
    return digest.hexdigest()


def _json_sha(value):
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).iterencode(value):
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def _utf8_count(text):
    return sum(len(text[start:start + 65536].encode("utf-8")) for start in range(0, len(text), 65536))


def _training_window(brain):
    return min(brain.config.max_seq_len, int(getattr(brain, "_runtime_training_max_seq_len", brain.config.max_seq_len)))


def validate_request(*, nap, nap_development=None, architecture_change=None, weight_patch=None, latent_replay=False):
    if type(nap) is not bool: raise ValueError("nap must be boolean")
    if nap_development is not None and not nap:
        raise ValueError("Nap development selection requires an explicit Nap operation")
    if nap and (architecture_change is not None or weight_patch is not None or latent_replay):
        raise ValueError("Nap cannot silently combine another architecture change, direct weight patch or legacy replay")


def _nap_attention_rows(brain, ledger, epoch, cancelled, *, maximum_extent=None):
    """Stock attention/learning filter, over the caller's authenticated ledger."""
    before = (1 << 63) - 1
    while True:
        _check(cancelled)
        # Inspect a scalar extent before admitting one decoded row. The
        # ledger validates the actual payload hash and learning exclusions.
        row = ledger.connection.execute(
            "SELECT e.sequence,e.entry_key,length(CAST(e.payload_json AS BLOB)) FROM entries e "
            "LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key "
            "WHERE e.sequence<? AND e.kind='message' AND e.attention_epoch=? "
            "AND COALESCE(r.suppressed,0)=0 AND NOT EXISTS(SELECT 1 FROM unlearning_learning_exclusions x "
            "WHERE x.entry_key=e.entry_key) ORDER BY e.sequence DESC LIMIT 1", (before, epoch)).fetchone()
        if row is None:
            return
        before, key, extent = row
        if (type(extent) is not int or extent < 0 or not str(key).startswith("message:")
                or maximum_extent is not None and extent > maximum_extent):
            raise ValueError("Nap conversation source lost its exact retained extent")
        identifier = str(key)[len("message:"):]
        with brain.resource_policy.reserve_ram(65536 + extent * 16, "Nap admitted single conversation source"):
            current = ledger.payload_by_id("message", identifier, learning=True)
            if current is not None and current.get("role") == "human":
                yield key, identifier, current


def prepare_nap(brain, *, texts=(), source_ids=(), development=None, cancelled=None):
    """Resolve real accepted sources and independent registered data first.

    Default contexts come from learning-eligible HUMAN messages in the current
    attention epoch, not raw history caches or replay excluded by unlearning.
    All retained source text is admitted under actual RCC; no fixed text cap.
    """
    allows = literal_span_matcher(brain, require_brain_source_fence(brain), cancelled=cancelled)
    sources, leases, seen = [], [], set()
    def add(text, *, logical_ids=(), turn_ids=(), required=False):
        if type(text) is not str or not text.strip() or "\0" in text:
            if required: raise ValueError("explicit Nap material must contain retained, nonempty, NUL-free literal text")
            return
        digest = _sha(text)
        if (source_blocked(brain, logical_ids=logical_ids, hashes=(digest,), turn_ids=turn_ids)
                or allows is not None and not allows(text)):
            if required: raise ValueError("Nap selected material is excluded by an active forgetting request")
            return
        if digest in seen: return
        lease = brain.resource_policy.reserve_ram(65536 + _utf8_count(text) * 16,
            "Nap exact retained context and tokenization")
        leases.append(lease); seen.add(digest); sources.append(text)
    try:
        for text in texts or (): _check(cancelled); add(text, required=True)
        selected = set(source_ids or ())
        for source in brain.training_sources:
            if isinstance(source, dict) and source.get("id") in selected:
                add(source.get("raw_text"), logical_ids=(str(source["id"]),), required=True)
                selected.remove(source["id"])
        if selected: raise ValueError("Nap selected learning source is unavailable: " + ", ".join(sorted(selected)))
        if not sources:
            with closing(_nap_attention_rows(brain, brain.conversation, brain._attention_epoch(), cancelled)) as rows:
                for key, _identifier, current in rows:
                    add(current.get("content"), logical_ids=(str(key),), turn_ids=(str(current.get("turn_id", "")),))
            sources.reverse()
        with _protected(brain.engine_path, brain.resource_policy, cancelled) as (benchmark, protected):
            if protected & seen: raise ValueError("Nap learning contexts overlap protected final evaluation data")
        if development is not None:
            register_nap_development(brain, development, excluded_text_sha256=seen, cancelled=cancelled)
        dev = load_nap_development(brain.engine_path, policy=brain.resource_policy, brain=brain,
            excluded_text_sha256=seen, cancelled=cancelled)
        if dev["holdoutBenchmarkSha256"] != benchmark:
            raise ValueError("Nap development data belongs to another final evaluation boundary")
        return {"texts": tuple(sources), "textSha256": frozenset(seen), "development": dev,
            "holdoutBenchmarkSha256": benchmark, "leases": leases,
            "inputTokens": sum(_utf8_count(text) for text in sources)}
    except BaseException:
        for lease in reversed(leases): lease.release()
        raise


def close_prepared_nap(prepared):
    leases = prepared["leases"]
    while leases: leases[-1].release(); leases.pop()


def _leaves(brain):
    from .model import OmniDecoder
    from .connected_regions import ConnectedOmniDecoder
    result, seen = [], set()
    def visit(decoder, path):
        if id(decoder) in seen: raise ValueError("Nap decoder ownership is cyclic or duplicated")
        seen.add(id(decoder))
        if type(decoder) is ConnectedOmniDecoder:
            for index, region in enumerate(decoder.regions): visit(region.decoder, path + ".regions." + str(index) + ".decoder")
        elif type(decoder) is OmniDecoder: result.append((path, decoder))
        else: raise ValueError("Nap requires an actual supported same-brain native decoder")
    visit(brain.decoder, "decoder")
    return tuple(result)


def _projections(cohort): return tuple(projection for _path, projection in cohort)


def _resolve_cohort(brain, cohort):
    return resolve_nap_core_targets(brain, tuple(path for path, _projection in cohort))


def _nap_clock(brain, targets, groups, **kwargs):
    from .mini_native_linear import MiniNativeLinear
    from .mini_paged_owner import MiniPagedProjection
    from .mini_paged_vector import MiniPagedVector
    if any(type(projection) in (MiniNativeLinear, MiniPagedProjection, MiniPagedVector) for _path, projection in targets):
        from .mini_nap_recycling import mini_nap_clock
        return mini_nap_clock(brain, targets, groups, **kwargs)
    return NapObservationClock(brain, targets, groups, **kwargs)


def _prefix(brain, tokens):
    if len(tokens) < 1 or len(tokens) > brain.config.max_seq_len:
        raise ValueError("Nap actual causal prefix exceeds selected context; it was not truncated")
    if isinstance(tokens, torch.Tensor):
        if tokens.dtype != torch.long or tokens.ndim != 1: raise ValueError("Nap prefix must retain exact one-dimensional token IDs")
        ids = tokens.unsqueeze(0).to(brain.device)
    else:
        ids = torch.tensor([tokens], dtype=torch.long, device=brain.device)
    output = brain.decoder(ids)
    logits = output["logits"][0, -1]
    # Actual Basic native branches must receive real zero adjoints even when
    # only the language head contributes to this objective.
    zero = logits.new_zeros(())
    for key in ("action_logits", "workspace"):
        value = output.get(key)
        if value is not None:
            zero = zero + (value.reshape(-1)[0] if value.numel() else value.sum()) * 0.0
    return logits, zero


def _text_terms(brain, texts, *, scale=1., cancelled=None, source_owner=None):
    count = len(texts)
    if not count: raise ValueError("Nap has no real source targets")
    for text in texts:
        # A private native readout can use the unchanged application's sole
        # source fence without copying or borrowing its conversation ledger.
        reject_source(brain if source_owner is None else source_owner, hashes=(_sha(text),))
        denominator = (_utf8_count(text) + 1) * count
        width = _training_window(brain)
        with brain.resource_policy.reserve_ram(65536 + width * 80, "Nap bounded causal source window"):
            for window in brain.tokenizer.window_tensors(text, brain.device, max_length=width, add_bos=True, add_eos=True):
                ids = window[0]
                for index in range(1, len(ids)):
                    _check(cancelled)
                    # Existing tokenizer windows overlap by one token and
                    # exhaust every original byte/EOS target exactly once.
                    logits, zero = _prefix(brain, ids[:index])
                    yield float(scale) * F.cross_entropy(logits[None], ids[index:index + 1].to(logits.device)) / denominator + zero


def _sample_terms(brain, samples, *, cancelled=None):
    for sample in samples:
        for index, token in enumerate(sample.completion_tokens):
            _check(cancelled)
            logits, zero = _prefix(brain, (*sample.prompt_tokens, *sample.completion_tokens[:index]))
            yield F.cross_entropy(logits[None], torch.tensor([token], device=logits.device)) / (
                len(samples) * len(sample.completion_tokens)) + zero


def _prompt(brain, texts, rng, budget):
    text = texts[rng.randrange(len(texts))]
    available = _training_window(brain) - budget
    if available < 2: raise ValueError("Nap rollout cannot fit its selected context")
    selected, count = None, 0
    with brain.resource_policy.reserve_ram(65536 + available * 80, "Nap bounded source-window sampling"):
        for ids in brain.tokenizer.windows(text, max_length=available, add_bos=True, add_eos=False):
            count += 1
            if rng.randrange(count) == 0: selected = tuple(ids)
    if selected is None: raise ValueError("Nap sampling source has no actual tokens")
    return selected


def _sample(brain, texts, recipe, rng, *, dream=False, cancelled=None):
    budget = min(recipe.rollout_tokens, max(1, _training_window(brain) // 4))
    participants = []
    if dream:
        from .mini_nap_recycling import mini_nap_available_indices
        for _path, decoder in _leaves(brain):
            # Recycled Mini slots remain allocated but are not live routes;
            # they must not create an extra-expert scope with zero draws.
            if decoder.experts and mini_nap_available_indices(decoder): participants.append(decoder)
    return sample_same_brain(brain, _prompt(brain, texts, rng, budget), max_new_tokens=budget,
        seed=rng.randrange(1 << 63), temperature=recipe.temperature, cancelled=cancelled,
        dream_participants=tuple(participants), draw_expert_index=rng.randrange if participants else None)


@contextmanager
def _teacher_logits(teacher, sample, cancelled):
    amount = 65536 + len(sample.completion_tokens) * teacher.config.vocab_size * 8
    with teacher.resource_policy.reserve_ram(amount, "Nap frozen teacher token distributions"):
        with _private_read(teacher):
            rows = []
            for index in range(len(sample.completion_tokens)):
                _check(cancelled)
                logits, _zero = _prefix(teacher, (*sample.prompt_tokens, *sample.completion_tokens[:index]))
                rows.append(logits.detach().cpu().clone())
        # Teacher's no_grad/activity frame MUST end before student backward;
        # only its admitted detached distributions remain owned across yield.
        yield tuple(rows)


def _consolidate(student, teacher, cohort, texts, recipe, rng, rate, cancelled, progress, practice,
                 *, clock, teacher_source_sha256):
    references = tuple(_sample(teacher, texts, recipe, rng, cancelled=cancelled) for _ in range(recipe.teacher_samples))
    for reference in references: practice.admit(reference)
    observations, rewards, samples_seen, sample_sources, sample_policies = [], [], 0, [], []
    first_observation = clock.observations + 1
    for step in range(recipe.consolidation_steps):
        _check(cancelled)
        reference = references[rng.randrange(len(references))]
        require_sample_source(teacher, reference)
        prefix_count = rng.randrange(len(reference.completion_tokens))
        prefix = (*reference.prompt_tokens, *reference.completion_tokens[:prefix_count])
        budget = min(recipe.rollout_tokens, student.config.max_seq_len - len(prefix))
        sample = sample_same_brain(student, prefix, max_new_tokens=budget, seed=rng.randrange(1 << 63),
            temperature=recipe.temperature, cancelled=cancelled)
        practice.admit(sample)
        expected = reference.completion_tokens[prefix_count:]
        semantic = semantic_equivalence(teacher, teacher.tokenizer.decode(expected), sample.text,
            seed=rng.randrange(1 << 63), max_new_tokens=recipe.judge_tokens, cancelled=cancelled)
        reward = lti_rewards(torch.tensor([expected], dtype=torch.long), torch.tensor([sample.completion_tokens], dtype=torch.long),
            reference_mask=torch.ones((1, len(expected)), dtype=torch.bool),
            sampled_mask=torch.ones((1, len(sample.completion_tokens)), dtype=torch.bool),
            semantic_rewards=torch.tensor([semantic], dtype=torch.float32), semantic_weight=recipe.semantic_weight,
            edit_distance_threshold=recipe.edit_distance_threshold)
        require_sample_source(student, sample)  # Every step samples AFTER all earlier updates.
        with student.resource_policy.reserve_ram(65536 + len(sample.completion_tokens) * student.config.vocab_size,
                "Nap exact native sampling-support replay"), _teacher_logits(teacher, sample, cancelled) as teacher_rows:
            replay = NapPolicyReplay(sample, student.config.vocab_size)
            def terms():
                for index in range(len(sample.completion_tokens)):
                    _check(cancelled)
                    logits, zero = _prefix(student, (*sample.prompt_tokens, *sample.completion_tokens[:index]))
                    target = teacher_rows[index].to(logits.device)
                    divergence = tokenwise_forward_kl(DistillationBatch(target.reshape(1, 1, -1),
                        logits.reshape(1, 1, -1), torch.ones((1, 1), dtype=torch.bool, device=logits.device))).sum()
                    policy_loss = -reward[0].detach().to(logits.device) * replay.log_probability(logits, index)
                    yield recipe.distillation_weight * divergence + (1 - recipe.distillation_weight) * policy_loss + zero
            measured = clock.observe(terms, phase="integration", source_sha256=sample_digest(sample),
                teacher_source_sha256=teacher_source_sha256, expected_policy_source_sha256=sample.policy_source_sha256)
        observations.append(measured); rewards.append(float(reward[0])); samples_seen += len(sample.completion_tokens)
        sample_sources.append(sample_digest(sample)); sample_policies.append(sample.policy_source_sha256)
        if progress is not None: progress((step + 1) / recipe.consolidation_steps, "Nap: integrating learned knowledge")
    return {"completed": True, "steps": len(observations), "clockId": clock.clock_id,
        "firstObservation": first_observation, "lastObservation": clock.observations,
        "sampleSources": sample_sources, "samplePolicySources": sample_policies, "teacherSamples": len(references),
        "onPolicyRollouts": len(observations), "sampledTokens": samples_seen, "semanticJudgments": len(rewards),
        "meanImitationReward": sum(rewards) / len(rewards),
        "meanGradientSurrogate": sum(item["loss"] for item in observations) / len(observations),
        "existingCoreParametersUpdated": any(commit["nativeUpdate"]["changed"] for commit in clock.commits),
        "teacherFrozen": True, "samplePolicyRecheckedBeforeEachStep": True}


class _DevelopmentTexts:
    """Replayable validated iterator; no all-corpus materialization past leases."""
    def __init__(self, brain, prepared, practice_hashes, cancelled):
        self.brain, self.cancelled = brain, cancelled
        # A teacher/trial/candidate uses its OWN copied, hash-identical files,
        # not the source parent's paths or another brain's source fence.
        self.manifest = {**prepared["development"], "root": str(Path(brain.engine_path).resolve())}
        self.excluded = set(prepared["textSha256"]) | set(practice_hashes)
    def __len__(self): return int(self.manifest["examples"])
    def __iter__(self):
        return iter_nap_development_texts(self.manifest, self.brain.resource_policy,
            excluded_text_sha256=self.excluded, brain=self.brain, cancelled=self.cancelled)
    def for_brain(self, brain):
        return self if brain is self.brain else _DevelopmentTexts(brain,
            {"development": self.manifest, "textSha256": self.excluded}, (), self.cancelled)


def _dev_texts(brain, prepared, practice_hashes, cancelled):
    return _DevelopmentTexts(brain, prepared, practice_hashes, cancelled)


class _PracticeFence:
    """RCC-owned exact source separation, checked BEFORE every practice write."""
    def __init__(self, brain, prepared, owned, cancelled):
        self.brain, self.owned, self.cancelled, self.seen = brain, owned, cancelled, set()
        benchmark, self.protected = owned.enter_context(_protected(brain.engine_path, brain.resource_policy, cancelled))
        if benchmark != prepared["holdoutBenchmarkSha256"]:
            raise ValueError("Nap final evaluation data changed before practice")
        owned.enter_context(brain.resource_policy.reserve_ram(65536 + prepared["development"]["examples"] * 192,
            "Nap exact development source-fence identities"))
        self.development = set()
        for text in _dev_texts(brain, prepared, (), cancelled): self.development.add(_sha(text))

    def admit(self, sample):
        _check(self.cancelled)
        digest = _sha(sample.text)
        reject_source(self.brain, hashes=(digest,))
        allows = literal_span_matcher(self.brain, require_brain_source_fence(self.brain), cancelled=self.cancelled)
        if allows is not None and not allows(sample.text):
            raise ValueError("Nap generated material is excluded by an active forgetting request")
        if digest in self.protected or digest in self.development:
            raise ValueError("Nap generated practice overlaps protected development or final evaluation data")
        if digest not in self.seen:
            self.owned.enter_context(self.brain.resource_policy.reserve_ram(256, "Nap retained generated-source identity"))
            self.seen.add(digest)


def _development_loss(brain, texts, cancelled, *, source_owner=None):
    if type(texts) is _DevelopmentTexts: texts = texts.for_brain(brain)
    with _private_read(brain):
        result = sum(float(term.detach().item()) for term in _text_terms(brain, texts,
            cancelled=cancelled, source_owner=source_owner))
    if not math.isfinite(result): raise ValueError("Nap development task evaluation is nonfinite")
    return result


def _dream(student, directory, cohort, texts, prepared, recipe, rng, rate, cancelled, progress, practice,
           *, clock, clocks, groups):
    samples = tuple(_sample(student, texts, recipe, rng, dream=True, cancelled=cancelled)
                    for _ in range(recipe.dream_candidates))
    routed = [sample.routing is not None for sample in samples]
    if any(routed) and not all(routed):
        raise ValueError("Nap dreaming changed its actual existing routing topology between draws")
    extra_draws = sum(sample.routing["expertDraws"] for sample in samples if sample.routing is not None)
    if all(routed) and extra_draws < len(samples):
        raise ValueError("Nap dreaming omitted its actual existing extra-expert activation")
    for sample in samples: practice.admit(sample)
    development = _dev_texts(student, prepared, practice.seen, cancelled)
    projections = _projections(cohort)
    with ExitStack() as owned:
        dev_gradient = owned.enter_context(nap_gradient_step(student, projections,
            lambda: _text_terms(student, development, cancelled=cancelled), apply=False,
            learning_rate=rate, cancelled=cancelled))
        gradients = [owned.enter_context(nap_gradient_step(student, projections,
            lambda sample=sample: _sample_terms(student, (sample,), cancelled=cancelled), apply=False,
            learning_rate=rate, cancelled=cancelled)) for sample in samples]
        alignment = [item.dot(dev_gradient) for item in gradients]
        selection = select_nap_dreams(alignment, lambda index: (gradients[index].dot(other) for other in gradients),
            learning_rate=rate, top_k=recipe.dream_greedy, random_count=recipe.dream_random,
            rng=rng.randrange, cancelled=cancelled)
    baseline = _development_loss(student, development, cancelled)
    accepted, outcomes = [], []
    for ordinal, index in enumerate(selection.selected_indices):
        _check(cancelled)
        destination = Path(directory) / "nap" / "private" / ("dream-" + uuid.uuid4().hex)
        with nap_private_clone(student, destination, role="dream-trial", cancelled=cancelled) as trial:
            actual = _resolve_cohort(trial, cohort)
            with _nap_clock(trial, actual, groups, clock_id="trial:" + str(index), role="trial",
                    learning_rate=rate, cancelled=cancelled) as trial_clock:
                for _ in range(recipe.inner_steps):
                    trial_clock.observe(lambda: _sample_terms(trial, (samples[index],), cancelled=cancelled),
                        phase="dream-trial", source_sha256=sample_digest(samples[index]))
                trial_report = trial_clock.finish()
                clocks.append(trial_report)
            measured = _development_loss(trial, development, cancelled)
            reward = int(measured < baseline)
            outcomes.append({"sampleIndex": index, "sampleSha256": sample_digest(samples[index]), "baselineLoss": baseline,
                "trialLoss": measured, "reward": reward, "steps": trial_report["observations"], "clockId": trial_report["clockId"]})
            if reward: accepted.append(samples[index])
        if progress is not None: progress((ordinal + 1) / len(selection.selected_indices), "Nap: evaluating dream usefulness")
    updates = 0; first_generator = clock.observations + 1
    if accepted:
        for _ in range(recipe.generator_steps):
            clock.observe(lambda: _sample_terms(student, tuple(accepted), cancelled=cancelled), phase="dream-sft",
                source_sha256=_json_sha([sample_digest(sample) for sample in accepted]))
            updates += 1
    return {"completed": True, "generated": len(samples), "selected": len(selection.selected_indices),
        "greedySelected": len(selection.greedy_indices), "randomSelected": len(selection.random_indices),
        "accepted": len(accepted), "innerTrials": outcomes, "generatorSftSteps": updates,
        "generatorClockId": clock.clock_id, "generatorFirstObservation": first_generator if updates else None,
        "generatorLastObservation": clock.observations if updates else None,
        "generatorUpdateReason": "positive-performance-reward-trajectories" if accepted else "no-positive-dreams;ReSTEM-retains-generator",
        "selectionUsesActualNativeGradients": True, "developmentSha256": prepared["development"]["developmentSha256"],
        "routingMode": "existing-expert-mixture" if all(routed) else "single-existing-path", "extraExpertDraws": extra_draws,
        "finalHoldoutsUsedForSelection": False}


def _run_nap(student, directory, prepared, *, learning_rate=None, recipe=None, progress=None, cancelled=None, practice):
    """Run all real Nap stages on the existing RSI candidate, never promote it.

    Successful execution is not an improvement certificate. The caller must
    independently evaluate and publish (or reject) this complete candidate.
    """
    recipe = (recipe or NapRecipe()).validate()
    rate = float(student.config.learning_rate if learning_rate is None else learning_rate)
    if not math.isfinite(rate) or rate <= 0: raise ValueError("Nap learning rate must be finite and positive")
    allows = literal_span_matcher(student, require_brain_source_fence(student), cancelled=cancelled)
    texts = prepared["texts"]
    if not texts:
        return {"mode": METHOD, "promoted": False, "steps": 0, "allRequestedWindowsCompleted": False,
            "nap": {"method": METHOD, "sameBrain": True, "finalHoldoutsUntouched": True, "completed": False,
                "placement": "existing-native-core", "modelTopologyPreserved": True, "addedMemoryLayerCount": 0,
                "reason": "There are no learning-eligible contexts in the current attention session."}}
    _check(cancelled)
    if allows is not None and any(not allows(text) for text in texts):
        raise ValueError("Nap prepared material is excluded by an active forgetting request")
    starting = student.parameter_checksum()
    before_steps = int(student.counters["training_steps"])
    seed = int(hashlib.sha256((starting + ":nap:" + str(before_steps)).encode()).hexdigest()[:15], 16) & ((1 << 53) - 1)
    rng = random.Random(seed)
    from .nap_recycling import NapTemporaryCapacity
    from .nap_timescales import native_update_receipt
    capacity = NapTemporaryCapacity(student, _leaves(student), recipe.update_intervals[-1], seed, cancelled)
    sender_targets = capacity.targets()
    targets = select_nap_core_targets(student)
    groups = build_nap_parameter_groups(student, recipe.update_intervals)
    paths = [path for path, _projection in targets]
    clocks = []
    teacher_before = student.parameter_checksum()
    if callable(getattr(capacity, "adapt", None)):
        teacher_adaptation = capacity.adapt(texts, recipe.teacher_steps, rate)
    else:
        sender_updates, sender_owners = [], []
        for _ in range(recipe.teacher_steps):
            _check(cancelled)
            with nap_gradient_step(student, _projections(capacity.targets()),
                    lambda: _text_terms(student, texts, cancelled=cancelled), apply=True,
                    learning_rate=rate, cancelled=cancelled) as update:
                sender_updates.append(native_update_receipt(update, sender_targets))
                sender_owners = list(update.selected_owners)
                student.counters["training_steps"] += 1
        teacher_adaptation = {"completed": True, "steps": recipe.teacher_steps,
            "placement": "explicitly-temporary-native-FFN-sender", "targetPaths": [path for path, _ in sender_targets],
            "sourceParameterSha256": teacher_before, "frozenSourceSha256": student.parameter_checksum(),
            "nativeUpdates": sender_updates, "selectedOwners": sender_owners}
    adapted_source = student.parameter_checksum()
    frozen_path = Path(directory) / "nap" / "private" / ("teacher-" + uuid.uuid4().hex)
    with nap_private_clone(student, frozen_path, role="teacher", cancelled=cancelled) as teacher:
        if teacher.parameter_checksum() != adapted_source:
            raise ValueError("Nap frozen teacher differs from the actual source-adapted same brain")
        with capacity.prospective_student(), _nap_clock(student, targets, groups,
                clock_id="candidate", role="candidate", learning_rate=rate, cancelled=cancelled) as clock:
            transfer = _consolidate(student, teacher, targets, texts, recipe, rng, rate, cancelled, progress, practice,
                clock=clock, teacher_source_sha256=adapted_source)
            clock.require_quiescent_boundary()
            capacity.transfer_completed()
            # No additional retention quiz gates this reset. Existing
            # finite native transactions and final RSI evaluation remain.
            recycling = capacity.recycle()
            dreaming = _dream(student, directory, targets, texts, prepared, recipe, rng, rate, cancelled, progress, practice,
                clock=clock, clocks=clocks, groups=groups)
            candidate_report = clock.finish(); clocks.insert(0, candidate_report)
    integration_ids = {row["captureId"] for row in candidate_report["captures"] if row["phase"] == "integration"}
    transfer["existingCoreParametersUpdated"] = any(row["nativeUpdate"]["changed"] and integration_ids.intersection(row["captureIds"])
        for row in candidate_report["commits"])
    group_results = []
    for group in groups:
        rows = [row for row in candidate_report["commits"] if row["groupId"] == group["groupId"]]
        transferred = [row for row in rows if row["teacherSources"]]
        group_results.append({"groupId": group["groupId"], "publications": len(rows),
            "changedPublications": sum(row["nativeUpdate"]["changed"] for row in rows),
            "transferPublications": len(transferred), "changedTransferPublications": sum(row["nativeUpdate"]["changed"] for row in transferred)})
    timescales = {"completed": True, "scope": "nap-only", "mechanism": "accumulated-native-gradients",
        "ordinaryLearningChanged": False, "recyclingPerformed": True, "groups": list(groups), "clocks": clocks,
        "groupResults": group_results, "transferQualityVerified": False}
    practice_hashes = practice.seen
    final_dev = load_nap_development(student.engine_path, policy=student.resource_policy, brain=student,
        excluded_text_sha256=set(prepared["textSha256"]) | practice_hashes, cancelled=cancelled)
    if final_dev["developmentSha256"] != prepared["development"]["developmentSha256"]:
        raise ValueError("Nap selection development changed during the operation")
    require_nap_core_targets(student, targets)
    after = student.parameter_checksum()
    if after == starting:
        return {"mode": METHOD, "promoted": False, "steps": int(student.counters["training_steps"]) - before_steps,
            "allRequestedWindowsCompleted": True, "parameterChecksumBefore": starting, "parameterChecksumAfter": after,
            "nap": {"method": METHOD, "sameBrain": True, "finalHoldoutsUntouched": True, "completed": False,
                "placement": "existing-native-core", "modelTopologyPreserved": True, "addedMemoryLayerCount": 0,
                "reason": "Nap produced no native core parameter change; the original brain is unchanged."}}
    return {"mode": METHOD, "promoted": starting != after, "steps": int(student.counters["training_steps"]) - before_steps,
        "parameterChecksumBefore": starting, "parameterChecksumAfter": after,
        "allRequestedWindowsCompleted": True, "meanLoss": transfer["meanGradientSurrogate"],
        "nap": {"method": METHOD, "completed": True, "sameBrain": True, "finalHoldoutsUntouched": True,
            "placement": "existing-regional-FFN-temporary-native-experts", "modelTopologyPreserved": not capacity.added_experts,
            "addedMemoryLayerCount": capacity.added_levels,
            "addedExpertCount": capacity.added_experts,
            "existingParametersUpdated": True, "targetPaths": paths,
            "recipe": recipe.evidence(), "seed": seed, "teacherAdaptation": teacher_adaptation,
            "consolidation": transfer, "recycling": recycling, "dreaming": dreaming, "timescales": timescales,
            "developmentSha256": final_dev["developmentSha256"],
            "finalHoldoutBenchmarkSha256": prepared["holdoutBenchmarkSha256"],
            "practiceTextSha256": sorted(practice_hashes), "originalBrainPublished": False,
            "improvementEstablished": False, "publicationRequiresIndependentEvaluation": True}}


def run_nap(student, directory, prepared, *, learning_rate=None, recipe=None, progress=None, cancelled=None):
    """Run a finite explicit operation under actual source and RCC custody."""
    recipe = (recipe or NapRecipe()).validate()
    if not prepared["texts"]:
        return _run_nap(student, directory, prepared, learning_rate=learning_rate, recipe=recipe,
            progress=progress, cancelled=cancelled, practice=None)
    targets = select_nap_core_targets(student)
    group_count = len(build_nap_parameter_groups(student, recipe.update_intervals))
    trials = recipe.dream_greedy + recipe.dream_random
    observations = recipe.teacher_steps + recipe.consolidation_steps + trials * recipe.inner_steps + recipe.generator_steps
    # Reports remain owned after individual clock/journal contexts close.
    # Charge both capture/contribution chains and native publication copies,
    # including explicit final partial windows and independent trial reports.
    publications = recipe.teacher_steps + group_count * (recipe.consolidation_steps + recipe.generator_steps + trials * recipe.inner_steps)
    ffn_count = sum(len(decoder.blocks) for _path, decoder in _leaves(student))
    receipt_bytes = (65536 + observations * (32768 + group_count * 8192) + publications * 16384
        + (2 + trials) * (len(targets) + ffn_count * 6) * 4096
        + ffn_count * 65536)
    if receipt_bytes > (1 << 53) - 1:
        raise ValueError("Nap requested receipt metadata exceeds exact RCC accounting")
    with ExitStack() as owned:
        owned.enter_context(student.resource_policy.reserve_ram(receipt_bytes,
            "Nap retained exact native update and isolated-trial receipts"))
        # Sampling helpers own transient tensors. The outer operation owns
        # returned prompt/completion receipts until their final use as well.
        retained_samples = recipe.teacher_samples + recipe.dream_candidates + 4
        owned.enter_context(student.resource_policy.reserve_ram(
            65536 + retained_samples * student.config.max_seq_len * 96,
            "Nap retained finite source and practice rollout records"))
        practice = _PracticeFence(student, prepared, owned, cancelled)
        return _run_nap(student, directory, prepared, learning_rate=learning_rate, recipe=recipe,
            progress=progress, cancelled=cancelled, practice=practice)


__all__ = ["METHOD", "NapRecipe", "validate_request", "prepare_nap", "close_prepared_nap", "run_nap"]
