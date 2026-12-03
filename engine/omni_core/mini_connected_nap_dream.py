"""Stock Dream/GREATS/ReSTEM over the exact transferred Connected Mini graph."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from .mini_connected_nap_clock import _MiniNapClock
from .mini_connected_nap_teacher import _open_teacher
from .mini_connected_nap_trial_source import _NapDreamTrialSource
from .nap import _development_loss, _json_sha, _prompt, _sample_terms, _text_terms, _training_window
from .nap_development import _verified_texts
from .nap_sampling import policy_source_identity, require_sample_source, sample_digest, sample_same_brain
from .nap_selection import select_nap_dreams


@dataclass(frozen=True, slots=True)
class ConnectedMiniNapDreamReceipt:
    source_parameter_sha256: str
    candidate_parameter_sha256: str
    measurement_sha256: str
    development_sha256: str
    generated: int
    selected: int
    improved_trials: int
    generator_observations: int
    changed_generator_publications: int
    recycled_derivative_journals: int
    extra_expert_draws: int
    outcome: str


def _check(stopped):
    if stopped():
        raise InterruptedError("Connected Mini Nap dreaming stopped before its next private effect")


class _Development:
    def __init__(self, lifetime, evidence, practice, excluded):
        self.lifetime, self.manifest = lifetime, evidence.development
        self.protected, self.excluded = practice.protected, frozenset(excluded)

    def __len__(self):
        return self.manifest["examples"]

    def __iter__(self):
        lifetime = self.lifetime
        lifetime.require_parent()
        scope, count = Path(self.manifest["root"]), 0
        for record in self.manifest["files"]:
            for text in _verified_texts(scope, record, lifetime.brain.resource_policy, self.protected, self.excluded,
                    lifetime.brain, lifetime.stopped):
                count += 1
                yield text
        if count != len(self):
            raise ValueError("Connected Mini dream development did not visit all registered records")


def _samples(lifetime, texts, recipe, rng, practice):
    student, stopped = lifetime.readout, lifetime.stopped
    from .mini_nap_recycling import mini_nap_available_indices
    participants = tuple(region.decoder for region in student.decoder.regions if mini_nap_available_indices(region.decoder))
    budget = min(recipe.rollout_tokens, max(1, _training_window(student) // 4))
    policy = policy_source_identity(student)
    samples, draws = [], 0
    for _ in range(recipe.dream_candidates):
        lifetime.require_parent()
        sample = sample_same_brain(student, _prompt(student, texts, rng, budget), max_new_tokens=budget,
            seed=rng.randrange(1 << 63), temperature=recipe.temperature, cancelled=stopped,
            dream_participants=participants, draw_expert_index=rng.randrange if participants else None)
        practice.admit(sample)
        require_sample_source(student, sample)
        if sample.policy_source_sha256 != policy or (sample.routing is None) != (not participants):
            raise ValueError("Connected Mini dreamed with a changed native policy or expert cohort")
        if participants:
            if sample.routing["expertDraws"] < 1:
                raise ValueError("Connected Mini omitted the existing random extra expert gate")
            draws += sample.routing["expertDraws"]
        samples.append(sample)
    return tuple(samples), policy, draws


def _select(lifetime, clock, samples, policy, development, recipe, rng, rate):
    student, stopped = lifetime.readout, lifetime.stopped
    domain = clock.domain
    with ExitStack() as owned:
        # Each journal is a stock RCC-metered native derivative record. No
        # candidate parameters are updated or dense Gram matrix materialized.
        dev = owned.enter_context(domain.capture(clock.allowed_targets,
            lambda: _text_terms(student, development, cancelled=stopped, source_owner=lifetime.brain)))
        gradients = []
        for sample in samples:
            require_sample_source(student, sample)
            gradients.append(owned.enter_context(domain.capture(clock.allowed_targets,
                lambda sample=sample: _sample_terms(student, (sample,), cancelled=stopped))))
        records = (dev, *gradients)
        if any(record.source_sha256 != policy or record.applied or record.changed or record not in domain.captures
                for record in records):
            raise ValueError("Connected Mini GREATS requires actual dry derivatives of the same learned policy")
        selection = select_nap_dreams((gradient.dot(dev, cancelled=stopped) for gradient in gradients),
            lambda index: (gradients[index].dot(other, cancelled=stopped) for other in gradients),
            learning_rate=rate, top_k=recipe.dream_greedy, random_count=recipe.dream_random,
            rng=rng.randrange, cancelled=stopped)
        return selection, tuple(domain.captures[record][1] for record in records)


def _score_trial(lifetime, source, clock, sample, index, development, recipe, rate, baseline):
    trial, stopped = lifetime.peer(), lifetime.stopped
    operation_error = None
    try:
        _open_teacher(trial, source.architecture, role="dream-trial", trial_source=source)
        model = trial.readout
        model.counters = {"training_steps": 0}
        with _MiniNapClock(trial, recipe.update_intervals, rate, role="trial", clock_id="trial:" + str(index)) as trial_clock:
            if (trial_clock.groups != clock.groups or trial_clock.domain.schema != clock.domain.schema
                    or trial_clock.domain.census != clock.domain.census
                    or any(own is received for (_path, own), (_other, received) in zip(clock.targets, trial_clock.targets, strict=True))):
                raise ValueError("Connected Mini dream trial reused or replaced actual learned owners")
            digest = sample_digest(sample)
            for _ in range(recipe.inner_steps):
                trial_clock.observe(lambda: _sample_terms(model, (sample,), cancelled=stopped),
                    phase="dream-trial", source_sha256=digest)
            measured = trial_clock.finish()
            changed = sum(row["nativeUpdate"]["changed"] for row in measured["commits"])
            recycled = trial_clock.domain.recycled
            if (measured["observations"] != recipe.inner_steps or recycled != len(measured["commits"])
                    or model.counters["training_steps"] != recycled
                    or any(row["sourceSha256"] != digest or row["phase"] != "dream-trial" for row in measured["captures"])):
                raise RuntimeError("Connected Mini dream trial omitted real candidate-native observation effects")
            loss = _development_loss(model, development, stopped, source_owner=lifetime.brain)
            parameters = trial.cortex.learned_checksum()
            same = parameters == source.parameter_sha256
            if not math.isfinite(loss) or (not changed and not same) or (same and loss != baseline):
                raise ValueError("Connected Mini identical dream trial did not preserve its exact baseline")
            source._require_base()
            return {"sampleIndex": index, "sampleSha256": digest, "baselineLoss": baseline, "trialLoss": loss,
                "parameterSha256": parameters, "reward": int(not same and changed > 0 and loss < baseline), "clock": measured}, recycled
    except BaseException as error:
        operation_error = error
        raise
    finally:
        try:
            trial.close()
        except BaseException as cleanup:
            if operation_error is not None:
                cleanup.operation_error = operation_error
            raise


def _finish_digest(value, stopped):
    digest = sha256(b"omni-mini-connected-nap-dream-1\0")
    for part in json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).iterencode(value):
        _check(stopped)
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def run_mini_connected_nap_dream(lifetime, clock, texts, training, evidence, practice, recipe, rng, rate, progress,
                                transfer_receipt):
    """Return a measured private result. Never publish a Root or promote."""
    stopped, student = lifetime.stopped, lifetime.readout
    clock.require_quiescent_boundary()
    start, first_commit = clock.observations, len(clock.commits)
    before, architecture = lifetime.cortex.learned_checksum(), lifetime.require_parent(verify_parameters=True)
    if (before != transfer_receipt.adapted_parameter_sha256 or start != recipe.consolidation_steps
            or clock.domain.recycled != first_commit or architecture["sha256"] != evidence.architecture_sha256):
        raise ValueError("Connected Mini dream cannot borrow a different transferred learner or cadence")
    payer = lifetime.brain.resource_policy
    with payer.reserve_ram(65536 + len(architecture["regions"]) * 32768,
            "Connected Mini same-owner dream source custody"):
        samples, policy, draws = _samples(lifetime, texts, recipe, rng, practice)
        development = _Development(lifetime, evidence, practice, training.union(practice.seen))
        selection, gradients = _select(lifetime, clock, samples, policy, development, recipe, rng, rate)
        baseline = _development_loss(student, development, stopped, source_owner=lifetime.brain)
        source = _NapDreamTrialSource(lifetime, architecture, before)
        retire = source.close
        lifetime.cleanup.append(retire)
        source.prepare()
        accepted, outcomes, trial_recycled = [], [], 0
        for ordinal, index in enumerate(selection.selected_indices):
            _check(stopped)
            outcome, recycled = _score_trial(lifetime, source, clock, samples[index], index, development, recipe, rate, baseline)
            outcomes.append(outcome)
            trial_recycled += recycled
            if outcome["reward"]:
                accepted.append(samples[index])
            if progress is not None:
                progress((ordinal + 1) / len(selection.selected_indices), "Nap: evaluating dream usefulness")
        source._require_base()
        retire()
        if lifetime.cleanup.pop() is not retire:
            raise RuntimeError("Connected Mini dream lost the exact temporary snapshot retirement order")
        desired = recipe.generator_steps if accepted else 0
        generator_source = _json_sha([sample_digest(sample) for sample in accepted]) if accepted else None
        for _ in range(desired):
            clock.observe(lambda: _sample_terms(student, tuple(accepted), cancelled=stopped), phase="dream-sft",
                source_sha256=generator_source)
        report = clock.finish()  # Stock final partial boundary; never omit an accepted derivative.
        new_commits = report["commits"][first_commit:]
        new_observations = report["captures"][start:]
        changed = sum(row["nativeUpdate"]["changed"] for row in new_commits)
        after = lifetime.cortex.learned_checksum()
        if (report["observations"] != start + desired or len(new_observations) != desired
                or clock.domain.recycled != len(report["commits"]) or student.counters["training_steps"] != clock.domain.recycled
                or any(row["phase"] != "dream-sft" or row["sourceSha256"] != generator_source for row in new_observations)
                or (not desired and new_commits) or (not changed and before != after)):
            raise ValueError("Connected Mini dream candidate did not preserve the exact applied or no-op outcome")
        lifetime.require_parent(verify_parameters=True)
        outcome = "learned-positive-dreams" if before != after else "positive-dreams-no-native-change" if desired else "no-positive-dreams"
        digest = _finish_digest({"transfer": transfer_receipt.capture_sha256, "source": before, "candidate": after,
            "development": development.manifest["developmentSha256"], "gradients": gradients, "policy": policy,
            "samples": [sample_digest(sample) for sample in samples], "greedy": selection.greedy_indices,
            "random": selection.random_indices, "scores": selection.greedy_scores, "draws": draws,
            "trials": outcomes, "generator": report, "outcome": outcome}, stopped)
        return ConnectedMiniNapDreamReceipt(before, after, digest, development.manifest["developmentSha256"], len(samples),
            len(outcomes), len(accepted), desired, changed, trial_recycled + len(new_commits), draws, outcome)


__all__ = ["ConnectedMiniNapDreamReceipt"]
