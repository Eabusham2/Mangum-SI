"""Private native GKD/LTI transfer at the stock Nap timescales, not promotion."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from typing import TYPE_CHECKING

from .generation_invocation import current_generation_invocation
from .mini_connected_learning import _mounted_graph
from .mini_connected_nap import _require_nap_source, _text_hashes, capture_connected_mini_nap_text_gradients
from .mini_connected_nap_clock import _MiniNapClock
from .mini_connected_nap_evaluation import _open_nap_evidence
from .mini_connected_nap_teacher import (ConnectedMiniNapTeacher, _TeacherLifetime, _open_teacher,
    prepare_connected_mini_nap_teacher)
from .nap import NapRecipe, _PracticeFence, _consolidate, _sha
from .nap_development import _protected, _verified_texts

if TYPE_CHECKING:
    from .mini_connected_nap_dream import ConnectedMiniNapDreamReceipt


@dataclass(frozen=True, slots=True)
class ConnectedMiniNapTransferReceipt:
    brain_id: str
    original_root_sha256: str
    original_parameter_sha256: str
    adapted_parameter_sha256: str
    capture_sha256: str
    frozen_teacher_sha256: str
    benchmark_sha256: str
    development_sha256: str
    groups: tuple[tuple[str, int, int, int], ...]  # name, period, publications, byte-changing publications
    observations: int
    sampled_tokens: int
    mean_imitation_reward: float
    mean_gradient_surrogate: float
    recycled_derivative_journals: int
    promotion_authorized: bool = False
    dream: ConnectedMiniNapDreamReceipt | None = None
    transfer_capture_sha256: str | None = None


class ConnectedMiniNapTransferCandidate(ConnectedMiniNapTeacher):
    """Own the exact transferred private graph; never expose its mutable owner."""

    def stage_evaluated_candidate(self, evaluation):
        """Stage only a complete, independently evaluated private learner."""
        from .mini_connected_nap_candidate import stage_mini_connected_nap_candidate
        return stage_mini_connected_nap_candidate(self, evaluation)


def _issued_full_learner(learner):
    from .mini_connected_nap_dream import ConnectedMiniNapDreamReceipt

    if type(learner) is not ConnectedMiniNapTransferCandidate:
        raise ValueError("Connected Mini staging requires its actual private learner, not a teacher")
    lifetime = learner._lifetime
    issued = lifetime.issued_learner
    if (issued is None or issued[0] is not learner or issued[1] is not lifetime.receipt
            or type(lifetime.receipt) is not ConnectedMiniNapTransferReceipt
            or type(lifetime.receipt.dream) is not ConnectedMiniNapDreamReceipt):
        raise ValueError("Connected Mini staging requires its issued completed transfer and Dream learner")
    lifetime.require_frozen()
    return lifetime


class _RegisteredPracticeFence(_PracticeFence):
    """Stock per-sample admission with the format-9 Root's registered files."""

    def __init__(self, brain, evidence, training, owned, stopped):
        self.brain, self.owned, self.cancelled, self.seen = brain, owned, stopped, set()
        payer = brain.resource_policy
        scope = Path(evidence.development["root"])
        benchmark, self.protected = owned.enter_context(_protected(scope, payer, stopped,
            registered_geometry=evidence.geometry))
        if benchmark != evidence.geometry["benchmarkSha256"] or training.intersection(self.protected):
            raise ValueError("Connected Mini teacher data overlaps or replaced its exact final holdout")
        owned.enter_context(payer.reserve_ram(65536 + evidence.development["examples"] * 192,
            "Connected Mini retained exact Nap development exclusions"))
        self.development = set()
        for file in evidence.development["files"]:
            for text in _verified_texts(scope, file, payer, self.protected, training, brain, stopped):
                self.development.add(_sha(text))
        if not self.development or self.development.intersection(training):
            raise ValueError("Connected Mini teacher data overlaps or omitted its registered development data")


def _measure(clock, transfer, recipe, teacher, evidence, candidate, practice, *, seal_clock):
    clock.require_quiescent_boundary()
    report = clock.finish() if seal_clock else {"clockId": clock.clock_id, "role": clock.role,
        "observations": clock.observations, "captures": clock.captures, "commits": clock.commits,
        "scope": "integration-prefix", "pendingObservations": 0}
    count = recipe.consolidation_steps
    if (clock.domain.failed or report["observations"] != count or transfer["steps"] != count
            or transfer["onPolicyRollouts"] != count or transfer["semanticJudgments"] != count
            or transfer["sampledTokens"] < count or clock.domain.recycled != len(report["commits"])
            or any(not math.isfinite(transfer[name]) for name in ("meanImitationReward", "meanGradientSurrogate"))
            or any(row["phase"] != "integration" or row["teacherSourceSha256"] != teacher.adapted_parameter_sha256
                   for row in report["captures"])):
        raise RuntimeError("Connected Mini Nap did not preserve every stock on-policy transfer observation")
    results = []
    for group in clock.groups:
        name, period = group["groupId"], group["period"]
        rows = [value for value in report["commits"] if value["groupId"] == name]
        if (len(rows) != count // period or count % period or
                any(row["partialFlush"] or row["lastObservation"] != number * period
                    or row["firstObservation"] != 1 + (number - 1) * period or row["observationCount"] != period
                    or row["teacherSources"] != [teacher.adapted_parameter_sha256] or row["nativeUpdate"]["applied"] is not True
                    for number, row in enumerate(rows, 1))):
            raise RuntimeError("Connected Mini Nap did not complete its exact declared stock cadence")
        results.append((name, period, len(rows), sum(row["nativeUpdate"]["changed"] for row in rows)))
    if not any(name == "slow" and changed > 0 for name, _period, _publications, changed in results):
        raise ValueError("Connected Mini Nap did not change any existing native SLOW group")
    if candidate == teacher.original_parameter_sha256:
        raise ValueError("Connected Mini Nap transfer left its actual same-brain learner unchanged")
    digest = sha256(b"omni-mini-connected-nap-transfer-1\0")
    source = {"root": evidence.root_sha256, "teacherCapture": teacher.capture_sha256,
        "teacher": teacher.adapted_parameter_sha256, "candidate": candidate, "benchmark": evidence.geometry["benchmarkSha256"],
        "development": evidence.development["developmentSha256"], "transfer": transfer, "clock": report,
        "practice": sorted(practice.seen)}
    for part in json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).iterencode(source):
        if clock.domain.stopped():
            raise InterruptedError("Connected Mini Nap stopped before preserving its exact transfer receipt")
        digest.update(part.encode("utf-8"))
    measured_sha256 = digest.hexdigest()
    return ConnectedMiniNapTransferReceipt(teacher.brain_id, evidence.root_sha256, teacher.original_parameter_sha256,
        candidate, measured_sha256, teacher.adapted_parameter_sha256, evidence.geometry["benchmarkSha256"],
        evidence.development["developmentSha256"], tuple(results), count, transfer["sampledTokens"],
        transfer["meanImitationReward"], transfer["meanGradientSurrogate"], clock.domain.recycled,
        transfer_capture_sha256=measured_sha256)


@contextmanager
def _prepare_mini_connected_nap(brain, operation_id, texts, *, recipe, learning_rate, cancelled, progress, dream):
    from .acceleration import acceleration_scope
    from .nap_core_targets import validate_nap_update_intervals

    recipe = NapRecipe() if recipe is None else recipe
    if (type(recipe) is not NapRecipe or current_generation_invocation() is not None
            or cancelled is not None and not callable(cancelled) or progress is not None and not callable(progress)):
        raise ValueError("Connected Mini Nap requires an idle original writer and a stock recipe")
    recipe = replace(recipe, update_intervals=validate_nap_update_intervals(recipe.update_intervals)).validate()
    if recipe.teacher_steps != 1:
        raise ValueError("Connected Mini Nap currently requires the stock one-observation FAST teacher")
    rate = brain.config.learning_rate if learning_rate is None else learning_rate
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Connected Mini Nap requires a positive finite native learning rate")
    mount, hosts = _mounted_graph(brain)
    request, root, payer = mount.request, mount.root_sha256, mount.request.plan.policy

    def stopped():
        return request.worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    architecture = _require_nap_source(brain, mount, hosts, root, operation_id, stopped)
    if type(texts) is not tuple or not texts:
        raise ValueError("Connected Mini Nap needs real nonempty source records")
    lifetime, operation_error = None, None
    try:
        with ExitStack() as owned, acceleration_scope(False):
            owned.enter_context(payer.reserve_ram(65536 + 512 * len(texts), "Connected Mini Nap literal source identities"))
            training = frozenset(_text_hashes(brain, texts, stopped))
            evidence = owned.enter_context(_open_nap_evidence(request.storage, brain.brain_id, payer,
                expected_root_sha256=root, cancelled=stopped, brain=brain, excluded_text_sha256=training))
            if evidence is None or evidence.architecture_sha256 != architecture["sha256"]:
                raise ValueError("Connected Mini Nap needs both actual Root-selected registered holdouts")
            practice = _RegisteredPracticeFence(brain, evidence, training, owned, stopped)
            # Stock Nap retains its genuine rollout and clock receipts after
            # each group's local resource hold has been retired.
            groups = len(recipe.update_intervals)
            trials = recipe.dream_greedy + recipe.dream_random if dream else 0
            observations = recipe.consolidation_steps + (trials * recipe.inner_steps + recipe.generator_steps if dream else 0)
            retained_samples = recipe.teacher_samples + (recipe.dream_candidates if dream else 0) + 4
            retained = (65536 + observations * (32768 + groups * (8192 + 16384))
                + retained_samples * brain.config.max_seq_len * 96)
            if retained > (1 << 53) - 1:
                raise ValueError("Connected Mini Nap requested evidence exceeds exact resource accounting")
            owned.enter_context(payer.reserve_ram(retained, "Connected Mini stock transfer and rollout receipts"))
            brain._check_neural_learning_boundary("Connected Mini private Nap slow transfer")
            with ExitStack() as teacher_owner:
                with capture_connected_mini_nap_text_gradients(brain, operation_id, texts, cancelled=stopped) as capture:
                    frozen = teacher_owner.enter_context(prepare_connected_mini_nap_teacher(brain, operation_id, capture,
                        learning_rate=rate, intervals=recipe.update_intervals, cancelled=stopped))
                    lifetime = _TeacherLifetime(brain, mount, hosts, operation_id, capture, stopped)
                    _open_teacher(lifetime, architecture, role="consolidation")
                    student = lifetime.readout
                    student.counters = {"training_steps": 0}  # Only this learner's private publications.
                    if frozen._lifetime.checkpoint.decoder is student.decoder or frozen._lifetime.cortex is lifetime.cortex:
                        raise ValueError("Connected Mini Nap learner cannot borrow its teacher's native owners")
                    frozen._lifetime.require_frozen()
                    lifetime.require_parent(verify_parameters=True)
                # The source observation is already preserved by its actual
                # adapted and verified teacher. Retire the derivative journal
                # before reserving overlapping learner clock journals.
                seed = int(sha256((lifetime.before + ":nap:" + str(int(brain.counters["training_steps"]))).encode()).hexdigest()[:15], 16)
                rng = random.Random(seed)
                with _MiniNapClock(lifetime, recipe.update_intervals, rate) as clock:
                    with frozen._read() as teacher:
                        transfer = _consolidate(student, teacher, clock.targets, texts, recipe, rng, rate,
                            stopped, progress, practice, clock=clock, teacher_source_sha256=frozen.receipt.adapted_parameter_sha256)
                        lifetime.require_parent(verify_parameters=True)
                        frozen._lifetime.require_frozen()
                        lifetime.receipt = _measure(clock, transfer, recipe, frozen.receipt, evidence,
                            lifetime.cortex.learned_checksum(), practice, seal_clock=not dream)
                    if student.counters["training_steps"] != lifetime.receipt.recycled_derivative_journals:
                        raise RuntimeError("Connected Mini Nap has an unpublished or unreleased working journal")
                    if dream:
                        from .mini_connected_nap_dream import run_mini_connected_nap_dream

                        # The verified transfer is the private seed. No trial
                        # needs the still-live temporary teaching model.
                        lifetime.require_frozen()
                        teacher_owner.close()
                        measured = run_mini_connected_nap_dream(lifetime, clock, texts, training, evidence, practice,
                            recipe, rng, rate, progress, lifetime.receipt)
                        lifetime.receipt = replace(lifetime.receipt, adapted_parameter_sha256=measured.candidate_parameter_sha256,
                            capture_sha256=measured.measurement_sha256, dream=measured,
                            recycled_derivative_journals=lifetime.receipt.recycled_derivative_journals + measured.recycled_derivative_journals)
                lifetime.training_hashes = training.union(practice.seen)
                lifetime.require_frozen()
            # The exact transferred masters were checked before retiring the
            # temporary frozen teacher. No original or learner group was reset.
            lifetime.require_frozen()
            lifetime.require_parent(verify_parameters=True)
            learner = ConnectedMiniNapTransferCandidate(lifetime)
            lifetime.issued_learner = (learner, lifetime.receipt)
            try:
                yield learner
            finally:
                lifetime.issued_learner = None
            lifetime.require_frozen()
            lifetime.require_parent(verify_parameters=True)
    except BaseException as error:
        operation_error = error
        raise
    finally:
        if lifetime is not None:
            try:
                lifetime.close()
            except BaseException as cleanup:
                if operation_error is not None:
                    cleanup.operation_error = operation_error
                raise


def prepare_mini_connected_nap_transfer(brain, operation_id, texts, *, recipe=None, learning_rate=None,
                                        cancelled=None, progress=None):
    """FAST teacher plus actual multi-clock transfer, without the Dream stage."""
    return _prepare_mini_connected_nap(brain, operation_id, texts, recipe=recipe, learning_rate=learning_rate,
        cancelled=cancelled, progress=progress, dream=False)


def prepare_mini_connected_nap_dream(brain, operation_id, texts, *, recipe=None, learning_rate=None,
                                     cancelled=None, progress=None):
    """Continue the same private multi-clock candidate through stock Dream/GREATS."""
    return _prepare_mini_connected_nap(brain, operation_id, texts, recipe=recipe, learning_rate=learning_rate,
        cancelled=cancelled, progress=progress, dream=True)


__all__ = ["ConnectedMiniNapTransferCandidate", "ConnectedMiniNapTransferReceipt", "prepare_mini_connected_nap_transfer",
    "prepare_mini_connected_nap_dream"]
