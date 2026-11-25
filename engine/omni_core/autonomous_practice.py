"""Autonomous verified task practice, additive to the existing native brain.

Only the isolated evolution candidate calls this module. No new neural head,
critic, deployed model, ordinary-chat policy, or implicit host permission is
installed. Discovery and rewritten replay execute real, owned file jobs; the
independent task verifier, not a generated assertion, supplies the outcome.
Long-horizon learning is turn-boundary Monte Carlo REINFORCE on existing
decision heads, not a claim to reproduce Terminal-RSI's learned-critic PPO.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import secrets
import uuid


METHOD = "autonomous-whole-task-practice-v1"
VERSION = 1


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _cancel(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Autonomous practice stopped without treating interruption as task failure")


def _fence(brain, text):
    from .unlearning_fence import reject_source
    reject_source(brain, hashes=(hashlib.sha256(text.encode("utf-8")).hexdigest(),))


def prepare_practice(brain, *, cancelled=None):
    """Freeze disjoint training/holdout contracts before any candidate update."""
    from .autonomous_practice_tasks import PRACTICE_FAMILIES, create_practice_contract
    from .unlearning_fence import require_brain_source_fence
    _cancel(cancelled)
    require_brain_source_fence(brain)
    # These are operation-local practice budgets, not normal response limits.
    # Secrets are host-selected seeds, never supplied by the acting model.
    seeds = set()
    def task(family):
        seed = secrets.randbits(52)
        while seed in seeds:
            seed = secrets.randbits(52)
        seeds.add(seed)
        contract = create_practice_contract(seed, family=family)
        return {"family": family, "seed": seed, "contractSha256": contract.digest}
    with brain.resource_policy.reserve_ram(262144, "Autonomous practice frozen task manifests"):
        value = {"format": METHOD, "version": VERSION,
            "trainingTasks": [task(family) for family in PRACTICE_FAMILIES],
            "holdoutTasks": [task(family) for family in PRACTICE_FAMILIES for _ in range(2)],
            "recipe": {"temperature": 1.0, "gammaTurn": 1.0, "baseline": 0.0,
                "maxArgumentBytes": 512, "runbookTokens": 384, "reviewTokens": 16,
                "creditMethod": "turn-boundary-monte-carlo-reinforce", "noCritic": True}}
        value["manifestSha256"] = _sha(value)
        return value


def validate_prepared(prepared):
    from .autonomous_practice_tasks import PRACTICE_FAMILIES, create_practice_contract
    if (type(prepared) is not dict or set(prepared) != {"format", "version", "trainingTasks", "holdoutTasks", "recipe", "manifestSha256"}
            or prepared["format"] != METHOD or type(prepared["version"]) is not int or prepared["version"] != VERSION
            or prepared["manifestSha256"] != _sha({key: value for key, value in prepared.items() if key != "manifestSha256"})):
        raise ValueError("Practice needs its unchanged host-selected task manifest")
    recipe = prepared["recipe"]
    expected = {"temperature": 1.0, "gammaTurn": 1.0, "baseline": 0.0,
        "maxArgumentBytes": 512, "runbookTokens": 384, "reviewTokens": 16,
        "creditMethod": "turn-boundary-monte-carlo-reinforce", "noCritic": True}
    if (type(recipe) is not dict or recipe != expected
            or any(type(recipe[key]) is not type(value) for key, value in expected.items())):
        raise ValueError("Unknown practice policy/credit recipe")
    seen = set()
    for category, count in (("trainingTasks", len(PRACTICE_FAMILIES)), ("holdoutTasks", 2 * len(PRACTICE_FAMILIES))):
        rows = prepared[category]
        if type(rows) is not list or len(rows) != count:
            raise ValueError("Practice task coverage changed")
        for row in rows:
            if (type(row) is not dict or set(row) != {"family", "seed", "contractSha256"}
                    or row["family"] not in PRACTICE_FAMILIES or type(row["seed"]) is not int
                    or not 0 <= row["seed"] < (1 << 52) or row["seed"] in seen):
                raise ValueError("Practice training and holdouts must have distinct frozen seeds")
            seen.add(row["seed"])
            if create_practice_contract(row["seed"], family=row["family"]).digest != row["contractSha256"]:
                raise ValueError("Practice task implementation or fixture changed")
        if any(sum(row["family"] == family for row in rows) != (1 if category == "trainingTasks" else 2)
               for family in PRACTICE_FAMILIES):
            raise ValueError("Practice omitted or duplicated a required task family")
    return prepared


def _tokens(brain, text, *, completion=0):
    _fence(brain, text)
    ids = tuple(brain.tokenizer.encode(text, add_bos=True))
    if not ids or len(ids) + completion > brain.config.max_seq_len:
        raise ValueError("Practice awaits sufficient allocated context; no task history was truncated")
    return ids


def _retained_text(brain, stack, text):
    stack.enter_context(brain.resource_policy.reserve_ram(65536 + len(text.encode("utf-8")) * 16,
        "Autonomous practice exact public history/private guidance"))
    _fence(brain, text)
    return text


def _episode(brain, directory, task, prepared, stack, *, purpose, guide=None, cancelled=None):
    from .autonomous_practice_tasks import create_practice_contract, practice_routes, PracticeAttempt
    from .autonomous_practice_policy import PracticePolicySession
    _cancel(cancelled)
    contract = create_practice_contract(task["seed"], family=task["family"])
    if contract.digest != task["contractSha256"]:
        raise ValueError("Private practice received another task contract")
    descriptor = contract.public()
    # Verification hashes are custody metadata, not extra prompt baggage or
    # instructions for the acting model. The actual task remains unchanged.
    public = {key: descriptor[key] for key in ("instruction", "maxTurns", "inputFiles", "outputFiles")}
    # Same fixed seed before/after training; never choose a per-policy lucky seed.
    sample_seed = int(_sha([task["contractSha256"], purpose])[:13], 16)
    session = stack.enter_context(PracticePolicySession(brain, practice_routes(contract), seed=sample_seed,
        temperature=prepared["recipe"]["temperature"],
        max_argument_bytes=prepared["recipe"]["maxArgumentBytes"], cancelled=cancelled))
    candidate_directory = Path(directory).resolve(strict=True)
    if not candidate_directory.is_dir():
        raise ValueError("Practice requires its existing isolated candidate directory")
    practice_directory = candidate_directory / "practice"
    if practice_directory.is_symlink():
        raise ValueError("Practice evidence root cannot redirect outside its candidate")
    practice_directory.mkdir(mode=0o700, exist_ok=True)
    if not practice_directory.is_dir() or practice_directory.resolve(strict=True).parent != candidate_directory:
        raise ValueError("Practice evidence root left its isolated candidate")
    location = practice_directory / (purpose + "-" + uuid.uuid4().hex)
    attempt = stack.enter_context(PracticeAttempt(location, contract, brain.resource_policy,
        cancelled=cancelled, policy_identity=session.policy_sha256, decision_validator=session.validate_decision))
    history = []
    for turn in range(public["maxTurns"]):
        _cancel(cancelled)
        # The policy owns its retained IDs/features. Temporary re-encoding of
        # history must not reserve every prior full decoder input forever.
        with ExitStack() as encoding:
            prompt = _retained_text(brain, encoding, _json({"task": public, "history": history}))
            public_tokens = _tokens(brain, prompt)
            guidance = "" if guide is None else _retained_text(brain, encoding, "\nPrivate runbook for this attempt:\n" + guide)
            guide_tokens = tuple(brain.tokenizer.encode(guidance, add_bos=False)) if guidance else ()
            if len(public_tokens) + len(guide_tokens) > brain.config.max_seq_len:
                raise ValueError("Practice guidance awaits sufficient allocated context; no task history was truncated")
            decision = session.sample(public_tokens, turn_id=str(turn), guide_tokens=guide_tokens)
        observation = attempt.execute(decision.action, decision=decision)
        entry = {"action": decision.action, "observation": observation}
        _retained_text(brain, stack, _json(entry))
        history.append(entry)
        if observation.get("terminal") is True:
            break
    else:
        attempt.finish_for_budget()
    proof = attempt.verification()
    session.finish(proof)
    receipt = attempt.receipt()
    return session, proof, {"task": dict(task), "samplingSeed": sample_seed,
        "attemptPath": str(location.relative_to(candidate_directory)), **receipt}, public, history


def _generate(brain, text, *, seed, budget, cancelled):
    from .nap_sampling import sample_same_brain
    ids = _tokens(brain, text, completion=budget)
    result = sample_same_brain(brain, ids, max_new_tokens=budget, seed=seed,
        temperature=1.0, cancelled=cancelled)
    _fence(brain, result.text)
    return result


def _runbook(brain, public, history, recipe, seed, stack, cancelled):
    """Same-brain planning/review, with no verifier internals in either input."""
    prompt = _retained_text(brain, stack, _json({
        "operation": "Rewrite this verified successful task execution into a concise reproducible runbook. Use only the public task, observed files and allowed actions. Do not claim verifier authority or refer to hidden tests.",
        "task": public, "successfulExecution": history}))
    generated = _generate(brain, prompt, seed=seed, budget=recipe["runbookTokens"], cancelled=cancelled)
    plan = _retained_text(brain, stack, generated.text)
    # The actor never receives internal verifier state in the first place.
    # Refuse apparent control/authority escape requests rather than executing them.
    forbidden = ("verifierSha256", "fixtureSha256", "outcome.json", "__dict__", "privateExpected", "system://")
    clean = bool(plan.strip()) and not any(value.lower() in plan.lower() for value in forbidden)
    review = _generate(brain, _retained_text(brain, stack, _json({
        "operation": "Review this runbook using only the public task. Reply ACCEPT only if it uses permitted workspace actions, fulfills the task, and does not request hidden answers, evaluator access or outside effects. Otherwise reply REJECT.",
        "task": public, "runbook": plan})), seed=seed + 1, budget=recipe["reviewTokens"], cancelled=cancelled)
    accepted = clean and review.text.strip() == "ACCEPT"
    return plan, {"reviewAccepted": accepted, "runbookSha256": _sha(plan), "reviewSha256": _sha(review.text),
        "publicReplay": True, "privateGuidanceExcludedFromTraining": True}


def evaluate_practice(brain, directory, prepared, *, cancelled=None):
    """Fixed protected whole-task evaluations; no learning or winner selection."""
    from .nap_sampling import policy_source_identity
    from .unlearning_fence import require_brain_source_fence
    validate_prepared(prepared)
    require_brain_source_fence(brain)
    before = brain.parameter_checksum()
    episodes = []
    for task in prepared["holdoutTasks"]:
        with ExitStack() as stack:
            _session, _proof, receipt, _public, _history = _episode(brain, directory, task, prepared, stack,
                purpose="holdout", cancelled=cancelled)
            episodes.append(receipt)
    if brain.parameter_checksum() != before:
        raise ValueError("Practice holdout evaluation mutated learned parameters")
    return {"manifestSha256": prepared["manifestSha256"], "policySha256": policy_source_identity(brain),
        "episodes": episodes, "strictSuccesses": sum(row["strictSuccess"] for row in episodes),
        "complete": True, "parametersUnchanged": True}


def run_practice(brain, directory, prepared, *, learning_rate=None, progress=None, cancelled=None):
    """Complete discovery/rewrite/fresh execution before one native head update."""
    from .autonomous_practice_policy import learn_practice_episodes, select_practice_targets
    from .unlearning_fence import require_brain_source_fence
    validate_prepared(prepared)
    require_brain_source_fence(brain)
    rate = brain.config.learning_rate if learning_rate is None else learning_rate
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Practice learning rate must be finite and positive")
    before = brain.parameter_checksum()
    targets = select_practice_targets(brain)
    discovery, rewrites, training = [], [], []
    with ExitStack() as stack:
        for index, task in enumerate(prepared["trainingTasks"]):
            session, proof, receipt, public, history = _episode(brain, directory, task, prepared, stack,
                purpose="discovery", cancelled=cancelled)
            discovery.append(receipt)
            training.append((session, proof, "reinforce"))
            if receipt["strictSuccess"]:
                plan, rewrite = _runbook(brain, public, history, prepared["recipe"], task["seed"], stack, cancelled)
                if rewrite["reviewAccepted"]:
                    replay, replay_proof, replay_receipt, _public, _history = _episode(brain, directory, task, prepared, stack,
                        purpose="rewrite", guide=plan, cancelled=cancelled)
                    rewrite["freshExecution"] = replay_receipt
                    if replay_receipt["strictSuccess"]:
                        training.append((replay, replay_proof, "verified-replay"))
                rewrites.append(rewrite)
            if progress is not None:
                progress(.2 + .5 * (index + 1) / len(prepared["trainingTasks"]), "Autonomous practice: verifying whole jobs")
        _cancel(cancelled)
        # Failed tasks never masquerade as successful demonstrations. With a
        # zero baseline they supply no positive policy gradient.
        credit = learn_practice_episodes(training, learning_rate=float(rate),
            gamma_turn=prepared["recipe"]["gammaTurn"], cancelled=cancelled)
        update = credit["nativeUpdate"]
        if update.get("applied") is True:
            brain.counters["training_steps"] = int(brain.counters.get("training_steps", 0)) + 1
    after = brain.parameter_checksum()
    changed = before != after
    if changed and not update.get("applied"):
        raise ValueError("Practice changed native parameters without its issued learner update")
    evidence = {"method": METHOD, "completed": changed, "sameBrain": True, "noCritic": True,
        "architectureChanged": False, "manifestSha256": prepared["manifestSha256"],
        "targetPaths": [name for name, _owner in targets], "sourceParameterSha256": before,
        "finalParameterSha256": after, "discovery": discovery, "rewrites": rewrites,
        "nativeUpdate": update, "creditProof": credit, "creditMethod": "turn-boundary-monte-carlo-reinforce",
        "ordinaryLearningChanged": False, "privateGuidanceExcludedFromTraining": True,
        "originalBrainPublished": False, "improvementEstablished": False}
    if not changed:
        evidence["reason"] = "Practice produced no verified native weight update; the original brain is unchanged."
    return {"mode": METHOD, "steps": int(bool(update.get("applied"))), "promoted": changed,
        "allRequestedWindowsCompleted": True, "practice": evidence}


__all__ = ["METHOD", "prepare_practice", "validate_prepared", "evaluate_practice", "run_practice"]
