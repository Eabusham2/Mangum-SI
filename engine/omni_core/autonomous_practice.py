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
import os
from pathlib import Path
import re
import secrets
import uuid


METHOD = "autonomous-whole-task-practice-v1"
VERSION = 1
OWNER_TASK_VERSION = 2
EXPANDED_TASK_VERSION = 3
_PACK_LIMIT = 65_536
_REFERENCE_LIMIT = 4096
_PACK_REFERENCE_LIMIT = 4 * _PACK_LIMIT
_OWNER_PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]{0,127}):([a-f0-9]{64})\Z")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def public_practice_evidence(value):
    """Keep private verifier cases in evidence files, not worker replies."""
    if type(value) is list:
        return [public_practice_evidence(item) for item in value]
    if type(value) is dict:
        return {key: public_practice_evidence(item) for key, item in value.items() if key != "ownerCase"}
    return value


def _cancel(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Autonomous practice stopped without treating interruption as task failure")


def _fence(brain, text):
    _fence_bytes(brain, (text.encode("utf-8"),))


def _fence_bytes(brain, raw_values, *, exact_only=(), cancelled=None):
    from .unlearning_fence import reject_source, require_brain_source_fence
    fence = require_brain_source_fence(brain)
    allows = None
    if fence is not None and any(row.get("spans") for row in fence["selected"]):
        from .unlearning_replay import literal_span_matcher
        allows = literal_span_matcher(brain, fence, cancelled=cancelled)
    hashes = {}
    for raw in raw_values:
        _cancel(cancelled)
        digest = hashlib.sha256(raw).hexdigest()
        if allows is not None and digest not in hashes:
            try:
                text = raw.decode("utf-8")
            except UnicodeError:
                # Exact bytes still reach the fence; continue scanning
                # valid decoded leaves even if an escaped leaf is invalid.
                pass
            else:
                if not allows(text):
                    raise RuntimeError("Practice cannot retain an excluded text span or an unverified source")
        hashes[digest] = None
    for raw in exact_only:
        _cancel(cancelled)
        hashes[hashlib.sha256(raw).hexdigest()] = None
    if hashes:
        reject_source(brain, hashes=tuple(hashes))
        if require_brain_source_fence(brain) != fence:
            raise RuntimeError("Practice source exclusions changed during verification")


def _fence_owner_case(brain, contract, *, cancelled=None):
    from .autonomous_practice_tasks import owner_practice_hidden_rules, owner_practice_source_bytes
    _fence_bytes(brain, owner_practice_source_bytes(contract, include_hidden_rules=False),
                 exact_only=owner_practice_hidden_rules(contract), cancelled=cancelled)


def require_practice_geometry_independence(prepared, geometry, policy, *, cancelled=None):
    """Reject exact source reuse between practice and registered evaluation.

    Compare frozen raw files, instructions and decoded values, not case IDs:
    renaming a task or placing holdout text inside a JSON string is not an
    independent source. Nothing from the protected benchmark reaches the actor.
    """
    from .autonomous_practice_tasks import _file_source_bytes, owner_practice_source_bytes, practice_contract_for_task
    from .nap_development import _protected

    validate_prepared(prepared)

    def sources(contract, owner):
        if owner:
            yield from owner_practice_source_bytes(contract)
            return
        yield contract.instruction.encode("utf-8")
        for name, raw in (*contract._inputs, *contract._initial_outputs, *contract._expected):
            yield from _file_source_bytes(name, raw)

    with _protected(Path(geometry["root"]), policy, cancelled, registered_geometry=geometry) as (benchmark, hashes):
        if benchmark != geometry["benchmarkSha256"]:
            raise ValueError("Practice no longer has its exact registered evaluation")
        for task in prepared["trainingTasks"]:
            _cancel(cancelled)
            for raw in sources(practice_contract_for_task(task), "ownerCase" in task):
                _cancel(cancelled)
                if hashlib.sha256(raw).hexdigest() in hashes:
                    raise ValueError("Private practice material overlaps registered evaluation; no native update was installed")


def _freeze_owner_pack_files(families, pack_file, brain_root, policy, budget):
    from .autonomous_practice_tasks import PracticeAttempt, _private_workspace_path, _read_owned_bytes, _regular_directory

    # Explicit read-only owner data, not paths provided by the actor. The
    # evolved candidate retains only canonical text, never live path access.
    base = pack_file.parent
    identity = _regular_directory(base)
    reference_bytes = 0

    def freeze(value):
        nonlocal reference_bytes
        if type(value) is str:
            return value
        if (type(value) is not dict or set(value) != {"path", "bytes", "sha256"}
                or not _private_workspace_path(value["path"]) or type(value["bytes"]) is not int
                or not 0 <= value["bytes"] <= _REFERENCE_LIMIT or type(value["sha256"]) is not str
                or re.fullmatch(r"[0-9a-f]{64}", value["sha256"]) is None):
            raise ValueError("Owner practice references need a bounded relative file, byte count, and exact SHA-256")
        path = base / value["path"]
        if path == pack_file or path.is_relative_to(brain_root):
            raise ValueError("Owner practice references cannot read their manifest or the brain's writable storage")
        reference_bytes += value["bytes"]
        if reference_bytes > _PACK_REFERENCE_LIMIT:
            raise ValueError("Owner practice references exceed the complete file budget")
        with ExitStack() as held:
            current, fd, seen = base, None, {}
            for segment in ["", *Path(value["path"]).parts[:-1]]:
                if segment:
                    current /= segment
                stamp = _regular_directory(current)
                if not segment and stamp != identity:
                    raise ValueError("Owner practice reference directory changed")
                fd = PracticeAttempt._open_directory(current, parent_fd=fd)
                if fd is not None:
                    held.callback(os.close, fd)
                    info = os.fstat(fd)
                    if (info.st_dev, info.st_ino) != stamp:
                        raise ValueError("Owner practice reference directory changed")
                seen[current] = stamp
            with _read_owned_bytes(path, policy, maximum_bytes=_REFERENCE_LIMIT, directory_fd=fd) as raw:
                if len(raw) != value["bytes"] or hashlib.sha256(raw).hexdigest() != value["sha256"]:
                    raise ValueError("Owner practice reference differs from its pinned bytes")
                if any(_regular_directory(folder) != stamp for folder, stamp in seen.items()):
                    raise ValueError("Owner practice reference directory changed during read")
                budget.enter_context(policy.reserve_ram(len(raw) * 32, "Owner practice pinned fixture custody"))
                return raw.decode("utf-8")

    def frozen_case(raw):
        if type(raw) is not dict:
            raise ValueError("Owner practice reference case must be a private task object")
        result = dict(raw)
        for field in ("inputs", "initialOutputs", "expectedOutputs"):
            if field not in raw:
                continue
            files = raw[field]
            if type(files) is not dict or len(files) > 12 or any(not _private_workspace_path(name) for name in files):
                raise ValueError("Owner practice reference case needs exact private destination filenames")
            result[field] = {name: freeze(data) for name, data in files.items()}
        if "expectedAnswer" in raw:
            result["expectedAnswer"] = freeze(raw["expectedAnswer"])
        return result

    try:
        return [{"id": family["id"], "training": frozen_case(family["training"]),
                 "holdouts": [frozen_case(case) for case in family["holdouts"]]} for family in families]
    except FileNotFoundError as error:
        raise ValueError("An owner practice pinned reference is missing") from error


def _read_owner_pack(brain, budget):
    from .autonomous_practice_tasks import _json as read_json, _read_owned_bytes
    # A brain's ordinary file tools can write in its owned directory. Only
    # the launch owner's out-of-band pin makes file bytes a verifier source.
    configured = os.environ.get("OMNI_OWNER_PRACTICE_PACK")
    if configured is None:
        return None
    pin = _OWNER_PIN.fullmatch(configured)
    if pin is None:
        raise ValueError("Owner practice launch pin must contain a brain ID and file SHA-256")
    if pin[1] != getattr(brain, "brain_id", None):
        return None
    storage = getattr(brain, "storage_path", None)
    if storage is None:
        raise ValueError("Owner practice needs the selected saved brain directory")
    root = Path(storage).absolute()
    if root.resolve(strict=True) != root:
        raise ValueError("Owner practice requires the selected brain's own directory")
    filename = os.environ.get("OMNI_OWNER_PRACTICE_PACK_PATH")
    if not filename:
        raise ValueError("The launch owner must select an external private practice pack")
    file = Path(filename)
    if not file.is_absolute() or file.parent.resolve(strict=True) != file.parent or file.is_relative_to(root):
        raise ValueError("The pinned practice pack must be an exact external file outside the brain's writable scope")
    try:
        with _read_owned_bytes(file, brain.resource_policy, maximum_bytes=_PACK_LIMIT) as raw:
            if hashlib.sha256(raw).hexdigest() != pin[2]:
                raise ValueError("Owner practice file differs from the launch owner's pinned bytes")
            budget.enter_context(brain.resource_policy.reserve_ram(len(raw) * 32, "Owner practice case and verifier custody"))
            value = read_json(raw)
    except FileNotFoundError as error:
        raise ValueError("The launch owner's pinned practice file is missing") from error
    if (type(value) is not dict or set(value) != {"format", "version", "families"}
            or value["format"] != "omni-owner-practice-pack" or type(value["version"]) is not int or value["version"] not in (1, 2)
            or type(value["families"]) is not list or not 1 <= len(value["families"]) <= 8):
        raise ValueError("Invalid owner practice pack")
    for family in value["families"]:
        if (type(family) is not dict or set(family) != {"id", "training", "holdouts"}
                or type(family["holdouts"]) is not list or len(family["holdouts"]) != 2):
            raise ValueError("Owner practice requires one training and two frozen held-out cases per family")
    return (_freeze_owner_pack_files(value["families"], file, root, brain.resource_policy, budget)
            if value["version"] == 2 else value["families"])


def prepare_practice(brain, *, cancelled=None):
    """Freeze disjoint training/holdout contracts before any candidate update."""
    from .autonomous_practice_tasks import PRACTICE_FAMILIES, create_owner_practice_contract, create_practice_contract
    from .unlearning_fence import require_brain_source_fence
    _cancel(cancelled)
    require_brain_source_fence(brain)
    # These are operation-local practice budgets, not normal response limits.
    # Secrets are host-selected seeds, never supplied by the acting model.
    seeds = set()
    def task(family, case=None, owner=False):
        seed = secrets.randbits(52)
        while seed in seeds:
            seed = secrets.randbits(52)
        seeds.add(seed)
        contract = create_owner_practice_contract(seed, family, case) if owner else create_practice_contract(seed, family=family)
        if owner:
            _fence_owner_case(brain, contract, cancelled=cancelled)
        return {"family": family, "seed": seed, "contractSha256": contract.digest, **({"ownerCase": case} if owner else {})}
    with brain.resource_policy.reserve_ram(262144, "Autonomous practice frozen task manifests"):
        with ExitStack() as owner_budget:
            pack = _read_owner_pack(brain, owner_budget)
            value = {"format": METHOD, "version": OWNER_TASK_VERSION if pack is not None else EXPANDED_TASK_VERSION,
                "trainingTasks": [task(family["id"], family["training"], owner=True) for family in pack]
                    if pack is not None else [task(family) for family in PRACTICE_FAMILIES],
                "holdoutTasks": [task(family["id"], case, owner=True) for family in pack for case in family["holdouts"]]
                    if pack is not None else [task(family) for family in PRACTICE_FAMILIES for _ in range(2)],
                "recipe": {"temperature": 1.0, "gammaTurn": 1.0, "baseline": 0.0,
                    "maxArgumentBytes": 512, "runbookTokens": 384, "reviewTokens": 16,
                    "creditMethod": "turn-boundary-monte-carlo-reinforce", "noCritic": True}}
            _cancel(cancelled)
            value["manifestSha256"] = _sha(value)
            return validate_prepared(value) if pack is not None else value


def validate_prepared(prepared):
    from .autonomous_practice_tasks import LEGACY_PRACTICE_FAMILIES, PRACTICE_FAMILIES, practice_contract_for_task
    if (type(prepared) is not dict or set(prepared) != {"format", "version", "trainingTasks", "holdoutTasks", "recipe", "manifestSha256"}
            or prepared["format"] != METHOD or type(prepared["version"]) is not int
            or prepared["version"] not in (VERSION, OWNER_TASK_VERSION, EXPANDED_TASK_VERSION)
            or prepared["manifestSha256"] != _sha({key: value for key, value in prepared.items() if key != "manifestSha256"})):
        raise ValueError("Practice needs its unchanged host-selected task manifest")
    recipe = prepared["recipe"]
    expected = {"temperature": 1.0, "gammaTurn": 1.0, "baseline": 0.0,
        "maxArgumentBytes": 512, "runbookTokens": 384, "reviewTokens": 16,
        "creditMethod": "turn-boundary-monte-carlo-reinforce", "noCritic": True}
    if (type(recipe) is not dict or recipe != expected
            or any(type(recipe[key]) is not type(value) for key, value in expected.items())):
        raise ValueError("Unknown practice policy/credit recipe")
    owner = prepared["version"] == OWNER_TASK_VERSION
    required_families = LEGACY_PRACTICE_FAMILIES if prepared["version"] == VERSION else PRACTICE_FAMILIES
    training = prepared["trainingTasks"]
    if owner and (type(training) is not list or not 1 <= len(training) <= 8):
        raise ValueError("Practice task coverage changed")
    count = len(training) if owner else len(required_families)
    seen, fixtures, families = set(), set(), set(required_families) if not owner else set()
    expected_keys = {"family", "seed", "contractSha256"} | ({"ownerCase"} if owner else set())
    for category, size in (("trainingTasks", count), ("holdoutTasks", count * 2)):
        rows = prepared[category]
        if type(rows) is not list or len(rows) != size:
            raise ValueError("Practice task coverage changed")
        for row in rows:
            if (type(row) is not dict or set(row) != expected_keys
                    or not owner and row["family"] not in required_families or type(row["seed"]) is not int
                    or not 0 <= row["seed"] < (1 << 52) or row["seed"] in seen):
                raise ValueError("Practice training and holdouts must have distinct frozen seeds")
            seen.add(row["seed"])
            contract = practice_contract_for_task(row)
            if owner:
                if contract.fixture_sha256 in fixtures:
                    raise ValueError("Owner practice training and held-out files must not overlap")
                fixtures.add(contract.fixture_sha256)
                if category == "trainingTasks":
                    if contract.family in families:
                        raise ValueError("Owner practice families must be distinct")
                    families.add(contract.family)
                elif contract.family not in families:
                    raise ValueError("Owner practice holdout has no matching training family")
        if any(sum(row["family"] == family for row in rows) != (1 if category == "trainingTasks" else 2)
               for family in families):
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
    from .autonomous_practice_tasks import practice_contract_for_task, practice_routes, PracticeAttempt
    from .autonomous_practice_policy import PracticePolicySession
    _cancel(cancelled)
    contract = practice_contract_for_task(task)
    if "ownerCase" in task:
        _fence_owner_case(brain, contract, cancelled=cancelled)
    descriptor = contract.public()
    # Verification hashes are custody metadata, not extra prompt baggage or
    # instructions for the acting model. The actual task remains unchanged.
    public = {key: descriptor[key] for key in ("instruction", "maxTurns", "inputFiles", "outputFiles")}
    for key in ("chunkedOutputs", "absentOutputs", "copyOutputs"):
        if key in descriptor:
            public[key] = descriptor[key]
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
        cancelled=cancelled, policy_identity=session.policy_sha256, decision_validator=session.validate_decision,
        source_guard=lambda raw_values: _fence_bytes(brain, raw_values, cancelled=cancelled)))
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
    from .autonomous_practice_policy import practice_policy_source_identity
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
    return {"manifestSha256": prepared["manifestSha256"], "policySha256": practice_policy_source_identity(brain),
        "episodes": episodes, "strictSuccesses": sum(row["strictSuccess"] for row in episodes),
        "complete": True, "parametersUnchanged": True}


def run_practice(brain, directory, prepared, *, learning_rate=None, progress=None, cancelled=None):
    """Complete discovery/rewrite/fresh execution before one native head update."""
    from .autonomous_practice_policy import learn_practice_episodes, select_practice_targets
    from .unlearning_fence import require_brain_source_fence
    validate_prepared(prepared)
    source_fence = require_brain_source_fence(brain)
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
        if require_brain_source_fence(brain) != source_fence:
            raise RuntimeError("Practice source exclusions changed before the native update; discard the stale attempts")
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


__all__ = ["METHOD", "prepare_practice", "validate_prepared", "evaluate_practice", "run_practice", "public_practice_evidence"]
