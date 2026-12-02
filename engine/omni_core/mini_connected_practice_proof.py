"""Cold parameter boundary for whole-task practice on a joined Mini policy."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .mini_connected_layout import is_mini_connected_digest
from .mini_practice_credit import MINI_PRACTICE_TARGET_PATHS


class MiniConnectedPracticePackedUnchanged(ValueError):
    """A master-only update cannot improve the live packed policy."""


def _stamp(label, rows):
    encoded = json.dumps(rows, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(b"omni-mini-connected-practice-owners-v1\0" + label + b"\0" + encoded).hexdigest()


def practice_selected_owner_sha256(region_index, seals):
    if (type(region_index) is not int or region_index < 0 or type(seals) is not dict
            or seals.keys() != set(MINI_PRACTICE_TARGET_PATHS)):
        raise ValueError("Connected Mini practice selected-owner receipt lacks its exact region or decision owners")
    return _stamp(b"selected", [(f"mini-region-{region_index}", name, seals[name]) for name in sorted(seals)])


def verify_practice_owner_change(region_index, original, candidate):
    """Compare real native stream seals read by the cold role verifier.

    The caller verifies the typed plan, actual stream bytes, and controls of
    every role first. This comparison prohibits moving credit into a different
    region, a link, another projection, or a new owner in the same role.
    """
    if type(original) is not dict or type(candidate) is not dict or original.keys() != candidate.keys():
        raise ValueError("Connected Mini practice changed the protected owner groups")
    regions = len(original) - 1
    if (type(region_index) is not int or not 0 <= region_index < regions
            or set(original) != {"links", *(f"mini-region-{index}" for index in range(regions))}):
        raise ValueError("Connected Mini practice requires one exact original region")
    scope = f"mini-region-{region_index}"
    targets = frozenset(MINI_PRACTICE_TARGET_PATHS)
    before, after, protected, changed = {}, {}, [], []
    packed_changed = False
    for role in sorted(original):
        prior, proposed = original[role], candidate[role]
        if type(prior) is not dict or type(proposed) is not dict or prior.keys() != proposed.keys() or not prior:
            raise ValueError("Connected Mini practice changed the protected native owner inventory")
        if role == scope and not targets <= prior.keys():
            raise ValueError("Connected Mini practice lacks the original decision projections")
        for name in sorted(prior):
            if type(name) is not str or not name:
                raise ValueError("Connected Mini practice lost a native owner identity")
            old, new = prior[name], proposed[name]
            for seal in (old, new):
                if (type(seal) is not list or len(seal) != 2 or type(seal[0]) is not int or not 0 <= seal[0] < 1 << 63
                        or type(seal[1]) is not list or not seal[1] or not all(map(is_mini_connected_digest, seal[1]))):
                    raise ValueError("Connected Mini practice lost an exact native stream seal")
            if role != scope or name not in targets:
                if old != new:
                    raise ValueError("Connected Mini practice changed a protected link or non-target owner")
                protected.append((role, name, old))
                continue
            if len(old[1]) != len(new[1]) or len(old[1]) not in (2, 3):
                raise ValueError("Connected Mini practice changed a decision owner's native stream layout")
            before[name] = old
            after[name] = new
            if old == new:
                continue
            if new[0] != old[0] + 1 or old[1][1] == new[1][1]:
                raise ValueError("Connected Mini practice requires one actual native master publication per changed owner")
            changed.append(name)
            packed_changed |= old[1][0] != new[1][0] or len(old[1]) == 3 and old[1][2] != new[1][2]
    if not packed_changed:
        raise MiniConnectedPracticePackedUnchanged("Connected Mini practice did not change an actual packed decision projection")
    return {"selectedRegion": region_index, "selectedBeforeSha256": practice_selected_owner_sha256(region_index, before),
        "selectedAfterSha256": practice_selected_owner_sha256(region_index, after), "protectedSha256": _stamp(b"protected", protected),
        "changedOwners": changed}


def verify_practice_task_result(directory, prepared, training, original, evaluated, *, owner_change,
                                selected_layouts, parent_parameter_sha256, candidate_parameter_sha256,
                                policy, cancelled=None):
    """Re-evaluate recorded private effects, not the learner's own scores.

    `owner_change` comes from the original and prospective native role files;
    `selected_layouts` comes from the retained region's original constructor.
    """
    from .autonomous_practice import validate_prepared
    from .autonomous_practice_proof import _training, verify_practice_evaluation_files
    from .evolution import _practice_evaluation_checks

    validate_prepared(prepared)
    before_evaluation = verify_practice_evaluation_files(prepared, original, evidence_directory=directory,
        resource_policy=policy, cancelled=cancelled)
    after_evaluation = verify_practice_evaluation_files(prepared, evaluated, evidence_directory=directory,
        resource_policy=policy, cancelled=cancelled)
    if before_evaluation is not True or after_evaluation is not True or not all(
            _practice_evaluation_checks(prepared, original, evaluated).values()):
        raise ValueError("Connected Mini practice did not preserve and improve independent whole-task outcomes")
    if (not is_mini_connected_digest(parent_parameter_sha256) or not is_mini_connected_digest(candidate_parameter_sha256)
            or parent_parameter_sha256 == candidate_parameter_sha256 or original["policySha256"] == evaluated["policySha256"]):
        raise ValueError("Connected Mini practice did not use a distinct candidate native policy")
    if type(selected_layouts) is not dict or selected_layouts.keys() != set(MINI_PRACTICE_TARGET_PATHS):
        raise ValueError("Connected Mini practice lacks its exact original decision layout")
    region = owner_change["selectedRegion"]
    targets, owners = [], []
    for name, (layout, bias) in sorted(selected_layouts.items()):
        path = f"decoder.regions.{region}.{name}"
        targets.append({"path": path, "family": "mini-connected", "rows": layout.rows, "columns": layout.cols, "bias": bias})
        owners.append({"name": path, "shape": [layout.rows, layout.cols], "bias": bias, "family": "mini-connected"})
    state = {"family": "mini-connected", "targets": targets, "selectedOwners": owners,
        "selectedParameterSha256": owner_change["selectedBeforeSha256"]}
    baseline = {"prepared": prepared, "nativeState": state, "parentParameterSha256": parent_parameter_sha256,
        "policySourceSha256": original["policySha256"]}
    verified = _training(training, baseline, directory, policy)
    practice = training["practice"]
    if (practice["finalParameterSha256"] != candidate_parameter_sha256
            or practice["nativeUpdate"]["afterSelectedSha256"] != owner_change["selectedAfterSha256"]):
        raise ValueError("Connected Mini practice proof differs from the actual installed native bytes")
    attempts = [*practice["discovery"], *(row["freshExecution"] for row in practice["rewrites"] if row["reviewAccepted"]),
        *original["episodes"], *evaluated["episodes"]]
    paths = {row["attemptPath"] for row in attempts}
    if len(paths) != len(attempts) or len({row["attemptId"] for row in attempts}) != len(attempts):
        raise ValueError("Connected Mini practice reused a training or held-out execution")
    return verified, paths


def retained_practice_layouts(engine, region, policy):
    """Derive decision layouts from the original retained Mini, never the proposal."""
    from .mini_connected_application import _STAGE
    from .mini_connected_sources import _record
    from .mini_native_architecture import mini_factor_layouts, validate_mini_native_architecture

    with _record(Path(engine) / _STAGE / region["path"], "brain.json", policy) as (saved, digest):
        if digest != region["rootSha256"] or saved["brain_id"] != region["sourceId"]:
            raise ValueError("Connected Mini practice lost the original retained region")
        original = validate_mini_native_architecture(saved["config"]["native_architecture"])
        if original["sha256"] != region["nativeArchitectureSha256"]:
            raise ValueError("Connected Mini practice lost the original regional constructor")
        plan = original["constructorPlan"]
        layouts = mini_factor_layouts(plan, original["runtimeProfile"])
        biases = {row["qualifiedName"]: row["bias"] for row in plan["owners"]}
        if not set(MINI_PRACTICE_TARGET_PATHS) <= layouts.keys():
            raise ValueError("Connected Mini practice needs its original LittleBit decision owners")
        return {name: (layouts[name], biases[name]) for name in MINI_PRACTICE_TARGET_PATHS}


def verify_practice_checkpoint_role(path, layouts, expected_owners, expected_plan, policy, cancelled=None):
    """Audit actual packed/master agreement in an authenticated regional core."""
    from .mini_factor_installation import _native_core_rows

    _sha, rows, (plan, _controls) = _native_core_rows(Path(path), policy, cancelled, selected_layouts=layouts)
    observed = {name: [revision, [digest for _field, digest in streams]] for name, (revision, streams) in rows.items()}
    if observed != expected_owners or plan != expected_plan:
        raise ValueError("Connected Mini practice checkpoint differs from the verified regional owner ledger")
