"""Cold install/recovery of one evaluated same-owner format-9 Nap learner.

Only the selected bank and regional roles can move. Original controller and
application data never move, and the old exact Root remains independently
recoverable. This module never starts, unloads or grants a Worker.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from .brain_lease import BrainOwnerLease
from .joint_generation import _fsync_directory, _write_fsynced
from .mini_connected_application import (_STAGE, _regional_file, _storage, _validate_root, _verify_regional_overlays)
from .mini_connected_application_state import verify_application_state
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id, validate_mini_connected_architecture
from .mini_connected_nap_candidate import (_ID, _NAMESPACE as _CANDIDATES, _FILES, _MANIFEST, _PROPOSED, _directory,
    _read_nap_candidate, _wire)
from .mini_connected_nap_evaluation import _open_nap_evidence
from .mini_connected_pair_rebind import _copy_member
from .mini_connected_sources import _MANIFEST as _SOURCES, _record, verify_mini_connected_sources
from .mini_creation_origin import _owned_file
from .offload import ResourcePolicy
from .unlearning_fence import require_snapshot_source_fence


_SELECTION = "omni-mini-connected-nap-install-selection"
_ATTEMPT = "omni-mini-connected-nap-install-attempt"
_RESULT = "omni-mini-connected-nap-installation"
_RECOVERY = "omni-mini-connected-nap-install-recovery"
_INSTALLS = "mini-connected-nap-installations"
_FACTOR_CANDIDATES = "mini-connected-factor-candidates"
_FACTOR_INSTALLS = "mini-connected-factor-installations"
_FACTOR_SELECTION = "omni-mini-connected-factor-install-selection"
_BEFORE = "original-root.json"
_OPERATION = re.compile(r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}")
_CANDIDATE_JOB = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_DIGEST_KEYS = {"manifestSha256", "architectureSha256", "evaluationSha256", "learnerSha256", "sharedStateSha256", "selectionSha256"}
_KEYS = {"format", "version", "brainId", "candidateId", "operationId", "operation", "candidateOperationId",
    "promotionOperationId", "before", "after", *_DIGEST_KEYS}
_WINDOW = 65536


class MiniConnectedNapInstallationUncertain(RuntimeError):
    """Retain both cohorts; recover only with the original exact attempt."""


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Connected Mini Nap stopped before the next cold boundary")


def _valid(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _hash(value):
    return sha256(_wire(value)).hexdigest()


def _file_stamp(root, relative):
    path = _owned_file(root, relative)
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, "st_file_attributes", 0) & 0x400
            or info.st_dev != root.lstat().st_dev or path.resolve(strict=True) != path):
        raise ValueError("Connected Mini Nap requires a singly owned same-volume immutable file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _sealed_file(root, relative, policy, cancelled):
    before = _file_stamp(root, relative)
    receipt = _regional_file(root, relative, policy, cancelled)
    if _file_stamp(root, relative) != before or receipt["bytes"] != before[2]:
        raise ValueError("Connected Mini Nap immutable file changed during verification")
    return receipt


def _scope(storage, brain_id, candidate_id, manifest_sha, operation_id, operation, policy, cancelled, *, factor=False):
    value = Path(storage)
    if (type(policy) is not ResourcePolicy or not is_mini_connected_id(brain_id) or value.name != brain_id
            or value != value.resolve(strict=True) or not _valid(_ID, candidate_id) or not is_mini_connected_digest(manifest_sha)
            or not _valid(_OPERATION, operation_id) or operation not in ("promote", "rollback")
            or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini Nap requires its exact original saved operation and resource policy")
    _check(cancelled)
    engine = _storage(value)
    if policy.probe_path.resolve(strict=True) != engine:
        raise ValueError("Connected Mini Nap cannot use another volume owner or resource payer")
    device = engine.lstat().st_dev
    bucket = engine / (_FACTOR_INSTALLS if factor else _INSTALLS)
    journal = bucket / candidate_id
    candidates = engine / (_FACTOR_CANDIDATES if factor else _CANDIDATES)
    for path in (engine, candidates, candidates / candidate_id):
        _directory(path, device)
    for path in (bucket, journal):
        if os.path.lexists(path):
            _directory(path, device)
    return engine, candidates / candidate_id, journal


def _checked(selection):
    factor = type(selection) is dict and selection.get("format") == _FACTOR_SELECTION
    keys = (_KEYS - {"learnerSha256"}) | {"patchSha256"} if factor else _KEYS
    digests = (_DIGEST_KEYS - {"learnerSha256"}) | {"patchSha256"} if factor else _DIGEST_KEYS
    if type(selection) is dict and not factor and "practiceManifestSha256" in selection:
        keys = keys | {"practiceManifestSha256"}
        digests = digests | {"practiceManifestSha256"}
    if (type(selection) is not dict or set(selection) != keys or selection["format"] not in (_SELECTION, _FACTOR_SELECTION)
            or type(selection["version"]) is not int or selection["version"] != 1 or not is_mini_connected_id(selection["brainId"])
            or not _valid(_ID, selection["candidateId"]) or not _valid(_OPERATION, selection["operationId"])
            or not _valid(_CANDIDATE_JOB, selection["candidateOperationId"]) or selection["operation"] not in ("promote", "rollback")
            or (selection["promotionOperationId"] is not None if selection["operation"] == "promote"
                else not _valid(_OPERATION, selection["promotionOperationId"]) or selection["promotionOperationId"] == selection["operationId"])
            or any(not is_mini_connected_digest(selection[key]) for key in digests)):
        raise ValueError("Connected Mini installation selection is not its closed same-owner form")
    for side in (selection["before"], selection["after"]):
        if type(side) is not dict or set(side) != {"rootSha256", "parameterSha256"} or not all(map(is_mini_connected_digest, side.values())):
            raise ValueError("Connected Mini Nap selection lacks exact Root and parameter bindings")
    if (any(selection["before"][key] == selection["after"][key] for key in selection["before"])
            or _hash({key: value for key, value in selection.items() if key != "selectionSha256"}) != selection["selectionSha256"]):
        raise ValueError("Connected Mini Nap selection changed its distinct immutable state pair")
    return selection


def _selected_roles(engine, root, architecture, policy, cancelled):
    receipt = _validate_root(root, engine.parent.name)
    if (root["architectureSha256"] != architecture["sha256"] or "connectedExecution" in root
            or "applicationState" not in root or "napEvaluation" not in root):
        raise ValueError("Connected Mini Nap requires its unchanged graph, application and protected data, without a retained turn")
    require_snapshot_source_fence(engine.parent.name, root, engine, policy=policy)
    expected = {key: receipt[key] for key in ("path", "bytes", "sha256")}
    if _sealed_file(engine, receipt["path"], policy, cancelled) != expected:
        raise ValueError("Connected Mini Nap selected link role changed")
    _verify_regional_overlays(engine, architecture, root.get("selectedRegions", []), policy, cancelled)
    for region in root.get("selectedRegions", []):
        for key in ("core", "activity"):
            _file_stamp(engine, region[key]["path"])
    verify_application_state(engine, root["applicationState"], policy, cancelled)
    for role in root["applicationState"].values():
        _file_stamp(engine, role["path"])


def _intent(engine, selection, stamp, policy):
    if not is_mini_connected_digest(stamp):
        raise PermissionError("Connected Mini Nap needs its exact persisted Self-improvement approval")
    path = f"operational-tool-intents/{selection['operationId']}.json"
    arguments = {"candidateId": selection["candidateId"], "selectionSha256": selection["selectionSha256"]}
    argument_sha = sha256(json.dumps(arguments, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    fields = {"format", "formatVersion", "state", "id", "brainId", "requestId", "toolId", "action", "startedAt",
        "permission", "permissionRevision", "argumentKeys", "argumentSha256", "rawArgumentValuesRetained"}
    before = _file_stamp(engine, path)
    with _record(engine, path, policy) as (value, actual):
        if (actual != stamp or set(value) != fields or value["format"] != "omni-authorized-tool-intent"
                or type(value["formatVersion"]) is not int or value["formatVersion"] != 1 or value["state"] != "authorized-before-side-effects"
                or value["id"] != selection["operationId"] or value["requestId"] != selection["operationId"]
                or value["brainId"] != selection["brainId"]
                or value["toolId"] != ("brain.weights" if selection["format"] == _FACTOR_SELECTION else "source.self-modify")
                or value["action"] != selection["operation"] or value["permission"] not in ("ask", "auto", "full")
                or type(value["permissionRevision"]) is not str or not value["permissionRevision"]
                or value["argumentKeys"] != sorted(arguments) or value["argumentSha256"] != argument_sha
                or value["rawArgumentValuesRetained"] is not False):
            raise PermissionError("Connected Mini Nap cannot borrow another tool, candidate or approval")
    if _file_stamp(engine, path) != before:
        raise PermissionError("Connected Mini Nap approval changed before its exact use")


def _receipt(selection, intent_sha):
    factor = selection["format"] == _FACTOR_SELECTION
    value = {"format": "omni-mini-connected-factor-installation" if factor else _RESULT,
        "version": 1, "committed": True, "intentSha256": intent_sha,
        **{key: selection[key] for key in ("brainId", "candidateId", "operationId", "operation", "selectionSha256",
            "manifestSha256", "evaluationSha256", "patchSha256" if factor else "learnerSha256", "sharedStateSha256", "before", "after")}}
    return {**value, "receiptSha256": _hash(value)}


def _optional(journal, name, policy):
    if not os.path.lexists(journal / name):
        return None
    before = _file_stamp(journal, name)
    with _record(journal, name, policy) as (body, _):
        if _file_stamp(journal, name) != before:
            raise ValueError("Connected Mini Nap private installation evidence changed")
    return body


def _attempt(selection, stamp):
    return {"format": "omni-mini-connected-factor-install-attempt" if selection["format"] == _FACTOR_SELECTION else _ATTEMPT,
        "version": 1, "selection": selection, "intentSha256": stamp}


def _seal_selection(manifest, original, original_sha, proposed_sha, manifest_sha, operation_id, operation, promoted_by=None, *, factor=False):
    old = {"rootSha256": original_sha, "parameterSha256": manifest["baseParameterChecksum" if factor else "originalParameterSha256"]}
    new = {"rootSha256": proposed_sha, "parameterSha256": manifest["candidateParameterChecksum" if factor else "candidateParameterSha256"]}
    evidence = "patchSha256" if factor else "learnerSha256"
    body = {"format": _FACTOR_SELECTION if factor else _SELECTION, "version": 1, "brainId": manifest["brainId"], "candidateId": manifest["candidateId"],
        "operationId": operation_id, "operation": operation, "candidateOperationId": manifest["operationId"],
        "manifestSha256": manifest_sha, "architectureSha256": manifest["architectureSha256"], "evaluationSha256": manifest["evaluationSha256"],
        evidence: manifest[evidence], "promotionOperationId": promoted_by,
        "sharedStateSha256": _hash({key: value for key, value in original.items() if key != "selectedRegions"
            and (factor or key != "selectedLinkBank") and ("depthAdditions" not in manifest or key != "depthGrowth")
            and ("expertAdditions" not in manifest or key != "expertGrowth")
            and ("routerAdditions" not in manifest or key != "routerGrowth")}),
        "before": old if operation == "promote" else new, "after": new if operation == "promote" else old}
    if not factor and "practiceManifestSha256" in manifest:
        body["practiceManifestSha256"] = manifest["practiceManifestSha256"]
    return _checked({**body, "selectionSha256": _hash(body)})


@contextmanager
def _review(storage, brain_id, candidate_id, manifest_sha, operation_id, operation, policy, cancelled, *, factor=False):
    engine, artifact, journal = _scope(storage, brain_id, candidate_id, manifest_sha, operation_id, operation, policy, cancelled, factor=factor)
    with ExitStack() as opened:
        _file_stamp(engine, "brain.json")
        current, current_sha = opened.enter_context(_record(engine, "brain.json", policy))
        born, _ = opened.enter_context(_record(engine / _STAGE, _SOURCES, policy))
        architecture = validate_mini_connected_architecture(born)
        if architecture["graphId"] != brain_id:
            raise ValueError("Connected Mini Nap cannot use another retained graph")
        has_archive = os.path.lexists(journal / _BEFORE)
        if has_archive:
            original_path = journal, _BEFORE
            _file_stamp(journal, _BEFORE)
            original, original_sha = opened.enter_context(_record(journal, _BEFORE, policy))
        else:
            original, original_sha, original_path = current, current_sha, (engine, "brain.json")
        verify_mini_connected_sources(engine / _STAGE, architecture["sha256"], policy=policy, cancelled=cancelled)
        _selected_roles(engine, current, architecture, policy, cancelled)
        with _open_nap_evidence(storage, brain_id, policy, expected_root_sha256=current_sha, cancelled=cancelled) as evidence:
            if evidence is None:
                raise ValueError("Connected Mini installation needs its registered evaluation")
            if factor:
                from .mini_connected_factor_candidate import _read_mini_connected_factor_candidate
                manifest, _proposed, proposed_sha = _read_mini_connected_factor_candidate(
                    engine, original, original_sha, architecture, artifact, manifest_sha, policy, cancelled=cancelled)
            else:
                manifest, proposed_sha = _read_nap_candidate(engine, original, architecture, artifact, manifest_sha,
                    policy, cancelled, registered_geometry=evidence.geometry, rollback=operation == "rollback")
            if manifest["rootSha256" if factor else "originalRootSha256"] != original_sha or current_sha not in (original_sha, proposed_sha):
                raise ValueError("Connected Mini Nap preparation is stale or its independent original Root is missing")
            if (manifest["benchmarkSha256"] != evidence.geometry["benchmarkSha256"]
                    or manifest["developmentSha256"] != evidence.development["developmentSha256"]):
                raise ValueError("Connected Mini Nap cannot substitute its final/development registration")
            promoted_by = None
            if operation == "rollback":
                promote = _optional(journal, "promote-attempt.json", policy)
                recorded = _optional(journal, "promote-receipt.json", policy)
                if (not has_archive or type(promote) is not dict or set(promote) != {"format", "version", "selection", "intentSha256"}
                        or type(promote["selection"]) is not dict or not _valid(_OPERATION, promote["selection"].get("operationId"))):
                    raise ValueError("Connected Mini Nap rollback needs its original recorded promotion and exact raw before Root")
                promoted_by = promote["selection"]["operationId"]
                selected = _seal_selection(manifest, original, original_sha, proposed_sha, manifest_sha, promoted_by, "promote", factor=factor)
                if promote != _attempt(selected, promote["intentSha256"]) or recorded != _receipt(selected, promote["intentSha256"]):
                    raise ValueError("Connected Mini Nap rollback cannot borrow a pending or unrelated promotion")
                _intent(engine, selected, promote["intentSha256"], policy)
                _selected_roles(engine, original, architecture, policy, cancelled)
            selection = _seal_selection(manifest, original, original_sha, proposed_sha, manifest_sha, operation_id, operation, promoted_by, factor=factor)
            yield engine, artifact, journal, current_sha, original_path, architecture, manifest["files"], selection


def prepare_mini_connected_nap_selection(storage, brain_id, candidate_id, manifest_sha256, operation_id, operation, *, policy, cancelled=None):
    """Read-only reviewed before/after DATA, never install authority."""
    return _prepare_selection(storage, brain_id, candidate_id, manifest_sha256, operation_id, operation, policy, cancelled, factor=False)


def prepare_mini_connected_factor_selection(storage, brain_id, candidate_id, manifest_sha256, operation_id, operation, *, policy, cancelled=None):
    """Read-only review of one registered and independently verified factor edit."""
    return _prepare_selection(storage, brain_id, candidate_id, manifest_sha256, operation_id, operation, policy, cancelled, factor=True)


def _prepare_selection(storage, brain_id, candidate_id, manifest_sha256, operation_id, operation, policy, cancelled, *, factor):
    with _review(storage, brain_id, candidate_id, manifest_sha256, operation_id, operation, policy, cancelled, factor=factor) as proof:
        _engine, _artifact, journal, current, _original, _architecture, _files, selection = proof
        old_attempt = _optional(journal, operation + "-attempt.json", policy)
        completed = _optional(journal, operation + "-receipt.json", policy)
        if (current != selection["before"]["rootSha256"] or completed is not None
                or old_attempt is not None and old_attempt.get("selection") != selection):
            raise ValueError("Connected Mini Nap can only review the current exact uncommitted operation")
        return selection


def _cold(lease, storage, engine, require_cold):
    if type(lease) is not BrainOwnerLease or lease.storage_path != Path(storage) or not callable(require_cold):
        raise PermissionError("Connected Mini Nap needs its actual new exclusive cold owner and lifecycle fence")
    require_cold()
    lease.assert_exclusive()
    with os.scandir(engine) as entries:
        if any(entry.name.startswith(".mini-connected-live-") for entry in entries):
            raise PermissionError("Connected Mini Nap cannot borrow an unretired warm native runtime")


def _move_new(source, target):
    # All writers of this exact same-owner namespace hold the original OS
    # lease. Rename the fully flushed file once; no extra hard-link alias can
    # survive a power loss between publication and retirement of a temp name.
    if os.path.lexists(target):
        raise FileExistsError("Connected Mini Nap cannot replace an existing immutable path")
    os.rename(source, target)


def _exclusive_json(directory, name, body, policy):
    existing = _optional(directory, name, policy)
    if existing is not None:
        if existing != body:
            raise ValueError("Connected Mini Nap journal cannot be replaced by a new attempt")
        _fsync_directory(directory)
        return
    raw = _wire(body)
    policy.require_disk(len(raw) + _WINDOW, "Connected Mini Nap exact installation journal")
    # Publish a fully flushed exclusive file; an interrupted attempt never
    # becomes a partial JSON record.
    with tempfile.TemporaryDirectory(prefix=".nap-install-journal-", dir=directory) as owned:
        stage = Path(owned) / name
        _write_fsynced(stage, raw)
        _move_new(stage, directory / name)
    if _optional(directory, name, policy) != body:
        raise ValueError("Connected Mini Nap installation journal was not durably selected")
    _fsync_directory(directory)


def _copy_owned(source, target, receipt, policy, cancelled, *, as_name=None):
    relative = receipt["path"] if as_name is None else as_name
    expected = {**receipt, "path": relative}
    output = target / relative
    root = target
    device = _directory(root, root.lstat().st_dev).st_dev
    for part in Path(relative).parts[:-1]:
        root = root / part
        root.mkdir(mode=0o700, exist_ok=True)
        _directory(root, device)
        _fsync_directory(root.parent)
    source_stamp = _file_stamp(source, receipt["path"])
    if source_stamp[0] != device or source_stamp[2] != receipt["bytes"]:
        raise ValueError("Connected Mini Nap cannot borrow linked or different-volume prepared member")
    if not os.path.lexists(output):
        with tempfile.TemporaryDirectory(prefix=".nap-role-", dir=output.parent) as owned:
            stage = Path(owned)
            _copy_member(source, stage, receipt, policy, cancelled, as_name=output.name)
            _check(cancelled)
            _move_new(stage / output.name, output)
    # Interrupted promotion may have already copied this exact path. It is
    # reused only as an exact sealed immutable file, never replaced.
    if (_sealed_file(target, relative, policy, cancelled) != expected
            or _file_stamp(source, receipt["path"]) != source_stamp):
        raise ValueError("Connected Mini Nap live immutable destination lost its exact selected bytes")
    _fsync_directory(output.parent)


def _ack(receipt, *, duplicate):
    promote = receipt["operation"] == "promote"
    return {"brainId": receipt["brainId"], "candidateId": receipt["candidateId"], "operationId": receipt["operationId"],
        "promoted" if promote else "rolledBack": True,
        "candidateType": "weights" if receipt["format"] == "omni-mini-connected-factor-installation" else "neural", "installed": True,
        "rollbackAvailable": promote, "reloadRequired": True, "duplicate": duplicate, "nativeInstallation": receipt}


def _review_exact(storage, selected, policy, cancelled):
    return _review(storage, selected["brainId"], selected["candidateId"], selected["manifestSha256"],
        selected["operationId"], selected["operation"], policy, cancelled, factor=selected["format"] == _FACTOR_SELECTION)


def _observed(lease, storage, engine, selection, require_cold, policy):
    _cold(lease, storage, engine, require_cold)
    witness = _file_stamp(engine, "brain.json")
    with _record(engine, "brain.json", policy) as (_root, digest):
        if _file_stamp(engine, "brain.json") != witness:
            raise ValueError("Connected Mini Nap selected Root changed during recovery")
        if digest == selection["before"]["rootSha256"]:
            return "before"
        if digest == selection["after"]["rootSha256"]:
            return "after"
        return "unknown"


def install_mini_connected_nap_selection(lease, storage, selection, intent_sha, *, policy, require_cold, cancelled=None):
    if _checked(selection)["format"] != _SELECTION:
        raise ValueError("Nap cannot install a factor candidate")
    return _install_selection(lease, storage, selection, intent_sha, policy=policy, require_cold=require_cold, cancelled=cancelled)


def install_mini_connected_factor_selection(lease, storage, selection, intent_sha, *, policy, require_cold, cancelled=None):
    if _checked(selection)["format"] != _FACTOR_SELECTION:
        raise ValueError("Factor installation cannot use a Nap candidate")
    return _install_selection(lease, storage, selection, intent_sha, policy=policy, require_cold=require_cold, cancelled=cancelled)


def _install_selection(lease, storage, selection, intent_sha, *, policy, require_cold, cancelled=None):
    """Install only an independently reviewed and exactly authorized cold Root."""
    selected = _checked(selection)
    engine, _artifact, journal = _scope(storage, selected["brainId"], selected["candidateId"], selected["manifestSha256"],
        selected["operationId"], selected["operation"], policy, cancelled, factor=selected["format"] == _FACTOR_SELECTION)
    _cold(lease, storage, engine, require_cold)
    _intent(engine, selected, intent_sha, policy)
    attempt_name, receipt_name = (selected["operation"] + suffix for suffix in ("-attempt.json", "-receipt.json"))
    attempt, result = _attempt(selected, intent_sha), _receipt(selected, intent_sha)
    disposition = _observed(lease, storage, engine, selected, require_cold, policy)
    if disposition == "after":
        return _reconcile_selection(lease, storage, selected, intent_sha, policy=policy,
            require_cold=require_cold, cancelled=cancelled)["result"]
    if disposition != "before":
        if _optional(journal, attempt_name, policy) == attempt:
            raise MiniConnectedNapInstallationUncertain("Connected Mini Nap original attempted Root is no longer known")
        raise ValueError("Connected Mini Nap requires its exact original selected Root")
    renamed = False
    try:
        if _optional(journal, receipt_name, policy) is not None:
            raise MiniConnectedNapInstallationUncertain("This Connected Mini Nap operation was already selected and superseded")
        with tempfile.TemporaryDirectory(prefix=".nap-root-last-", dir=engine) as root_stage:
            with _review_exact(storage, selected, policy, cancelled) as proof:
                _engine, artifact, _journal, current, original, architecture, files, reviewed = proof
                if reviewed != selected or current != selected["before"]["rootSha256"]:
                    raise ValueError("Connected Mini Nap selection changed since approval or runtime retirement")
                held = _optional(journal, attempt_name, policy)
                if held is not None and held != attempt:
                    raise ValueError("Connected Mini Nap only retries its one original installation attempt")
                for path in (journal.parent, journal):
                    path.mkdir(mode=0o700, exist_ok=True)
                    _directory(path, engine.lstat().st_dev)
                    _fsync_directory(path.parent)
                original_receipt = _sealed_file(*original, policy, cancelled)
                original_sha = selected["before" if selected["operation"] == "promote" else "after"]["rootSha256"]
                if original_receipt["sha256"] != original_sha:
                    raise ValueError("Connected Mini Nap lost the actual rollback bytes")
                _copy_owned(original[0], journal, original_receipt, policy, cancelled, as_name=_BEFORE)
                _exclusive_json(journal, attempt_name, attempt, policy)
                next_source, next_name = (artifact, _PROPOSED) if selected["operation"] == "promote" else (journal, _BEFORE)
                next_root = _sealed_file(next_source, next_name, policy, cancelled)
                if next_root["sha256"] != selected["after"]["rootSha256"]:
                    raise ValueError("Connected Mini Nap candidate Root changed before its exact install")
                if selected["operation"] == "promote":
                    total = sum(row["bytes"] for row in files if not os.path.lexists(engine / row["path"]))
                    policy.require_disk(total + next_root["bytes"] + _WINDOW, "Connected Mini Nap immutable role installation")
                    for row in files:
                        _copy_owned(artifact / _FILES, engine, row, policy, cancelled)
                stage = Path(root_stage)
                _copy_member(next_source, stage, next_root, policy, cancelled, as_name="brain.json")
                with _record(stage, "brain.json", policy) as (replacement, stamp):
                    if stamp != selected["after"]["rootSha256"]:
                        raise ValueError("Connected Mini Nap prepared Root bytes changed")
                    _selected_roles(engine, replacement, architecture, policy, cancelled)
            # The authenticated old Root handle has now closed. Last exact
            # lifecycle, intent, attempt and Root check before the rename.
            _intent(engine, selected, intent_sha, policy)
            if (_optional(journal, attempt_name, policy) != attempt
                    or _sealed_file(artifact, _MANIFEST, policy, cancelled)["sha256"] != selected["manifestSha256"]
                    or _observed(lease, storage, engine, selected, require_cold, policy) != "before"):
                raise ValueError("Connected Mini Nap lost its original Root-last operands")
            _check(cancelled)
            lease.assert_exclusive()
            os.replace(stage / "brain.json", engine / "brain.json")
            renamed = True
            _fsync_directory(engine)
        # Cancellation after replacement is not rollback; verify actual bytes
        # and finish only the deterministic receipt for that commit.
        with _review_exact(storage, selected, policy, None) as proof:
            if proof[3] != selected["after"]["rootSha256"] or proof[-1] != selected:
                raise MiniConnectedNapInstallationUncertain("Connected Mini Nap selected Root was not exactly observed")
        _cold(lease, storage, engine, require_cold)
        _exclusive_json(journal, receipt_name, result, policy)
        return _ack(result, duplicate=False)
    except BaseException as error:
        try:
            disposition = _observed(lease, storage, engine, selected, require_cold, policy)
        except BaseException as uncertain:
            raise MiniConnectedNapInstallationUncertain("Connected Mini Nap cannot establish its selected Root; retain both generations") from uncertain
        if renamed or disposition != "before":
            raise MiniConnectedNapInstallationUncertain("Connected Mini Nap may have selected its new Root; reconcile the exact attempt") from error
        # Safe old Root. Complete/partial unselected files are never recycled
        # by guessing; only exact immutable destinations can be reused.
        raise


def reconcile_mini_connected_nap_selection(lease, storage, selection, intent_sha, *, policy, require_cold, cancelled=None):
    if _checked(selection)["format"] != _SELECTION:
        raise ValueError("Nap cannot recover a factor candidate")
    return _reconcile_selection(lease, storage, selection, intent_sha, policy=policy, require_cold=require_cold, cancelled=cancelled)


def reconcile_mini_connected_factor_selection(lease, storage, selection, intent_sha, *, policy, require_cold, cancelled=None):
    if _checked(selection)["format"] != _FACTOR_SELECTION:
        raise ValueError("Factor recovery cannot use a Nap candidate")
    return _reconcile_selection(lease, storage, selection, intent_sha, policy=policy, require_cold=require_cold, cancelled=cancelled)


def _reconcile_selection(lease, storage, selection, intent_sha, *, policy, require_cold, cancelled=None):
    """Recover only a disposition/receipt; never replay a Root replacement."""
    selected = _checked(selection)
    factor = selected["format"] == _FACTOR_SELECTION
    engine, _artifact, journal = _scope(storage, selected["brainId"], selected["candidateId"], selected["manifestSha256"],
        selected["operationId"], selected["operation"], policy, cancelled, factor=factor)
    _cold(lease, storage, engine, require_cold)
    _intent(engine, selected, intent_sha, policy)
    attempt_name, receipt_name = (selected["operation"] + suffix for suffix in ("-attempt.json", "-receipt.json"))
    original, result = _attempt(selected, intent_sha), _receipt(selected, intent_sha)
    identity = {"format": "omni-mini-connected-factor-install-recovery" if factor else _RECOVERY, "version": 1,
        **{key: selected[key] for key in ("brainId", "candidateId", "operationId", "selectionSha256")}}
    try:
        attempted = _optional(journal, attempt_name, policy)
        recorded = _optional(journal, receipt_name, policy)
        if attempted is not None and attempted != original or recorded is not None and recorded != result:
            raise ValueError("Connected Mini Nap recovery cannot borrow a different original attempt")
        with _review_exact(storage, selected, policy, cancelled) as proof:
            if proof[-1] != selected:
                raise ValueError("Connected Mini Nap recovery lost its original proposal")
        current = _observed(lease, storage, engine, selected, require_cold, policy)
        if current == "before" and recorded is None:
            return {**identity, "status": "uncommitted"}
        if current != "after" or attempted is None:
            raise ValueError("Connected Mini Nap recovery cannot prove the requested Root fate")
        _check(cancelled)
        _fsync_directory(engine)
        _exclusive_json(journal, receipt_name, result, policy)
        return {**identity, "status": "committed", "result": _ack(result, duplicate=True)}
    except InterruptedError:
        raise
    except BaseException as error:
        raise MiniConnectedNapInstallationUncertain("Connected Mini Nap recovery retained the original operation and both Root candidates") from error


def require_mini_connected_nap_release(brain, lease, selection, *, cancelled=None):
    """Check the actual warm owner before the existing no-save Unload retires it."""
    from .mini_connected_nap_release import require_mini_connected_nap_release as verify

    return verify(brain, lease, selection, cancelled=cancelled)


__all__ = ["MiniConnectedNapInstallationUncertain", "prepare_mini_connected_nap_selection", "require_mini_connected_nap_release",
    "install_mini_connected_nap_selection", "reconcile_mini_connected_nap_selection", "prepare_mini_connected_factor_selection",
    "install_mini_connected_factor_selection", "reconcile_mini_connected_factor_selection"]
