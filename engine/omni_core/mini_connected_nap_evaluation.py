"""Same-owner format-9 registration of stock Nap development and holdouts.

Only the actual mounted writer can select a new metadata-only Root. A cold
reader rederives the complete stock manifest/file/index closure. Nothing
opens a model, authorizes promotion or rewrites learned/application roles.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import uuid

from .mini_connected_layout import is_mini_connected_digest, validate_mini_connected_architecture
from .nap_development import (MANIFEST_PATH as DEVELOPMENT, _load_development_registration, _reference,
    _write_development_registration)
from .registered_geometry_holdouts import (_geometry_reference, _load_geometry_registration,
    _write_geometry_registration)


FIELD = "napEvaluation"
_FORMAT = "omni-mini-connected-nap-evaluation"
_GEOMETRY = "evaluation/geometry-holdouts.json"
_DIRECTORY = re.compile(r"mini-connected-nap/[a-f0-9]{32}")
_DATA = re.compile(r"evaluation/data/[a-f0-9]{32}\.[A-Za-z0-9_-]{1,128}")
_NAP_DATA = re.compile(r"evaluation/nap-data/[a-f0-9]{32}\.(?:jsonl|hashes)")
_GROUP = 65536
_MAX_SAFE = (1 << 53) - 1


def checked_mini_connected_nap_evaluation(value, brain_id, architecture_sha256):
    """Closed Root shape only; the independent reader proves actual data."""
    if (type(value) is not dict or set(value) != {"format", "version", "brainId", "architectureSha256", "directory",
            "geometryHoldoutRegistration", "napDevelopmentRegistration", "files"}
            or value["format"] != _FORMAT or type(value["version"]) is not int or value["version"] != 1
            or value["brainId"] != brain_id or value["architectureSha256"] != architecture_sha256
            or not is_mini_connected_digest(architecture_sha256)
            or type(value["directory"]) is not str or _DIRECTORY.fullmatch(value["directory"]) is None
            or type(value["files"]) is not list or len(value["files"]) < 7):
        raise ValueError("Connected Mini Nap evaluation must belong to its exact selected graph and brain")
    geometry = _geometry_reference(value["geometryHoldoutRegistration"])
    development = _reference(value["napDevelopmentRegistration"])
    manifests, previous = {}, ""
    for record in value["files"]:
        if (type(record) is not dict or set(record) != {"path", "bytes", "sha256"} or type(record["path"]) is not str
                or record["path"] <= previous or type(record["bytes"]) is not int or not 0 < record["bytes"] <= _MAX_SAFE
                or not is_mini_connected_digest(record["sha256"])):
            raise ValueError("Connected Mini Nap evaluation contains invalid, reordered or duplicate members")
        previous = record["path"]
        if previous in {_GEOMETRY, DEVELOPMENT}:
            manifests[previous] = record["sha256"]
        elif _DATA.fullmatch(previous) is None and _NAP_DATA.fullmatch(previous) is None:
            raise ValueError("Connected Mini Nap evaluation selected another file namespace")
    if manifests != {_GEOMETRY: geometry["manifestSha256"], DEVELOPMENT: development["manifestSha256"]}:
        raise ValueError("Connected Mini Nap evaluation omitted the two exact stock manifests")
    return value


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Connected Mini Nap evaluation registration stopped")


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _directory(path, device):
    actual = path.lstat()
    if (not stat.S_ISDIR(actual.st_mode) or getattr(actual, "st_file_attributes", 0) & 0x400
            or actual.st_dev != device or path.resolve(strict=True) != path):
        raise ValueError("Connected Mini Nap evaluation directory is linked or foreign")
    return actual


def _regular(path, device):
    actual = path.lstat()
    if (not stat.S_ISREG(actual.st_mode) or actual.st_nlink != 1 or getattr(actual, "st_file_attributes", 0) & 0x400
            or actual.st_dev != device or not 0 < actual.st_size <= _MAX_SAFE or path.resolve(strict=True) != path):
        raise ValueError("Connected Mini Nap evaluation member is not its actual owned regular file")
    return actual


def _inventory(scope, expected, policy, cancelled):
    """Authenticate exact owned files, with no sidecar or undeclared data."""
    from .ultra_whole_brain_catalog import _owned_fd

    device = scope.lstat().st_dev
    _directory(scope, device)
    directories = {"", "evaluation", "evaluation/data", "evaluation/nap-data"}
    files, watched = [], {}
    with policy.reserve_ram(2 * _GROUP + len(expected) * 1024, "Connected Mini Nap owned registration inventory"):
        for directory in sorted(directories):
            _check(cancelled)
            path = scope / directory
            before = _directory(path, device)
            count = 0
            with os.scandir(path) as entries:
                for entry in entries:
                    _check(cancelled)
                    relative = (Path(directory) / entry.name).as_posix()
                    if relative not in directories and relative not in expected:
                        raise ValueError("Connected Mini Nap registration contains undeclared files")
                    count += 1
                    if count > len(expected) + len(directories):
                        raise ValueError("Connected Mini Nap registration contains extra directory entries")
            if _stamp(_directory(path, device)) != _stamp(before):
                raise ValueError("Connected Mini Nap registration directory changed while proving ownership")
            watched[path] = (True, _stamp(before))
        for relative, expected_sha256 in sorted(expected.items()):
            _check(cancelled)
            path = scope / relative
            before, actual = _regular(path, device), hashlib.sha256()
            with _owned_fd(scope, relative, before.st_size) as descriptor, os.fdopen(os.dup(descriptor), "rb") as source:
                if _stamp(os.fstat(descriptor)) != _stamp(before):
                    raise ValueError("Connected Mini Nap evaluation opened another file")
                for chunk in iter(lambda: source.read(_GROUP), b""):
                    _check(cancelled)
                    actual.update(chunk)
            if actual.hexdigest() != expected_sha256 or _stamp(_regular(path, device)) != _stamp(before):
                raise ValueError("Connected Mini Nap evaluation selected file changed or has another checksum")
            files.append({"path": relative, "bytes": before.st_size, "sha256": expected_sha256})
            watched[path] = (False, _stamp(before))
    return files, watched


def _recheck(scope, watched, cancelled):
    device = scope.lstat().st_dev
    for path, (directory, stamp) in watched.items():
        _check(cancelled)
        actual = _directory(path, device) if directory else _regular(path, device)
        if _stamp(actual) != stamp:
            raise ValueError("Connected Mini Nap evaluation changed after its exact selected read")


def _stock_closure(geometry, development):
    expected = {_GEOMETRY: geometry["benchmarkSha256"], DEVELOPMENT: development["developmentSha256"]}

    def assign(path, seal, pattern):
        if type(path) is not str or pattern.fullmatch(path) is None or path in expected or not is_mini_connected_digest(seal):
            raise ValueError("Connected Mini Nap registration has a repeated or foreign stock source path")
        expected[path] = seal

    for group in geometry["categories"].values():
        for item in group["files"]:
            assign(item["path"], item["sha256"], _DATA)
    for item in development["files"]:
        assign(item["path"], item["sha256"], _NAP_DATA)
        assign(item["recordIndexPath"], item["recordIndexSha256"], _NAP_DATA)
    return expected


def _load_selection(engine, selection, policy, cancelled, *, brain=None, excluded_text_sha256=()):
    scope = engine / selection["directory"]
    device = engine.lstat().st_dev
    _directory(scope.parent, device)
    _directory(scope, device)
    expected = {item["path"]: item["sha256"] for item in selection["files"]}
    files, watched = _inventory(scope, expected, policy, cancelled)
    if files != selection["files"]:
        raise ValueError("Connected Mini Nap evaluation lost its complete Root-selected file closure")
    manifest_bytes = sum(item["bytes"] for item in files if item["path"] in {_GEOMETRY, DEVELOPMENT})
    with policy.reserve_ram(2 * 1024 * 1024 + 16 * manifest_bytes, "Connected Mini stock Nap registration records"):
        geometry = _load_geometry_registration(scope, selection["geometryHoldoutRegistration"], cancelled=cancelled)
        development = _load_development_registration(scope, selection["napDevelopmentRegistration"], policy=policy,
            brain=brain, excluded_text_sha256=excluded_text_sha256, cancelled=cancelled, registered_geometry=geometry)
        if _stock_closure(geometry, development) != expected:
            raise ValueError("Connected Mini Nap may select only the actual complete stock records and indexes")
    _recheck(scope, watched, cancelled)
    return geometry, development, watched


@dataclass(frozen=True, slots=True)
class MiniConnectedNapEvidence:
    brain_id: str
    root_sha256: str
    architecture_sha256: str
    selection: dict
    geometry: dict
    development: dict


@contextmanager
def _open_nap_evidence(storage, brain_id, policy, *, expected_root_sha256=None, cancelled=None, brain=None,
                       excluded_text_sha256=()):
    from .mini_connected_application import _STAGE, _storage, _validate_root
    from .mini_connected_sources import _MANIFEST, _record
    from .offload import ResourcePolicy
    from .unlearning_fence import require_snapshot_source_fence

    if type(policy) is not ResourcePolicy or cancelled is not None and not callable(cancelled):
        raise ValueError("Connected Mini Nap evaluation read needs its real resource policy and Stop")
    engine = _storage(storage)
    if (engine.parent.name != brain_id or brain is not None and (brain.brain_id != brain_id
            or brain.resource_policy is not policy or Path(brain.engine_path) != engine)):
        raise ValueError("Connected Mini Nap evaluation belongs to another storage owner")
    with _record(engine, "brain.json", policy) as (root, stamp):
        _validate_root(root, brain_id)
        require_snapshot_source_fence(brain_id, root, engine)
        if expected_root_sha256 is not None and stamp != expected_root_sha256:
            raise ValueError("Connected Mini Nap evaluation Root changed")
        if FIELD not in root:
            yield None
            return
        with _record(engine / _STAGE, _MANIFEST, policy) as (manifest, _manifest_sha):
            architecture = validate_mini_connected_architecture(manifest)
            if architecture["graphId"] != brain_id or architecture["sha256"] != root["architectureSha256"]:
                raise ValueError("Connected Mini Nap evaluation saved graph changed")
            selection = root[FIELD]
            manifest_bytes = sum(item["bytes"] for item in selection["files"] if item["path"] in {_GEOMETRY, DEVELOPMENT})
            with policy.reserve_ram(16 * manifest_bytes + len(selection["files"]) * 1024 + _GROUP,
                    "Connected Mini retained Nap evaluation metadata"):
                geometry, development, watched = _load_selection(engine, selection, policy, cancelled,
                    brain=brain, excluded_text_sha256=excluded_text_sha256)
                yield MiniConnectedNapEvidence(brain_id, stamp, architecture["sha256"], selection, geometry, development)
                _recheck(engine / selection["directory"], watched, cancelled)
                require_snapshot_source_fence(brain_id, root, engine)


def read_mini_connected_nap_evidence(storage, brain_id, policy, *, expected_root_sha256=None, cancelled=None):
    """Independent cold format-9 reader: no model or publication authority."""
    with _open_nap_evidence(storage, brain_id, policy, expected_root_sha256=expected_root_sha256, cancelled=cancelled) as evidence:
        return evidence


def iter_mini_connected_nap_development(brain, operation_id, *, excluded_text_sha256=(), cancelled=None):
    """Bounded stock development iteration under the actual current Mini owner."""
    from .mini_connected_learning import _mounted_graph
    from .mini_connected_nap import _require_nap_source
    from .nap_development import _excluded, _protected, _verified_texts

    if cancelled is not None and not callable(cancelled):
        raise ValueError("Connected Mini Nap development needs its original Stop policy")
    mount, hosts = _mounted_graph(brain)
    request, root_sha256 = mount.request, mount.root_sha256
    payer = request.plan.policy

    def stopped():
        return request.worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    _require_nap_source(brain, mount, hosts, root_sha256, operation_id, stopped)
    with _open_nap_evidence(request.storage, brain.brain_id, payer, expected_root_sha256=root_sha256,
            cancelled=stopped, brain=brain, excluded_text_sha256=excluded_text_sha256) as evidence:
        if evidence is None:
            raise ValueError("Connected Mini has no Root-selected Nap development registration")
        scope, excluded = Path(evidence.development["root"]), _excluded(excluded_text_sha256)
        with _protected(scope, payer, stopped, registered_geometry=evidence.geometry) as (_, protected):
            for entry in evidence.development["files"]:
                yield from _verified_texts(scope, entry, payer, protected, excluded, brain, stopped)
        _require_nap_source(brain, mount, hosts, root_sha256, operation_id, stopped)


def register_mini_connected_nap_evidence(brain, operation_id, geometry_declarations, development_declarations, *,
                                         excluded_text_sha256=(), cancelled=None):
    """Private actual owner registration. No Worker route or evaluation grant."""
    from .mini_connected_application import (MiniConnectedPublicationUncertain, _current,
        _observed_commit, _validate_root)
    from .mini_connected_learning import _mounted_graph
    from .mini_connected_links import _BANKS
    from .mini_connected_nap import _require_nap_source
    from .persistence import atomic_write_json

    if (type(operation_id) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", operation_id) is None
            or type(geometry_declarations) is not dict or set(geometry_declarations) != {"token", "modality", "tool"}
            or any(type(rows) is not list or not rows for rows in geometry_declarations.values())
            or type(development_declarations) is not list or not development_declarations
            or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini Nap registration needs exact real source declarations and owned operation")
    for item in (item for group in (*geometry_declarations.values(), development_declarations) for item in group):
        if type(item) is not dict or type(item.get("path")) is not str or not Path(item["path"]).is_absolute() or "\0" in item["path"]:
            raise ValueError("Connected Mini Nap registration sources must be explicit selected local files")
    mount, hosts = _mounted_graph(brain)
    brain_id, root_sha256 = brain.brain_id, mount.root_sha256
    request, policy = mount.request, brain.resource_policy

    def stopped():
        return request.worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    architecture = _require_nap_source(brain, mount, hosts, root_sha256, operation_id, stopped)
    architecture_sha256 = architecture["sha256"]
    engine = request.storage / "engine"
    selected = mount.checkpoint.selected_root
    if "applicationState" not in selected:
        raise ValueError("Connected Mini Nap registration requires its original saved application owner")
    directory = "mini-connected-nap/" + uuid.uuid4().hex
    scope = engine / directory
    device = engine.lstat().st_dev
    policy.require_disk(0, "Connected Mini Nap original primary storage")
    scope.parent.mkdir(mode=0o700, exist_ok=True)
    _directory(scope.parent, device)
    scope.mkdir(mode=0o700)
    _directory(scope, device)
    # Only new, uniquely owned files are materialized. An unsuccessful
    # selection keeps the old Root; any uncertain/unselected stage remains
    # charged and is not mistaken for an authenticated registration.
    estimated = 2 * 1024 * 1024 + sum(len(rows) for rows in geometry_declarations.values()) * 8192 + len(development_declarations) * 8192
    with policy.reserve_ram(estimated, "Connected Mini stock Nap registration preparation"):
        geometry_declarations = {category: [dict(item) for item in rows] for category, rows in geometry_declarations.items()}
        development_declarations = [dict(item) for item in development_declarations]
        inputs = {}
        for item in (item for group in (*geometry_declarations.values(), development_declarations) for item in group):
            _check(stopped)
            path = Path(item["path"])
            inputs[path] = _stamp(_regular(path, path.lstat().st_dev))
        geometry_ref, geometry = _write_geometry_registration(brain, geometry_declarations,
            cancelled=stopped, private_engine=scope)
        dev_ref, development = _write_development_registration(brain, development_declarations, cancelled=stopped,
            private_engine=scope, registered_geometry=geometry, excluded_text_sha256=excluded_text_sha256)
        files, _watched = _inventory(scope, _stock_closure(geometry, development), policy, stopped)
        receipt = checked_mini_connected_nap_evaluation({"format": _FORMAT, "version": 1,
            "brainId": brain_id, "architectureSha256": architecture_sha256, "directory": directory,
            "geometryHoldoutRegistration": geometry_ref, "napDevelopmentRegistration": dev_ref, "files": files},
            brain_id, architecture_sha256)
        # Re-derive the whole closure independently from the owned manifests,
        # exactly as a read-only cold caller will after selection.
        geometry, development, watched = _load_selection(engine, receipt, policy, stopped,
            brain=brain, excluded_text_sha256=excluded_text_sha256)
        proposed = {**selected, FIELD: receipt}
        _validate_root(proposed, brain_id)
        wire = json.dumps(proposed, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        proposed_sha256 = hashlib.sha256(wire).hexdigest()
        policy.require_disk(len(wire), "Connected Mini Nap metadata-only Root selection")
        bank = _BANKS[mount.checkpoint.links]
        with bank.pager._lock:
            latest = _require_nap_source(brain, mount, hosts, root_sha256, operation_id, stopped)
            if latest["sha256"] != architecture_sha256 or mount.checkpoint.selected_root is not selected:
                raise ValueError("Connected Mini Nap registration lost the original selected generation")
            for path, stamp in inputs.items():
                _check(stopped)
                if _stamp(_regular(path, stamp[0])) != stamp:
                    raise ValueError("Connected Mini Nap registration input changed before its exact selection")
            _recheck(scope, watched, stopped)
            previous, current = _current(engine, policy)
            if current != root_sha256 or previous != selected:
                raise ValueError("Connected Mini Nap Root changed before selecting the registration")
            _check(stopped)
            try:
                try:
                    atomic_write_json(engine / "brain.json", proposed)
                except BaseException:
                    observed = _observed_commit(engine, policy, proposed_sha256, root_sha256)
                    if observed is None:
                        raise
                else:
                    observed = _observed_commit(engine, policy, proposed_sha256, root_sha256)
                if observed is None:
                    raise RuntimeError("Connected Mini Nap registration did not select its metadata-only Root")
            except MiniConnectedPublicationUncertain:
                mount.retiring = True
                raise
            mount.root_sha256 = observed.root_sha256
            mount.checkpoint = replace(mount.checkpoint, selected_root=observed.root)
            mount.require_owner()
        return MiniConnectedNapEvidence(brain_id, observed.root_sha256, architecture_sha256, receipt, geometry, development)
