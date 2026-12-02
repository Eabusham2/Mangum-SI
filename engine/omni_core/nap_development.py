"""Owned real-data development targets for Nap selection, not final holdouts.

These JSONL records affect gradient selection and inner-trial rewards. They
are never a substitute for independently registered final promotion data.
Exact decoded text hashes detect duplicates across byte-different JSONL files;
they do not claim semantic/substring decontamination. A separate streamed
hash index binds every record without retaining the entire corpus in RAM.

No model, training, provider call, generated fallback, or hidden split is made
here. Callers must pass all training/generated-practice text hashes when using
the data, and the actual brain to enforce its current unlearning exclusions.
Registration and candidate persistence remain separate from learning.
"""
from __future__ import annotations

from collections.abc import Collection
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import uuid


MANIFEST_PATH = "evaluation/nap-development.json"
REGISTRATION_FORMAT = "omni-nap-development-registration"
DATA_FORMAT = "omni-registered-nap-development"
_BLOCK = 65536
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_DATA_PATH = re.compile(r"evaluation/nap-data/[0-9a-f]{32}\.(?:jsonl|hashes)\Z")


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Nap development data operation cancelled")


def _sha(value):
    return type(value) is str and _SHA.fullmatch(value) is not None


def _signature(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


@contextmanager
def _ram(policy, count, purpose):
    if policy is None:
        # Snapshot inventory has no loaded brain. Use the existing measured
        # parser admission, never an invented allocation or a fixed text cap.
        from .text_spool import require_parser_resources
        require_parser_resources(purpose, ram_bytes=count)
        yield
    else:
        reserve = getattr(policy, "reserve_ram", None)
        if not callable(reserve):
            raise ValueError("Nap development data requires its actual RAM admission policy")
        with reserve(count, purpose):
            yield


@contextmanager
def _open_regular(path):
    path = Path(path)
    before = path.stat(follow_symlinks=False)
    if path.is_symlink() or not stat.S_ISREG(before.st_mode) or before.st_size < 1:
        raise ValueError("Nap source must be a nonempty regular file, not a symlink")
    descriptor = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as handle:
        if _signature(os.fstat(handle.fileno())) != _signature(before):
            raise ValueError("Nap source changed while opening")
        yield handle, before
        if (_signature(os.fstat(handle.fileno())) != _signature(before)
                or _signature(path.stat(follow_symlinks=False)) != _signature(before)):
            raise ValueError("Nap source changed during its read")


def _owned(engine, relative):
    if relative != MANIFEST_PATH and (type(relative) is not str or _DATA_PATH.fullmatch(relative) is None):
        raise ValueError("Nap reference is not an owned generated path")
    path = Path(engine)
    for part in Path(relative).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Nap owned reference traverses a symlink")
    return path


def _hash_file(path, policy=None, cancelled=None):
    digest = hashlib.sha256()
    with _ram(policy, _BLOCK * 2 + 8192, "Nap bounded file verification"), _open_regular(path) as (handle, _):
        while True:
            _check(cancelled)
            block = handle.read(_BLOCK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Nap JSON contains duplicate keys")
        result[key] = value
    return result


def _json(raw):
    def invalid_constant(_):
        raise ValueError("Nap JSON contains a nonfinite constant")
    return json.loads(raw, object_pairs_hook=_object, parse_constant=invalid_constant)


def _read_json(path, policy=None):
    with _open_regular(path) as (handle, before), _ram(policy, before.st_size * 16 + _BLOCK, "Nap JSON metadata"):
        value = _json(handle.read())
    if type(value) is not dict:
        raise ValueError("Nap metadata must be a JSON object")
    return value


def _rows(path, policy, cancelled=None):
    """Measure each physical line in bounded chunks before its admitted decode."""
    with _ram(policy, _BLOCK * 2 + 8192, "Nap JSONL scan"), _open_regular(path) as (handle, _):
        while True:
            _check(cancelled)
            start, size = handle.tell(), 0
            while True:
                _check(cancelled)
                block = handle.readline(_BLOCK)
                size += len(block)
                if not block or block.endswith(b"\n"):
                    break
            if not size:
                break
            with _ram(policy, size * 16 + _BLOCK, "Nap complete JSONL record decode"):
                handle.seek(start)
                raw = handle.read(size)
                if raw.strip():
                    yield _json(raw)


def _text(value):
    if type(value) is not str or not value.strip() or "\x00" in value:
        raise ValueError("Nap record requires nonempty literal text")
    try:
        encoded = value.encode("utf-8")
    except UnicodeError as error:
        raise ValueError("Nap record contains invalid Unicode") from error
    return hashlib.sha256(encoded).hexdigest()


def _record(row):
    if type(row) is not dict or set(row) != {"text"}:
        raise ValueError("Nap development JSONL must contain exact {text} records")
    return row["text"], _text(row["text"])


def _excluded(value):
    if not isinstance(value, Collection) or isinstance(value, (str, bytes)) or any(not _sha(item) for item in value):
        raise ValueError("Nap excluded text hashes must be an explicit collection of SHA256 values")
    return set(value)


def _reject(brain, hashes):
    if brain is not None:
        from .unlearning_fence import reject_source
        reject_source(brain, hashes=hashes)


def _literal_policy(brain, cancelled):
    if brain is None:
        return None
    from .unlearning_fence import require_brain_source_fence
    from .unlearning_replay import literal_span_matcher
    return literal_span_matcher(brain, require_brain_source_fence(brain), cancelled=cancelled)


def _require_literal_text(allows, text):
    if allows is not None and not allows(text):
        raise ValueError("Nap development material is excluded by an active forgetting request")


@contextmanager
def _protected(engine, policy, cancelled, *, registered_geometry=None):
    from .registered_geometry_holdouts import load_registered_geometry_holdouts, _registered_file
    protected = (load_registered_geometry_holdouts(engine, cancelled=cancelled)
        if registered_geometry is None else registered_geometry)
    if Path(protected["root"]) != Path(engine):
        raise ValueError("Nap protected data belongs to another evaluation owner")
    categories = protected["categories"]
    count = sum(group["examples"] + len(group["files"]) for group in categories.values())
    with _ram(policy, 65536 + count * 256, "Nap independent promotion-data fingerprint set"):
        hashes = set()
        for category, group in categories.items():
            for entry in group["files"]:
                _check(cancelled)
                hashes.add(entry["sha256"])
                if category == "modality":
                    hashes.add(_text(entry["conditionText"]))
                    continue
                observed = 0
                for row in _rows(_registered_file(Path(engine), entry["path"]), policy, cancelled):
                    if type(row) is not dict or (category == "token" and set(row) != {"text"}):
                        raise ValueError("Nap protected final holdout has malformed records")
                    key = "text" if category == "token" else "context"
                    hashes.add(_text(row.get(key)))
                    observed += 1
                    if observed > entry["records"]:
                        raise ValueError("Nap protected final holdout record count changed")
                if observed != entry["records"]:
                    raise ValueError("Nap protected final holdout record count changed")
        yield protected["benchmarkSha256"], hashes


def _copy(source, target, policy, leases, owned, cancelled):
    with _open_regular(source) as (handle, before):
        lease = policy.reserve_spill(((before.st_size + _BLOCK - 1) // _BLOCK) * _BLOCK, "Nap owned development copy")
        leases.append(lease)
        lease.bind_path(target)
        digest, size = hashlib.sha256(), 0
        with _ram(policy, _BLOCK * 2 + 8192, "Nap development copy buffer"), target.open("xb") as output:
            owned.append(target)
            while True:
                _check(cancelled)
                block = handle.read(_BLOCK)
                if not block:
                    break
                size += len(block)
                if size > before.st_size:
                    raise ValueError("Nap source grew beyond its admitted copy")
                output.write(block)
                digest.update(block)
            output.flush()
            os.fsync(output.fileno())
    if size != before.st_size or _hash_file(source, policy, cancelled) != digest.hexdigest():
        raise ValueError("Nap source changed during registration")
    return digest.hexdigest(), lease


def _reference(value):
    if (type(value) is not dict or set(value) != {"format", "formatVersion", "manifestPath", "manifestSha256"}
            or value["format"] != REGISTRATION_FORMAT or type(value["formatVersion"]) is not int
            or value["formatVersion"] != 1 or value["manifestPath"] != MANIFEST_PATH or not _sha(value["manifestSha256"])):
        raise ValueError("Nap requires an explicit saved-instance development-data registration")
    return value


def _file_entry(entry):
    fields = {"path", "sha256", "records", "recordIndexPath", "recordIndexSha256", "sourceName"}
    if (type(entry) is not dict or set(entry) != fields or not _sha(entry["sha256"])
            or not _sha(entry["recordIndexSha256"]) or type(entry["records"]) is not int
            or not 1 <= entry["records"] <= (1 << 53) - 1 or type(entry["sourceName"]) is not str
            or "\x00" in entry["sourceName"] or type(entry["path"]) is not str
            or _DATA_PATH.fullmatch(entry["path"]) is None or not entry["path"].endswith(".jsonl")
            or entry["recordIndexPath"] != entry["path"][:-6] + ".hashes"):
        raise ValueError("Nap development file declaration is invalid")
    return entry


def _verified_texts(engine, entry, policy, protected, excluded, brain, cancelled):
    path, index = _owned(engine, entry["path"]), _owned(engine, entry["recordIndexPath"])
    if _hash_file(path, policy, cancelled) != entry["sha256"] or _hash_file(index, policy, cancelled) != entry["recordIndexSha256"]:
        raise ValueError("Nap development source/index hash changed")
    if entry["sha256"] in protected:
        raise ValueError("Nap development source overlaps final promotion holdouts")
    _reject(brain, (entry["sha256"],))
    allows = _literal_policy(brain, cancelled)
    observed = 0
    with _open_regular(index) as (hashes, _):
        rows = _rows(path, policy, cancelled)
        try:
            for row in rows:
                _check(cancelled)
                text, digest = _record(row)
                observed += 1
                if observed > entry["records"] or hashes.readline(66) != (digest + "\n").encode("ascii"):
                    raise ValueError("Nap exact record count/index changed")
                if digest in protected:
                    raise ValueError("Nap development text overlaps final promotion holdouts")
                if digest in excluded:
                    raise ValueError("Nap development text overlaps training or generated practice")
                _reject(brain, (digest,))
                _require_literal_text(allows, text)
                yield text
            if observed != entry["records"] or hashes.read(1):
                raise ValueError("Nap exact record count/index changed")
        finally:
            rows.close()


def load_nap_development(engine_path, *, policy=None, brain=None, excluded_text_sha256=(), cancelled=None):
    """Verify every file, exact record, independent holdout and source exclusion."""
    engine = Path(engine_path).resolve(strict=True)
    if brain is not None and Path(brain.engine_path).resolve() != engine:
        raise ValueError("Nap development brain and engine directory differ")
    policy = policy if policy is not None else getattr(brain, "resource_policy", None)
    metadata = _read_json(engine / "brain.json", policy)
    reference = _reference(metadata.get("nap_development_registration"))
    from .unlearning_fence import require_snapshot_source_fence
    require_snapshot_source_fence(str(metadata.get("brain_id", "")), metadata, engine)
    return _load_development_registration(engine, reference, policy=policy, brain=brain,
        excluded_text_sha256=excluded_text_sha256, cancelled=cancelled)


def _load_development_registration(engine, reference, *, policy, brain=None, excluded_text_sha256=(), cancelled=None,
                                   registered_geometry=None):
    reference = _reference(reference)
    path = _owned(engine, reference["manifestPath"])
    if _hash_file(path, policy, cancelled) != reference["manifestSha256"]:
        raise ValueError("Nap development manifest hash changed")
    value = _read_json(path, policy)
    if (type(value) is not dict or set(value) != {"format", "formatVersion", "files", "holdoutBenchmarkSha256"}
            or value["format"] != DATA_FORMAT or type(value["formatVersion"]) is not int or value["formatVersion"] != 1
            or type(value["files"]) is not list or not value["files"] or not _sha(value["holdoutBenchmarkSha256"])):
        raise ValueError("Nap development manifest schema is invalid")
    excluded = _excluded(excluded_text_sha256)
    seen = set()
    with _protected(engine, policy, cancelled, registered_geometry=registered_geometry) as (benchmark, protected):
        if benchmark != value["holdoutBenchmarkSha256"]:
            raise ValueError("Nap final holdout registration changed; register development targets again")
        for entry in value["files"]:
            _file_entry(entry)
            if entry["path"] in seen:
                raise ValueError("Nap development file reference is repeated")
            seen.add(entry["path"])
            for _ in _verified_texts(engine, entry, policy, protected, excluded, brain, cancelled):
                pass
    return {**value, "root": str(engine), "developmentSha256": reference["manifestSha256"],
        "examples": sum(entry["records"] for entry in value["files"]), "registeredDataVerified": True}


def iter_nap_development_texts(manifest, policy, *, excluded_text_sha256=(), brain=None, cancelled=None):
    """Only selection/inner-trial targets; never publish this as final-test data.

    Every invocation rebinds the saved registration, files and current source
    fence. Runtime callers must supply the actual brain; source exclusion must
    not be replaced by a stale flag in an earlier manifest.
    """
    if policy is None or brain is None or getattr(brain, "resource_policy", None) is not policy:
        raise ValueError("Nap development iteration requires its actual brain and RCC policy")
    if type(manifest) is not dict or type(manifest.get("root")) is not str or not _sha(manifest.get("developmentSha256")):
        raise ValueError("Nap development iteration needs a verified source manifest")
    current = load_nap_development(manifest["root"], policy=policy, brain=brain,
        excluded_text_sha256=excluded_text_sha256, cancelled=cancelled)
    if current != manifest:
        raise ValueError("Nap development selection manifest is stale or altered")
    excluded = _excluded(excluded_text_sha256)
    with _protected(Path(current["root"]), policy, cancelled) as (_, protected):
        for entry in current["files"]:
            yield from _verified_texts(Path(current["root"]), entry, policy, protected, excluded, brain, cancelled)


def register_nap_development(brain, declarations, *, excluded_text_sha256=(), cancelled=None):
    """Copy explicit real {text} JSONL sources and atomically publish their binding."""
    return _write_development_registration(brain, declarations, excluded_text_sha256=excluded_text_sha256, cancelled=cancelled)


def _write_development_registration(brain, declarations, *, excluded_text_sha256=(), cancelled=None,
                                    private_engine=None, registered_geometry=None):
    if type(declarations) is not list or not declarations:
        raise ValueError("Nap development needs explicitly selected JSONL sources")
    engine, policy = Path(brain.engine_path if private_engine is None else private_engine).resolve(strict=True), brain.resource_policy
    if private_engine is not None and (engine != Path(private_engine) or registered_geometry is None
            or os.path.lexists(engine / MANIFEST_PATH) or os.path.lexists(engine / "evaluation" / "nap-data")):
        raise ValueError("private Nap development registration needs its own fresh selected holdout cohort")
    excluded = _excluded(excluded_text_sha256)
    from .unlearning_fence import require_brain_source_fence
    allows = _literal_policy(brain, cancelled)
    evaluation = engine / "evaluation"
    for directory in (evaluation, evaluation / "nap-data"):
        if directory.is_symlink():
            raise ValueError("Nap owned directory is a symlink")
        directory.mkdir(parents=True, exist_ok=True)
    manifest = _owned(engine, MANIFEST_PATH)
    previous_manifest = None
    if manifest.exists():
        with _open_regular(manifest) as (handle, before), _ram(policy, before.st_size * 2 + _BLOCK, "Nap previous registration"):
            previous_manifest = handle.read()
    previous = getattr(brain, "nap_development_registration", None)
    owned, leases, entries = [], [], []
    installed, reference = False, None
    try:
        with _protected(engine, policy, cancelled, registered_geometry=registered_geometry) as (benchmark, protected):
            for declaration in declarations:
                _check(cancelled)
                if (type(declaration) is not dict or set(declaration) != {"path", "records"}
                        or type(declaration["path"]) is not str or "\x00" in declaration["path"]
                        or not Path(declaration["path"]).is_absolute()
                        or type(declaration["records"]) is not int or not 1 <= declaration["records"] <= (1 << 53) - 1):
                    raise ValueError("Nap source declaration needs an absolute path and exact positive record count")
                original = Path(declaration["path"])
                if original.is_symlink():
                    raise ValueError("Nap selected source is a symlink")
                source = original.resolve(strict=True)
                stem = uuid.uuid4().hex
                target, index = evaluation / "nap-data" / (stem + ".jsonl"), evaluation / "nap-data" / (stem + ".hashes")
                digest, data_lease = _copy(source, target, policy, leases, owned, cancelled)
                if digest in protected:
                    raise ValueError("Nap development source overlaps final promotion holdouts")
                _reject(brain, (digest,))
                index_lease = policy.reserve_spill(((declaration["records"] * 65 + _BLOCK - 1) // _BLOCK) * _BLOCK,
                    "Nap exact development record hash index")
                leases.append(index_lease)
                index_lease.bind_path(index)
                index_digest, count = hashlib.sha256(), 0
                with index.open("xb") as output:
                    owned.append(index)
                    rows = _rows(target, policy, cancelled)
                    try:
                        for row in rows:
                            text, text_digest = _record(row)
                            count += 1
                            if count > declaration["records"]:
                                raise ValueError("Nap declared record count differs from its complete source")
                            if text_digest in protected:
                                raise ValueError("Nap development text overlaps final promotion holdouts")
                            if text_digest in excluded:
                                raise ValueError("Nap development text overlaps training or generated practice")
                            _reject(brain, (text_digest,))
                            _require_literal_text(allows, text)
                            line = (text_digest + "\n").encode("ascii")
                            output.write(line)
                            index_digest.update(line)
                    finally:
                        rows.close()
                    output.flush()
                    os.fsync(output.fileno())
                if count != declaration["records"]:
                    raise ValueError("Nap declared record count differs from its complete source")
                if (_hash_file(target, policy, cancelled) != digest
                        or _hash_file(index, policy, cancelled) != index_digest.hexdigest()):
                    raise ValueError("Nap owned source/index changed before publication")
                data_lease.commit(path=target)
                index_lease.commit(path=index)
                entries.append({"path": target.relative_to(engine).as_posix(), "sha256": digest, "records": count,
                    "recordIndexPath": index.relative_to(engine).as_posix(), "recordIndexSha256": index_digest.hexdigest(),
                    "sourceName": original.name})
        body = {"format": DATA_FORMAT, "formatVersion": 1, "files": entries, "holdoutBenchmarkSha256": benchmark}
        with _ram(policy, 65536 + len(entries) * 16384, "Nap development manifest encoding"):
            payload = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        staged = evaluation / ("." + uuid.uuid4().hex + ".nap-registration.next")
        manifest_lease = policy.reserve_spill(((len(payload) + len(previous_manifest or b"") + _BLOCK - 1) // _BLOCK) * _BLOCK,
            "Nap owned development manifest")
        leases.append(manifest_lease)
        manifest_lease.bind_path(staged)
        with staged.open("xb") as output:
            owned.append(staged)
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        reference = {"format": REGISTRATION_FORMAT, "formatVersion": 1, "manifestPath": MANIFEST_PATH,
            "manifestSha256": hashlib.sha256(payload).hexdigest()}
        _check(cancelled)
        require_brain_source_fence(brain)
        os.replace(staged, manifest)
        installed = True
        if private_engine is None:
            brain.nap_development_registration = reference
            brain.save()
            if _read_json(engine / "brain.json", policy).get("nap_development_registration") != reference:
                raise ValueError("Nap saved instance did not retain its exact registration")
        manifest_lease.commit(path=manifest)
        if private_engine is not None:
            return reference, _load_development_registration(engine, reference, policy=policy, brain=brain,
                excluded_text_sha256=excluded_text_sha256, cancelled=cancelled, registered_geometry=registered_geometry)
        return load_nap_development(engine, policy=policy, brain=brain,
            excluded_text_sha256=excluded_text_sha256, cancelled=cancelled)
    except BaseException:
        # An uncertain/read-failed root is not permission to delete published
        # data. A real save followed by an observer failure remains committed.
        committed = private_engine is None and reference is not None and _read_json(engine / "brain.json", policy).get("nap_development_registration") == reference
        if not committed:
            if private_engine is None:
                brain.nap_development_registration = previous
            if installed:
                if previous_manifest is None:
                    manifest.unlink(missing_ok=True)
                else:
                    restoration = evaluation / ("." + uuid.uuid4().hex + ".nap-restore.next")
                    with restoration.open("xb") as output:
                        output.write(previous_manifest)
                        output.flush()
                        os.fsync(output.fileno())
                    os.replace(restoration, manifest)
                    leases[-1].commit(path=manifest)
            for path in reversed(owned):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass  # Any extant backing retains its existing charge.
            for lease in reversed(leases):
                lease.release()
        elif installed:
            leases[-1].commit(path=manifest)
        raise


def nap_development_snapshot_files(engine_path):
    """Copy all verified sources AND record indexes with the saved registration."""
    engine = Path(engine_path).resolve(strict=True)
    if _read_json(engine / "brain.json").get("nap_development_registration") is None:
        return {}
    manifest = load_nap_development(engine)
    result = {MANIFEST_PATH: _owned(engine, MANIFEST_PATH)}
    for entry in manifest["files"]:
        for key in ("path", "recordIndexPath"):
            relative = entry[key]
            if relative in result:
                raise ValueError("Nap snapshot reference is repeated")
            result[relative] = _owned(engine, relative)
    return result


__all__ = ["register_nap_development", "load_nap_development", "iter_nap_development_texts", "nap_development_snapshot_files"]
