"""Closed identity provenance for actual copied Basic Root/MSS file sources.

No DATA field issues a factory or Source. The original restore actor holds all
referenced FDs, verifies actual selected role bytes, and owns these admissions.
The initial birth record is never rewritten to resemble a fresh destination.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import weakref

_PROOFS = weakref.WeakKeyDictionary()
_SHA = re.compile(r"[a-f0-9]{64}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _fields(value, names):
    if type(value) is not dict or set(value) != set(names):
        raise ValueError("Basic identity provenance has unknown or missing fields")
    return value


def _pointer(value):
    _fields(value, ("format", "formatVersion", "activeGeneration", "contentSha256", "generationManifest", "generationManifestSha256", "replayCount"))
    if (value["format"] != "omni-mutable-state" or type(value["formatVersion"]) is not int or value["formatVersion"] != 1
            or type(value["activeGeneration"]) is not str or not _SHA.fullmatch(value["activeGeneration"])
            or value["contentSha256"] != value["activeGeneration"]
            or value["generationManifest"] != "generations/" + value["activeGeneration"] + "/manifest.json"
            or type(value["generationManifestSha256"]) is not str or not _SHA.fullmatch(value["generationManifestSha256"])
            or type(value["replayCount"]) is not int or not 0 <= value["replayCount"] < 1 << 53):
        raise ValueError("Basic identity provenance has another MSS pointer")
    return value


def identity_links(metadata):
    """Strict DATA parsing only. Actual FD verification is separate below."""
    birth, identity = metadata.get("basicBirth"), metadata.get("basicBirthIdentity")
    if type(birth) is not dict:
        raise ValueError("Basic identity provenance lacks its verbatim initial birth")
    if identity is None:
        if birth.get("sourceId") != metadata["brain_id"] or "basicIdentityTransport" in metadata:
            raise ValueError("Ancestral Basic birth needs its exact identity chain")
        return ()
    _fields(identity, ("format", "version", "birthSourceId", "currentSourceId", "links"))
    if (identity["format"] != "omni-basic-native-birth-identity" or type(identity["version"]) is not int or identity["version"] != 1
            or identity["birthSourceId"] != birth.get("sourceId") or identity["currentSourceId"] != metadata["brain_id"]
            or type(identity["links"]) is not list or not identity["links"]):
        raise ValueError("Basic birth identity has another original/current chain")
    current, seen = identity["birthSourceId"], {identity["birthSourceId"]}
    for entry in identity["links"]:
        _fields(entry, ("sourceId", "targetId", "sourceRoot", "sourceState", "targetState"))
        saved = _fields(entry["sourceRoot"], ("path", "bytes", "sha256"))
        if (type(entry["sourceId"]) is not str or not _ID.fullmatch(entry["sourceId"])
                or type(entry["targetId"]) is not str or not _ID.fullmatch(entry["targetId"])
                or entry["sourceId"] != current or entry["targetId"] in seen
                or type(saved["sha256"]) is not str or not _SHA.fullmatch(saved["sha256"])
                or saved["path"] != "state/basic-identity/" + saved["sha256"] + ".json"
                or type(saved["bytes"]) is not int or not 2 <= saved["bytes"] < 1 << 53):
            raise ValueError("Basic identity chain is cyclic, skipped or escaped its namespace")
        _pointer(entry["sourceState"]); _pointer(entry["targetState"])
        current = entry["targetId"]; seen.add(current)
    if current != metadata["brain_id"]:
        raise ValueError("Basic birth identity ends at another host")
    if "basicIdentityTransport" in metadata:
        transport = _fields(metadata["basicIdentityTransport"], ("format", "version", "link"))
        if (transport["format"] != "omni-basic-native-identity-transport" or type(transport["version"]) is not int or transport["version"] != 1
                or transport["link"] != identity["links"][-1] or transport["link"]["targetState"] != metadata["mutable_state"]):
            raise ValueError("Basic current transport does not bind its actual selected MSS")
    return tuple(identity["links"])


def _identity_generation(generation, target_id):
    value = json.loads(_canonical(generation))
    value["brainId"] = target_id
    value["metadata"]["basicNativeDomain"]["sourceId"] = target_id
    value["metadata"]["basicNativeDomain"]["learningHead"]["sourceId"] = target_id
    value["metadata"]["basicLearning"]["sourceId"] = target_id
    value.pop("contentSha256")
    value["contentSha256"] = hashlib.sha256(_canonical(value)).hexdigest()
    return value


def prepare_basic_identity_transport(source):
    from .basic_brain_restore import BasicBrainRestoreSource, _SOURCES, _open
    from .basic_substrate import _Admission
    if type(source) is not BasicBrainRestoreSource or source not in _SOURCES:
        raise TypeError("Basic identity verification needs the actual original restore file actor")
    source.require()
    if source in _PROOFS:
        return require_basic_identity_transport(source)
    # Actual source-owned pre-return custody; no value->weak-key source cycle.
    proof = {"admissions": [], "identity": source.metadata.get("basicBirthIdentity"), "seal": None, "ready": False,
        "roles": {role: {source.source_id} for role in ("core", "plasticity", "optimizer")}}
    _PROOFS[source] = proof
    links = identity_links(source.metadata)

    def read(relative, expected, size=None):
        path = (source.engine_path / relative).resolve()
        path.relative_to(source.engine_path.resolve())
        handle, identity = _open(path)
        source.handles.append((path, handle, identity, expected))
        if size is not None and identity[3] != size:
            raise ValueError("Basic identity source has another actual file extent")
        admission = _Admission(source.policy); proof["admissions"].append(admission)
        admission.reserve(8 * identity[3] + 65536, "Basic immutable identity provenance metadata")
        source.require()
        if source._file_digest(source.handles[-1]) != expected:
            raise ValueError("Basic identity provenance changed its real immutable bytes")
        handle.seek(0); raw = handle.read(identity[3] + 1)
        if len(raw) != identity[3] or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Basic identity provenance ended outside its exact admitted bytes")
        result = json.loads(raw)
        source.require()
        return result

    for index, entry in enumerate(links):
        saved, before_pointer, after_pointer = entry["sourceRoot"], entry["sourceState"], entry["targetState"]
        before = read(saved["path"], saved["sha256"], saved["bytes"])
        if (before.get("brain_id") != entry["sourceId"] or before.get("mutable_state") != before_pointer
                or before.get("basicBirth") != source.metadata["basicBirth"] or identity_links(before) != links[:index]):
            raise ValueError("Basic identity source Root is not the exact retained ancestral prefix")
        old = read("state/" + before_pointer["generationManifest"], before_pointer["generationManifestSha256"])
        new = read("state/" + after_pointer["generationManifest"], after_pointer["generationManifestSha256"])
        for value, pointer in ((old, before_pointer), (new, after_pointer)):
            body = {key: item for key, item in value.items() if key != "contentSha256"}
            if value.get("contentSha256") != pointer["activeGeneration"] or hashlib.sha256(_canonical(body)).hexdigest() != pointer["activeGeneration"]:
                raise ValueError("Basic identity provenance MSS checksum differs")
        if (old.get("brainId") != entry["sourceId"] or new.get("brainId") != entry["targetId"]
                or _identity_generation(old, entry["targetId"]) != new
                or old["metadata"].get("basicNativeDomain") != before.get("basicNativeDomain")
                or old["metadata"].get("basicLearning") != before.get("basicLearning")
                or old["metadata"].get("basicBirth") != source.metadata["basicBirth"]):
            raise ValueError("Basic transport changed more than its exact identity metadata")
        if index == len(links) - 1 and "basicIdentityTransport" in source.metadata:
            if (new["roles"] != source.generation["roles"] or new["replay"] != source.generation["replay"]
                    or new["metadata"]["basicNativeDomain"] != source.record):
                raise ValueError("Basic current copied Root no longer selects its proved identical frontier")
        for role in proof["roles"]:
            if new["roles"][role] == source.generation["roles"][role]:
                proof["roles"][role].update((entry["sourceId"], entry["targetId"]))
    for role, reader in (("core", source.core_reader), ("plasticity", source.plastic_reader), ("optimizer", source.optimizer_reader)):
        metadata = _fields(reader.metadata, ("format", "role", "brain_id"))
        if metadata["format"] != "omni-mutable-state-blob" or metadata["role"] != role or metadata["brain_id"] not in proof["roles"][role]:
            raise ValueError("Basic role header lost its actual selected identity/transport association")
    proof["seal"] = hashlib.sha256(_canonical(proof["identity"])).digest()
    proof["ready"] = True
    return require_basic_identity_transport(source)


def require_basic_identity_transport(source):
    from .basic_brain_restore import BasicBrainRestoreSource, _SOURCES
    proof = _PROOFS.get(source)
    if (type(source) is not BasicBrainRestoreSource or source not in _SOURCES or source.closed or proof is None or not proof["ready"]
            or proof["identity"] is not source.metadata.get("basicBirthIdentity")
            or hashlib.sha256(_canonical(proof["identity"])).digest() != proof["seal"]):
        raise TypeError("Basic birth projection lacks its actual verified file-source custody")
    source.require()
    return proof["identity"]


def close_basic_identity_transport(source):
    from .basic_brain_restore import _CLOSING
    proof = _PROOFS.get(source)
    if proof is None: return
    if source not in _CLOSING:
        raise TypeError("Basic identity metadata retires only with its original file-source cleanup")
    proof["identity"] = None
    while proof["admissions"]:
        proof["admissions"][-1].close(); proof["admissions"].pop()
    _PROOFS.pop(source, None)


def copy_basic_identity_provenance(source_engine, state_directory, metadata, policy):
    """Copy only closed immutable provenance JSON into an unpublished store.

    This normal snapshot file copier grants no restore/compute permission;
    the actual selected restore actor still verifies the complete chain.
    """
    from .persistence import atomic_write_bytes
    from .whole_brain_catalog import InspectionScratch
    source_engine, state_directory = Path(source_engine).resolve(), Path(state_directory)
    files = {}
    for entry in identity_links(metadata):
        saved = entry["sourceRoot"]
        files[saved["path"]] = saved["sha256"], saved["bytes"]
        for key in ("sourceState", "targetState"):
            pointer = entry[key]
            files["state/" + pointer["generationManifest"]] = pointer["generationManifestSha256"], None
    with InspectionScratch(policy.reserve_ram) as scratch:
        for relative, (expected, expected_size) in files.items():
            source = (source_engine / relative).resolve(); source.relative_to(source_engine)
            before = source.stat(follow_symlinks=False)
            if not source.is_file() or source.is_symlink() or expected_size is not None and before.st_size != expected_size:
                raise ValueError("Basic provenance snapshot has another actual source file")
            scratch.admit(8 * before.st_size + 65536, "Basic identity provenance snapshot JSON")
            with source.open("rb") as handle:
                raw = handle.read(before.st_size + 1)
            stamp = lambda value: (value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
            if (len(raw) != before.st_size or hashlib.sha256(raw).hexdigest() != expected
                    or stamp(source.stat(follow_symlinks=False)) != stamp(before)):
                raise ValueError("Basic provenance snapshot source changed its exact immutable bytes")
            target = state_directory / Path(relative).relative_to("state")
            policy.require_disk(len(raw) + 65536, "Basic identity provenance snapshot")
            atomic_write_bytes(target, raw)
            with target.open("rb") as handle:
                copied = handle.read(len(raw) + 1)
            if len(copied) != len(raw) or hashlib.sha256(copied).hexdigest() != expected:
                raise ValueError("Basic provenance snapshot destination failed readback")
            del raw, copied
