"""Basic6/7 selected-MSS adapters for isolated weight candidates.

Basic's safe tensor containers hold its original packed streams and activity;
they are selected by Root/MSS, not legacy ``core.safetensors`` aliases. Native
publication adds immutable files, preserves existing databases and publishes
Root last. It never swaps or deletes files backing the quiescent live owner.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile

from .offload import MutableStateStore, DurableReplayBuffer, ResourcePolicy
from .persistence import read_json, snapshot_files


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _stamp(path):
    value = path.stat(follow_symlinks=False)
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Basic evolution source must be a regular owned file")
    before = _stamp(path)
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            result.update(block)
    if _stamp(path) != before:
        raise ValueError("Basic evolution source changed while hashing")
    return result.hexdigest()


def _inside(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or any(part in ("..", "") for part in relative.parts):
        raise ValueError("Basic evolution file escapes its selected engine")
    result = root.joinpath(relative)
    current = root
    if current.is_symlink(): raise ValueError("Basic evolution engine is a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink(): raise ValueError("Basic evolution file traverses a symlink")
    result.resolve().relative_to(root.resolve())
    return result


def is_basic_checkpoint(engine):
    metadata = read_json(Path(engine) / "brain.json")
    declaration = metadata.get("config", {}).get("native_architecture")
    return type(declaration) is dict and type(declaration.get("formatVersion")) is int and declaration["formatVersion"] in (6, 7)


def selected_basic_checkpoint(engine, *, policy=None):
    """Verify the real selected generation and return only its declared roles."""
    engine = Path(engine)
    root = _inside(engine, "brain.json")
    root_sha = _sha(root)
    metadata = read_json(root)
    declaration = metadata.get("config", {}).get("native_architecture")
    if type(declaration) is not dict or type(declaration.get("formatVersion")) is not int or declaration["formatVersion"] not in (6, 7):
        raise ValueError("This candidate is not a Basic6/7 checkpoint")
    from .native_architecture import validate_native_architecture
    validate_native_architecture(declaration)
    owner = metadata.get("brain_id")
    if not isinstance(owner, str) or not owner or not isinstance(metadata.get("basicNativeDomain"), dict) or not isinstance(metadata.get("basicBirth"), dict):
        raise ValueError("Basic evolution requires the saved native domain and birth provenance")
    if declaration["formatVersion"] == 7 and not isinstance(metadata.get("connected_regions"), dict):
        raise ValueError("Basic7 evolution requires its connected region ancestry")
    state = _inside(engine, "state")
    if not state.is_dir(): raise ValueError("Basic evolution has no selected state store")
    pointer = metadata.get("mutable_state")
    if type(pointer) is not dict: raise ValueError("Basic evolution has no Root-selected MSS generation")
    store = MutableStateStore(state, owner, policy or ResourcePolicy(engine))
    manifest = _inside(state, str(pointer.get("generationManifest", "")))
    if _sha(manifest) != pointer.get("generationManifestSha256"):
        raise ValueError("Basic selected generation manifest checksum changed")
    declared = read_json(manifest)
    for role in ("core", "plasticity", "optimizer"):
        spec = declared.get("roles", {}).get(role)
        if (type(spec) is not dict or type(spec.get("sha256")) is not str
                or re.fullmatch(r"[a-f0-9]{64}", spec["sha256"]) is None
                or spec.get("path") != "blobs/" + spec["sha256"] + ".safetensors"):
            raise ValueError("Basic selected neural role has an invalid exact identity")
        _inside(state, spec["path"])
    generation = store._generation(pointer)
    roles = {}
    for role in ("core", "plasticity", "optimizer"):
        spec = generation["roles"][role]
        path = _inside(state, spec["path"])
        if _sha(path) != spec["sha256"]: raise ValueError("Basic selected role checksum changed")
        roles[role] = path
    if generation.get("metadata", {}).get("basicNativeDomain") != metadata["basicNativeDomain"]:
        raise ValueError("Basic Root and selected generation disagree about their native domain")
    if _sha(root) != root_sha: raise ValueError("Basic Root changed during selection")
    return {"engine": engine, "metadata": metadata, "metadataSha256": root_sha,
        "pointer": pointer, "generation": generation, "roles": roles, "store": store}


def evolution_tensor_files(engine):
    engine = Path(engine)
    if not is_basic_checkpoint(engine):
        return ((engine / "core.safetensors", "core:"), (engine / "plasticity.safetensors", "plasticity:"))
    selected = selected_basic_checkpoint(engine)
    return ((selected["roles"]["core"], "core:"), (selected["roles"]["plasticity"], "plasticity:"))


def basic_bundle_checksum(engine):
    selected = selected_basic_checkpoint(engine)
    # Includes native owner/learning-head/RNG/activity metadata, all three exact
    # role digests and replay frontier. No filename/time-based invented state.
    body = {"format": "omni-basic-evolution-selected-state", "version": 1,
        "nativeArchitecture": selected["metadata"]["config"]["native_architecture"],
        "generation": selected["generation"], "basicBirth": selected["metadata"]["basicBirth"],
        "basicNativeDomain": selected["metadata"]["basicNativeDomain"]}
    return hashlib.sha256(_canonical(body)).hexdigest()


def _sqlite_digest(path, policy):
    _inside(path.parent, path.name)
    digest = hashlib.sha256()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.execute("PRAGMA cache_size=-256")
        connection.execute("BEGIN")
        if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Basic evolution database is corrupt")
        for statement in connection.iterdump():
            with policy.reserve_ram(len(statement) * 4 + 4096, "Basic weight candidate database equality"):
                raw = statement.encode("utf-8")
                digest.update(len(raw).to_bytes(8, "little")); digest.update(raw)
    return digest.hexdigest()


def _copy_immutable(source, destination, expected):
    """Never overwrite another committed immutable path, even on a race."""
    if destination.exists():
        if _sha(destination) != expected: raise ValueError("Basic candidate conflicts with an existing immutable file")
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".basic-candidate-", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        shutil.copyfile(source, temporary)
        if _sha(temporary) != expected or _sha(source) != expected:
            raise ValueError("Basic candidate copy changed its selected bytes")
        with temporary.open("rb") as handle: os.fsync(handle.fileno())
        try: os.link(temporary, destination)
        except FileExistsError:
            if _sha(destination) != expected: raise ValueError("Basic immutable destination changed during publication")
            return False
        else:
            return True
    finally:
        temporary.unlink(missing_ok=True)


def _replace_alias(source, destination, expected):
    descriptor, temporary = tempfile.mkstemp(prefix=".basic-selection-", dir=destination.parent)
    os.close(descriptor); temporary = Path(temporary)
    try:
        shutil.copyfile(source, temporary)
        if _sha(temporary) != expected or _sha(source) != expected:
            raise ValueError("Basic selection bytes changed before publication")
        with temporary.open("rb") as handle: os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally: temporary.unlink(missing_ok=True)


def install_basic_checkpoint(source_engine, destination_engine, *, policy=None):
    """Install one verified same-family native weight state, Root last.

    Existing immutable blobs remain available to the current quiescent owner
    and rollback. Existing SQLite stores are not replaced under open handles:
    their logical content must already match this no-training candidate.
    """
    source_engine, destination_engine = Path(source_engine), Path(destination_engine)
    if source_engine.resolve() == destination_engine.resolve(): raise ValueError("Basic selection must come from an isolated checkpoint")
    policy = policy or ResourcePolicy(destination_engine)
    source = selected_basic_checkpoint(source_engine, policy=policy)
    from .unlearning_fence import require_snapshot_source_fence
    require_snapshot_source_fence(source["metadata"]["brain_id"], source["metadata"], source_engine)
    current = selected_basic_checkpoint(destination_engine, policy=policy)
    if (source["metadata"]["brain_id"] != current["metadata"]["brain_id"] or
            source["metadata"]["config"]["native_architecture"] != current["metadata"]["config"]["native_architecture"]):
        raise ValueError("Basic weight installation cannot change owner or architecture")
    if source["generation"]["replay"] != current["generation"]["replay"]:
        raise ValueError("A Basic direct-weight candidate cannot replace learned replay")
    replay = DurableReplayBuffer(_inside(destination_engine, "state/replay.sqlite3"), policy, read_only=True)
    replay.verify_checkpoint(source["generation"]["replay"])
    temporary = Path(tempfile.mkdtemp(prefix=".basic-evolution-selection-", dir=destination_engine))
    staged = temporary / "engine"
    try:
        from .checkpoint_file_cache import hold_private_copied_shard, private_stage_identity
        stage_identity = private_stage_identity(temporary)
        from .persistence import snapshot_required_bytes
        policy.require_disk(snapshot_required_bytes(source_engine, resource_policy=policy), "Basic complete isolated selection stage")
        snapshot_files(source_engine, staged, resource_policy=policy)
        selected = selected_basic_checkpoint(staged, policy=policy)
        if selected["metadataSha256"] != source["metadataSha256"]:
            raise ValueError("Basic selection stage changed its original Root bytes")
        aliases = {"brain.json", "state/manifest.json"}
        for path in sorted(staged.rglob("*")):
            if path.is_symlink(): raise ValueError("Basic selection stage contains a symlink")
            if path.is_dir(): continue
            relative = path.relative_to(staged).as_posix()
            if relative in aliases: continue
            destination = _inside(destination_engine, relative)
            if destination.exists() and path.suffix == ".sqlite3":
                # Replay checkpoint equality was checked above; dump equality
                # also preserves exact provenance/rows without replacing live DBs.
                if _sqlite_digest(path, policy) != _sqlite_digest(destination, policy):
                    raise ValueError("Basic weight candidate changed a retained database")
            elif (stage_identity is not None and _copy_immutable is _ORIGINAL_IMMUTABLE_COPY
                    and _copy_immutable.__code__ is _ORIGINAL_IMMUTABLE_CODE and path.suffix == ".safetensors"):
                with hold_private_copied_shard(temporary, stage_identity, path) as shard:
                    copied = _copy_immutable(path, destination, _sha(path))
                    if (copied is True and shard is not None and _copy_immutable is _ORIGINAL_IMMUTABLE_COPY
                            and _copy_immutable.__code__ is _ORIGINAL_IMMUTABLE_CODE):
                        shard.completed_copy()
            else: _copy_immutable(path, destination, _sha(path))
        if _sha(destination_engine / "brain.json") != current["metadataSha256"]:
            raise ValueError("Basic live selection changed before Root publication")
        if _sha(source_engine / "brain.json") != source["metadataSha256"]:
            raise ValueError("Basic isolated selection changed before Root publication")
        # The pointer alias is not authoritative over Root; old generations
        # remain complete if interruption occurs before the final rename.
        pointer = staged / "state/manifest.json"
        if pointer.is_file(): _replace_alias(pointer, destination_engine / "state/manifest.json", _sha(pointer))
        _replace_alias(staged / "brain.json", destination_engine / "brain.json", source["metadataSha256"])
    finally:
        # Cleanup is not a second commit. A retained private stage is harmless
        # and recoverable if Windows briefly holds a copied file open.
        shutil.rmtree(temporary, ignore_errors=True)


_ORIGINAL_IMMUTABLE_COPY, _ORIGINAL_IMMUTABLE_CODE = _copy_immutable, _copy_immutable.__code__


__all__ = ["is_basic_checkpoint", "selected_basic_checkpoint", "evolution_tensor_files", "basic_bundle_checksum", "install_basic_checkpoint"]
