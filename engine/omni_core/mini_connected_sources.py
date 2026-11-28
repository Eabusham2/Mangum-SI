"""Prepare and reverify the exact retained source set for a future Mini loader.

The private stage contains original Mini host bytes and their application
closure under separate region paths. It never writes a runnable engine Root.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import struct

import torch

from .bounded_tensor_io import BoundedTensorFile
from .mini_adaptive_application import mini_born_plan
from .mini_connected_layout import (
    is_mini_connected_digest, is_mini_connected_id, make_mini_connected_architecture,
    mini_region_engine_path, validate_mini_connected_architecture,
)
from .mini_creation_origin import _owned_file
from .mini_native_architecture import FRESH_RUNTIME_PROFILES, FRESH_VERSION
from .mini_native_host_checkpoint import _FORMAT as _MINI_HOST_FORMAT, require_mini_host_factor_extents
from .mini_snapshot_transport import _selection, _snapshot_facts
from .offload import ResourcePolicy
from .persistence import atomic_write_json, snapshot_files
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import require_snapshot_source_fence


_MANIFEST = "mini-connected-sources.json"
_WINDOW = 65536


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini connected source assembly was cancelled")


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Mini connected source contains duplicate JSON fields")
        result[key] = value
    return result


@contextmanager
def _record(root, name, policy):
    file = _owned_file(root, name)
    size = file.stat(follow_symlinks=False).st_size
    with policy.reserve_ram(size * 12 + _WINDOW, "Mini connected selected metadata"), _owned_fd(root, name, size) as fd:
        with os.fdopen(os.dup(fd), "rb") as stream:
            raw = stream.read(size + 1)
        if len(raw) != size:
            raise ValueError("Mini connected source metadata changed while reading")
        value = json.loads(raw, object_pairs_hook=_unique_json)
        if type(value) is not dict:
            raise ValueError("Mini connected selected metadata is not a closed object")
        yield value, hashlib.sha256(raw).hexdigest()


def _retained_expert_count(metadata):
    count = metadata.get("expert_count", 0)
    if type(count) is not int or not 0 <= count <= (1 << 53) - 1:
        raise ValueError("Mini connected source has an invalid retained expert count")
    return count


def _require_mini_native_host(engine, role, config, policy, expected_expert_count):
    # A forged root may rehash a foreign core. Check the actual host header
    # and original constructor seal without opening/allocating a decoder.
    relative = "state/" + role["path"]
    path = _owned_file(engine, relative)
    with _owned_fd(engine, relative, role["bytes"]) as fd:
        prefix = os.read(fd, 8)
        amount = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 0 < amount <= min(role["bytes"] - 8, 100_000_000):
            raise ValueError("Mini connected source has no bounded native host header")
        with policy.reserve_ram(3 * amount + _WINDOW, "Mini connected native host header"):
            reader = BoundedTensorFile(path, chunk_bytes=_WINDOW)
            topology = reader.specs.get("memory_topology")
            plan = mini_born_plan(config)
            if (set(reader.metadata) != {"format", "plan", "owners", "controls"}
                    or reader.metadata["format"] != _MINI_HOST_FORMAT
                    or reader.metadata["plan"] != plan.record_sha256
                    or len(reader.specs) != role["tensorCount"] or topology is None
                    or topology.dtype is not torch.uint8 or topology.shape != (topology.byte_count,)
                    or topology.byte_count < 1 or not any(name.endswith("._mini_packed_weights") for name in reader.specs)):
                raise ValueError("Mini connected source does not own the selected LittleBit native host")
            experts = require_mini_host_factor_extents(reader, plan, config.native_architecture["runtimeProfile"])
            if len(experts) != expected_expert_count:
                raise ValueError("Mini connected retained Root differs from its exact native expert census")


def _parent_selection(engine, source_id, expected_root_sha, policy):
    with _record(engine, "brain.json", policy) as (metadata, digest):
        config = metadata.get("config")
        descriptor = config.get("native_architecture") if type(config) is dict else None
        if (type(descriptor) is not dict or type(descriptor.get("formatVersion")) is not int
                or descriptor["formatVersion"] != FRESH_VERSION or descriptor.get("architectureChoice") != "mini"
                or descriptor.get("runtimeProfile") not in FRESH_RUNTIME_PROFILES):
            raise ValueError("Mini connected sources require original format-8 LittleBit parents")
        if (digest != expected_root_sha or metadata.get("brain_id") != source_id
                or config.get("origin_kind") != "ground-up" or metadata.get("release_format") != "stable-1.0"):
            raise ValueError("Mini connected source differs from its selected LittleBit source Root")
        require_snapshot_source_fence(source_id, metadata, engine)
        pointer = metadata.get("mutable_state")
        if type(pointer) is not dict or type(pointer.get("generationManifest")) is not str:
            raise ValueError("Mini connected source has no selected MSS generation")
        manifest = _owned_file(engine, "state/" + pointer["generationManifest"])
        with policy.reserve_ram(manifest.stat().st_size * 12 + _WINDOW, "Mini connected MSS manifest"):
            config, generation = _selection(engine, metadata)
            _require_mini_native_host(engine, generation["roles"]["core"], config, policy, _retained_expert_count(metadata))
        return {"sourceId": source_id, "sourceFormatVersion": FRESH_VERSION, "hardwareTier": config.hardware_tier,
                "dModel": config.d_model, "vsaDimensions": config.vsa_dim,
                "nativeArchitectureSha256": descriptor["sha256"], "rootSha256": digest,
                "stateGeneration": pointer["activeGeneration"], "generationManifestSha256": pointer["generationManifestSha256"],
                "parameterChecksum": generation["metadata"]["parameterChecksum"], "roles": generation["roles"]}


def _tree_seal(root, policy, cancelled, *, destination=None):
    """Bind actual regular files; with a destination, copy the same held FDs."""
    digest = hashlib.sha256(b"omni-mini-connected-source-tree-1\0")
    count = 0
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Mini connected source must be a plain owned directory")
    if destination is not None:
        destination.mkdir(mode=0o700)

    def walk(directory):
        nonlocal count
        _check(cancelled)
        with os.scandir(directory) as entries:
            allowance = sum(len(item.name.encode()) * 4 + 1024 for item in entries)
        with policy.reserve_ram(allowance + _WINDOW, "Mini connected source tree names"):
            with os.scandir(directory) as entries:
                names = []
                for entry in entries:
                    allowance -= len(entry.name.encode()) * 4 + 1024
                    if allowance < 0:
                        raise ValueError("Mini connected source tree changed during admission")
                    names.append(entry.name)
            if allowance:
                raise ValueError("Mini connected source tree changed during admission")
            for name in sorted(names):
                _check(cancelled)
                path = directory / name
                info = path.stat(follow_symlinks=False)
                relative = path.relative_to(root)
                target = None if destination is None else destination / relative
                if stat.S_ISDIR(info.st_mode) and not path.is_symlink():
                    if target is not None:
                        target.mkdir(mode=0o700)
                    walk(path)
                    continue
                if not stat.S_ISREG(info.st_mode) or path.is_symlink():
                    raise ValueError("Mini connected source cannot borrow a linked or special file")
                file_digest = hashlib.sha256()
                with _owned_fd(root, relative.as_posix(), info.st_size) as fd:
                    if target is None:
                        for chunk in iter(lambda: os.read(fd, _WINDOW), b""):
                            _check(cancelled)
                            file_digest.update(chunk)
                    else:
                        policy.require_disk(info.st_size + _WINDOW, "Mini connected immutable parent origin")
                        with target.open("xb") as stream:
                            for chunk in iter(lambda: os.read(fd, _WINDOW), b""):
                                _check(cancelled)
                                file_digest.update(chunk)
                                stream.write(chunk)
                            stream.flush()
                            os.fsync(stream.fileno())
                count += 1
                digest.update(json.dumps([relative.as_posix(), info.st_size, file_digest.hexdigest()],
                                         separators=(",", ":"), ensure_ascii=True).encode() + b"\n")

    walk(root)
    return {"fileCount": count, "closureSha256": digest.hexdigest()}


def _origin_sha(engine, source_id, architecture_sha, policy):
    origin = engine / "origin"
    if not origin.exists() and not origin.is_symlink():
        return None
    with _record(origin, "brain.json", policy) as (metadata, digest):
        require_snapshot_source_fence(source_id, metadata, origin)
    row = _parent_selection(origin, source_id, digest, policy)
    if row["nativeArchitectureSha256"] != architecture_sha:
        raise ValueError("Mini connected origin differs from its original parent architecture")
    return digest


def _retained_region(engine, index, source_id, root_sha, policy, cancelled):
    row = _parent_selection(engine, source_id, root_sha, policy)
    # The generic snapshot writer seals SQLite images against the original
    # replay/conversation/working-memory state; recheck that closed artifact.
    with _record(engine, "brain.json", policy) as (metadata, _digest):
        _snapshot_facts(engine, metadata)
    origin_sha = _origin_sha(engine, source_id, row["nativeArchitectureSha256"], policy)
    return {**row, "path": mini_region_engine_path(index), "originRootSha256": origin_sha,
            **_tree_seal(engine, policy, cancelled)}


def stage_mini_connected_sources(destination, graph_id, declarations, *, policy, cancelled=None):
    """Copy already frozen solo Mini selections; seal their graph inputs last.

    `rootSha256` identifies each caller's reviewed original engine Root, not
    Main's separate whole-parent generation identity. Each declaration must
    name a frozen parent engine. This stage never acquires or mutates one.
    """
    if (type(policy) is not ResourcePolicy or not is_mini_connected_id(graph_id)
            or type(declarations) is not tuple or len(declarations) < 2
            or cancelled is not None and not callable(cancelled)):
        raise ValueError("Mini connected assembly requires a distinct graph and its frozen parents")
    destination = Path(destination)
    if destination.exists() or destination.is_symlink() or not destination.parent.is_dir() or destination.parent.is_symlink():
        raise FileExistsError("Mini connected assembly needs a new private stage")
    destination = destination.resolve()
    parents = []
    sources, engines = {graph_id}, set()
    links = len(declarations) + 3 * len(declarations) * (len(declarations) - 1)
    with policy.reserve_ram(_WINDOW + len(declarations) * 8192 + links * 2048, "Mini connected directed graph data"):
        for declaration in declarations:
            _check(cancelled)
            if (type(declaration) is not dict or set(declaration) != {"brainId", "enginePath", "rootSha256"}
                    or not is_mini_connected_id(declaration["brainId"]) or declaration["brainId"] in sources
                    or not is_mini_connected_digest(declaration["rootSha256"])):
                raise ValueError("Mini connected assembly changed an exact parent identity or Root seal")
            engine = Path(declaration["enginePath"])
            if engine.is_symlink() or not engine.is_dir():
                raise ValueError("Mini connected source is not an owned engine directory")
            engine = engine.resolve()
            if engine in engines or destination.is_relative_to(engine.parent) or engine.is_relative_to(destination):
                raise ValueError("Mini connected parents and their destination must be distinct")
            row = _parent_selection(engine, declaration["brainId"], declaration["rootSha256"], policy)
            origin_sha = _origin_sha(engine, row["sourceId"], row["nativeArchitectureSha256"], policy)
            parents.append((engine, row, origin_sha))
            engines.add(engine)
            sources.add(row["sourceId"])

        _check(cancelled)
        destination.mkdir(mode=0o700)
        regions = []
        # An incomplete private stage remains inert: it has neither this
        # manifest nor a runnable Root. Its caller owns retirement/retry.
        for index, (engine, row, origin_sha) in enumerate(parents):
            _check(cancelled)
            retained = destination / mini_region_engine_path(index)
            snapshot_files(engine, retained, resource_policy=policy)
            if origin_sha is not None:
                _tree_seal(engine / "origin", policy, cancelled, destination=retained / "origin")
            region = _retained_region(retained, index, row["sourceId"], row["rootSha256"], policy, cancelled)
            if region["originRootSha256"] != origin_sha or any(region[key] != saved for key, saved in row.items()):
                raise ValueError("Mini connected staging changed an original selected LittleBit source")
            if (_parent_selection(engine, row["sourceId"], row["rootSha256"], policy) != row
                    or _origin_sha(engine, row["sourceId"], row["nativeArchitectureSha256"], policy) != origin_sha):
                raise ValueError("Mini connected source changed while sealing its independent stage")
            regions.append(region)
        architecture = make_mini_connected_architecture(graph_id, regions)
        _check(cancelled)
        atomic_write_json(destination / _MANIFEST, architecture)
        return architecture


def verify_mini_connected_sources(destination, expected_sha256, *, policy, cancelled=None):
    """Resolve the existing exact native region inputs, never a new target brain."""
    if type(policy) is not ResourcePolicy or not is_mini_connected_digest(expected_sha256):
        raise ValueError("Mini connected verification requires the selected format-9 descriptor hash")
    destination = Path(destination)
    with _record(destination, _MANIFEST, policy) as (manifest, _digest):
        architecture = validate_mini_connected_architecture(manifest)
        if architecture["sha256"] != expected_sha256:
            raise ValueError("Mini connected stage has another selected descriptor")
        sources = []
        for index, expected in enumerate(architecture["regions"]):
            _check(cancelled)
            relative = Path(expected["path"])
            engine = destination
            for part in relative.parts:
                engine = engine / part
                if engine.is_symlink():
                    raise ValueError("Mini connected stage cannot follow a linked region")
            actual = _retained_region(engine, index, expected["sourceId"], expected["rootSha256"], policy, cancelled)
            if actual != expected:
                raise ValueError("Mini connected stage lost an actual selected LittleBit source or file")
            sources.append(engine)
        return tuple(sources)
