"""Private format-9 descriptor/link-bank transport. Never publishes a Root."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import struct
import uuid

import torch

from .bounded_tensor_io import BoundedTensorFile
from .mini_connected_application import _BANKS_DIR, _STAGE, _storage, _validate_root
from .mini_connected_layout import (
    is_mini_connected_digest, is_mini_connected_id, make_mini_connected_architecture,
    mini_connected_connection_roles, mini_connected_selector_sources, validate_mini_connected_architecture,
)
from .mini_connected_link_checkpoint import _FORMAT as _BANK_FORMAT
from .mini_connected_links import _link_layout, _link_path
from .mini_connected_sources import _MANIFEST, _check, _record, _retained_region, _unique_json, verify_mini_connected_sources
from .mini_creation_origin import _owned_file
from .mini_paged_owner import _stream_sizes
from .offload import ResourcePolicy
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import require_snapshot_source_fence


_WINDOW = 65536


@dataclass(frozen=True)
class MiniConnectedLinkRebind:
    architecture: dict
    selected_link_bank: dict


def _directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or path.resolve(strict=True) != path:
        raise ValueError("Connected Mini identity staging needs an unlinked owned directory")
    return info.st_dev, info.st_ino


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _padded_header(value):
    wire = _json(value)
    return wire + b" " * ((-len(wire)) % 8)


def _candidate_file(path, created):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        info = os.fstat(fd)
        created.append((path, (info.st_dev, info.st_ino)))
        return os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        raise


def _checked_bank_header(raw, source_path, identity, descriptor):
    header = json.loads(raw, object_pairs_hook=_unique_json)
    if type(header) is not dict or _padded_header(header) != raw:
        raise ValueError("Connected Mini identity staging needs the original native link-bank header")
    reader = BoundedTensorFile(source_path, chunk_bytes=_WINDOW)
    if reader._identity != identity:
        raise ValueError("Connected Mini identity staging lost its held source bank")
    meta = reader.metadata
    if (set(meta) != {"format", "plan", "owners", "controls"} or meta["format"] != _BANK_FORMAT
            or meta["plan"] != descriptor["sha256"] or json.loads(meta["controls"], object_pairs_hook=_unique_json) != {}):
        raise ValueError("Connected Mini identity staging found another selected bank plan")
    roles = mini_connected_connection_roles(descriptor)
    owners = json.loads(meta["owners"], object_pairs_hook=_unique_json)
    if type(owners) is not dict or set(owners) != {role["name"] for role in roles}:
        raise ValueError("Connected Mini link-bank owner census differs")
    streams = {}
    for role in roles:
        sizes = _stream_sizes(_link_layout(role), role["bias"])
        seal = owners[role["name"]]
        if (type(seal) is not list or len(seal) != 2 or type(seal[0]) is not int or not 0 <= seal[0] < 1 << 63
                or type(seal[1]) is not list or len(seal[1]) != len(sizes)
                or any(not is_mini_connected_digest(digest) for digest in seal[1])):
            raise ValueError("Connected Mini link-bank revision or stream seal differs")
        for (name, size), digest in zip(sizes.items(), seal[1], strict=True):
            path = f"{_link_path(role)}.owner.{name}"
            spec = reader.specs.get(path)
            if spec is None or spec.dtype is not torch.uint8 or spec.shape != (size,) or spec.byte_count != size:
                raise ValueError("Connected Mini link-bank typed stream extent differs")
            streams[path] = spec, digest
    if set(reader.specs) != set(streams):
        raise ValueError("Connected Mini link-bank contains an unexpected stream")
    return header, owners, streams


def _bank_header(raw, source_path, identity, old, new):
    header, _, streams = _checked_bank_header(raw, source_path, identity, old)
    header["__metadata__"]["plan"] = new["sha256"]
    rebound = _padded_header(header)
    if len(rebound) != len(raw):
        raise ValueError("Connected Mini identity staging cannot change tensor offsets")
    return rebound, sorted(streams.values(), key=lambda row: row[0].offset)


def _copy_bank(engine, receipt, old, new, target, policy, cancelled, created):
    relative, extent = receipt["path"], receipt["bytes"]
    path = _owned_file(engine, relative)
    with _owned_fd(engine, relative, extent) as held, os.fdopen(os.dup(held), "rb") as source:
        prefix = source.read(8)
        amount = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        roles = len(mini_connected_connection_roles(old))
        if not 0 < amount <= min(extent - 8, _WINDOW + 8192 * roles, 100_000_000):
            raise ValueError("Connected Mini selected link bank exceeds its bounded header")
        with policy.reserve_ram(8 * amount + 4 * _WINDOW + 4096 * roles, "Connected Mini link identity transport"):
            raw = source.read(amount)
            if len(raw) != amount:
                raise ValueError("Connected Mini selected link bank was truncated")
            source_id = BoundedTensorFile._source_identity(os.fstat(held))
            rebound, streams = _bank_header(raw, path, source_id, old, new)
            original_hash, new_hash = sha256(prefix + raw), sha256(prefix + rebound)
            position = 8 + amount
            with _candidate_file(target, created) as output:
                output.write(prefix)
                output.write(rebound)
                for spec, expected in streams:
                    if position != spec.offset or position + spec.byte_count > extent:
                        raise ValueError("Connected Mini link-bank stream offsets differ")
                    checksum, remaining = sha256(), spec.byte_count
                    while remaining:
                        _check(cancelled)
                        chunk = source.read(min(_WINDOW, remaining))
                        if not chunk:
                            raise ValueError("Connected Mini selected link stream was truncated")
                        output.write(chunk)
                        checksum.update(chunk)
                        original_hash.update(chunk)
                        new_hash.update(chunk)
                        remaining -= len(chunk)
                        position += len(chunk)
                    if checksum.hexdigest() != expected:
                        raise ValueError("Connected Mini selected link stream checksum differs from its owner seal")
                if (position != extent or source.read(1) or original_hash.hexdigest() != receipt["sha256"]
                        or output.tell() != extent):
                    raise ValueError("Connected Mini selected source bank checksum or extent differs")
                output.flush()
                os.fsync(output.fileno())
                target_id = BoundedTensorFile._source_identity(os.fstat(output.fileno()))
            return ({"format": _BANK_FORMAT, "descriptorSha256": new["sha256"], "bytes": extent,
                "sha256": new_hash.hexdigest()}, source_id, target_id)


def rebind_mini_connected_descriptor_and_bank(
    source_storage: Path, target_storage: Path, *, expected_root_sha256: str, policy: ResourcePolicy,
    cancelled: Callable[[], bool] | None = None,
) -> MiniConnectedLinkRebind:
    """Re-seal one verified archive selection into an unpublished fresh-ID stage.

    The caller already copied the exact `mini-connected-sources/regions` tree.
    Only a descriptor and one selected bank candidate are produced here.
    """
    if (type(policy) is not ResourcePolicy or not is_mini_connected_digest(expected_root_sha256)
            or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini identity staging needs its exact selected source Root and resource policy")
    _check(cancelled)
    source, target = _storage(source_storage), _storage(target_storage)
    source_id, target_id = source.parent.name, target.parent.name
    if (not is_mini_connected_id(target_id) or source_id == target_id or source.is_relative_to(target.parent)
            or target.is_relative_to(source.parent)):
        raise ValueError("Connected Mini identity staging requires distinct original and fresh graph owners")
    stage, source_stage = target / _STAGE, source / _STAGE
    regions, banks = stage / "regions", target / _BANKS_DIR
    manifest = stage / _MANIFEST
    watched = {path: _directory(path) for path in (target.parent, target, stage, regions)}
    created, bank_owner = [], None

    def require_target(*, has_manifest=False):
        _check(cancelled)
        if (any(_directory(path) != seen for path, seen in watched.items()) or any(os.path.lexists(target / name)
                for name in ("brain.json", "mini-connected-origin.json")) or
                {path.name for path in stage.iterdir()} != ({"regions", _MANIFEST} if has_manifest else {"regions"})):
            raise ValueError("Connected Mini identity staging lost its original unpublished target")
        if (bank_owner is None and os.path.lexists(banks)) or (bank_owner is not None and _directory(banks) != bank_owner):
            raise ValueError("Connected Mini identity staging lost its private output banks directory")

    try:
        require_target()
        with _record(source, "brain.json", policy) as (root, source_sha), _record(source_stage, _MANIFEST, policy) as (saved, _):
            if source_sha != expected_root_sha256:
                raise ValueError("Connected Mini identity staging selected source Root is stale")
            receipt = _validate_root(root, source_id)
            require_snapshot_source_fence(source_id, root, source)
            require_snapshot_source_fence(target_id, {}, target)
            old = validate_mini_connected_architecture(saved)
            if old["graphId"] != source_id or old["sha256"] != root["architectureSha256"]:
                raise ValueError("Connected Mini selected source Root changed its original descriptor")
            verify_mini_connected_sources(source_stage, old["sha256"], policy=policy, cancelled=cancelled)
            new = make_mini_connected_architecture(target_id, old["regions"],
                inherited_selector_sources=mini_connected_selector_sources(old))
            if {path.name for path in regions.iterdir()} != {str(index) for index, _ in enumerate(new["regions"])}:
                raise ValueError("Connected Mini staged target lost its exact retained regions")
            for index, region in enumerate(new["regions"]):
                slot = regions / str(index)
                watched[slot] = _directory(slot)
                if {path.name for path in slot.iterdir()} != {"engine"} or _retained_region(stage / region["path"], index,
                        region["sourceId"], region["rootSha256"], policy, cancelled) != region:
                    raise ValueError("Connected Mini staged target changed an original retained region")
            wire = _json(new)
            policy.require_disk(receipt["bytes"] + len(wire), "Connected Mini unpublished re-key bank and descriptor")
            require_target()
            banks.mkdir(mode=0o700)
            bank_owner = _directory(banks)
            destination = banks / f"{uuid.uuid4().hex}.safetensors"
            rebound, source_bank_id, bank_id = _copy_bank(source, receipt, old, new, destination, policy, cancelled, created)
            # Held source Root/manifest still recheck on exit, before any result.
            require_target()
            with _candidate_file(manifest, created) as output:
                output.write(wire)
                output.flush()
                os.fsync(output.fileno())
                manifest_id = BoundedTensorFile._source_identity(os.fstat(output.fileno()))
            verify_mini_connected_sources(stage, new["sha256"], policy=policy, cancelled=cancelled)
        require_target(has_manifest=True)
        for path, identity in ((destination, bank_id), (manifest, manifest_id),
                               (_owned_file(source, receipt["path"]), source_bank_id)):
            if BoundedTensorFile._source_identity(path.lstat()) != identity:
                raise ValueError("Connected Mini identity staging lost a selected file before acknowledgement")
        return MiniConnectedLinkRebind(new, {**rebound, "path": destination.relative_to(target).as_posix()})
    except BaseException:
        for path, owner in reversed(created):
            try:
                if (path.parent == banks and _directory(banks) == bank_owner
                        or path.parent == stage and _directory(stage) == watched[stage]):
                    info = path.lstat()
                    if (info.st_dev, info.st_ino) == owner:
                        path.unlink()
            except (OSError, ValueError):
                pass  # Never retire another inode after a lost staging witness.
        try:
            if bank_owner is not None and _directory(banks) == bank_owner:
                banks.rmdir()
        except (OSError, ValueError):
            pass
        raise
