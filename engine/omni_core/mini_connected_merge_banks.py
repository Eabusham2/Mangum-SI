"""Copy selected directed LittleBit streams into a private flat assembly bank.

This is file staging, not a Root publisher. Inherited modality selectors keep
their native original shapes as separate group owners; the template's new
joint selector is never misrepresented as an inherited operator.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
from typing import BinaryIO
import uuid

from .bounded_tensor_io import BoundedTensorFile, TensorSpec
from .mini_connected_application import _BANK_PATH, _BANKS_DIR
from .mini_connected_identity_rebind import _candidate_file, _checked_bank_header, _directory, _padded_header
from .mini_connected_layout import is_mini_connected_digest, mini_connected_connection_roles, validate_mini_connected_architecture
from .mini_connected_link_checkpoint import _FORMAT, _digest
from .mini_connected_links import _link_layout, _link_path
from .mini_connected_sources import _check
from .mini_creation_origin import _owned_file
from .mini_paged_owner import _stream_sizes
from .offload import ResourcePolicy
from .ultra_whole_brain_catalog import _owned_fd


_WINDOW = 65536
_GEOMETRY = ("kind", "rows", "columns", "ranks", "bias", "payloadBytes")


@dataclass(frozen=True, slots=True)
class MiniConnectedBankSelection:
    engine: Path
    descriptor: dict
    receipt: dict


@dataclass(slots=True)
class _Bank:
    source: BinaryIO
    owners: dict
    streams: dict[str, tuple[TensorSpec, str]]


@contextmanager
def _open_bank(selection, descriptor, policy, cancelled):
    engine, receipt = Path(selection.engine), selection.receipt
    _directory(engine)
    if (type(receipt) is not dict or set(receipt) != {"format", "path", "bytes", "sha256", "descriptorSha256"}
            or receipt["format"] != _FORMAT or receipt["descriptorSha256"] != descriptor["sha256"]
            or type(receipt["path"]) is not str or not _BANK_PATH.fullmatch(receipt["path"])
            or type(receipt["bytes"]) is not int or receipt["bytes"] <= 8 or not is_mini_connected_digest(receipt["sha256"])):
        raise ValueError("Connected Mini directed transfer needs an exact selected bank receipt")
    relative, size = receipt["path"], receipt["bytes"]
    path = _owned_file(engine, relative)
    with _owned_fd(engine, relative, size) as fd, os.fdopen(os.dup(fd), "rb") as source:
        prefix = source.read(8)
        header = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        count = len(mini_connected_connection_roles(descriptor))
        if not 0 < header <= min(size - 8, _WINDOW + 8192 * count, 100_000_000):
            raise ValueError("Connected Mini selected merge-bank header exceeds its admitted layout")
        with policy.reserve_ram(8 * header + 4096 * count + 3 * _WINDOW, "Connected Mini exact merge-bank inventory"):
            encoded = source.read(header)
            if len(encoded) != header or _digest(source, cancelled) != receipt["sha256"]:
                raise ValueError("Connected Mini selected merge-bank checksum differs")
            _, owners, streams = _checked_bank_header(encoded, path, BoundedTensorFile._source_identity(os.fstat(fd)), descriptor)
            yield _Bank(source, owners, streams)


def _inherited_roles(target, parents):
    # Every retained regional slot must carry the exact original descriptor
    # receipt, not merely an equal width or a similarly named ancestor.
    regions = {region["sourceId"]: (index, region) for index, region in enumerate(target["regions"])}
    links = {(row["kind"], row["source"], row["target"]): row for row in target["links"]}
    source_ids, assigned, result = {target["graphId"].upper()}, set(), {}
    target_groups = {row["sourceGraphId"]: row for row in target.get("inheritedModalitySelectors", ())}
    mapped_groups = set()
    for parent_index, parent in enumerate(parents, 1):
        graph = parent["graphId"].upper()
        if graph in source_ids or graph in {source.upper() for source in regions}:
            raise ValueError("Connected Mini directed transfer needs distinct parent graph and region owners")
        source_ids.add(graph)
        indices = []
        for row in parent["regions"]:
            match = regions.get(row["sourceId"])
            if match is None or row != {**match[1], "path": row["path"]}:
                raise ValueError("Connected Mini directed transfer lost an original region checkpoint")
            index = match[0]
            if index in assigned:
                raise ValueError("Connected Mini directed transfer has overlapping parent region owners")
            indices.append(index)
            assigned.add(index)
        if indices != list(range(indices[0], indices[0] + len(indices))):
            raise ValueError("Connected Mini directed transfer changed the original region order")
        for role in parent["links"]:
            target_role = links[(role["kind"], indices[role["source"]], indices[role["target"]])]
            if any(target_role[key] != role[key] for key in _GEOMETRY):
                raise ValueError("Connected Mini directed transfer cannot reinitialize or resize an inherited link")
            result[target_role["name"]] = (parent_index, role)
        if target_groups:
            first = indices[0]
            inherited = [(parent["graphId"], parent["sha256"], None, first, len(indices), parent["modalitySelector"])]
            inherited += [(item["sourceGraphId"], item["sourceArchitectureSha256"], item["sourceRootSha256"],
                first + item["firstRegion"], item["regionCount"], item["selector"])
                for item in parent.get("inheritedModalitySelectors", ())]
            for name, architecture_sha, root_sha, start, count, role in inherited:
                target_group = target_groups.get(name)
                if (target_group is None or name in mapped_groups or target_group["sourceArchitectureSha256"] != architecture_sha
                        or root_sha is not None and target_group["sourceRootSha256"] != root_sha
                        or target_group["firstRegion"] != start or target_group["regionCount"] != count
                        or any(target_group["selector"][key] != role[key] for key in (*_GEOMETRY, "initialization"))):
                    raise ValueError("Connected Mini directed transfer lost an exact original modality selector group")
                mapped_groups.add(name)
                result[target_group["selector"]["name"]] = (parent_index, role)
    if mapped_groups != target_groups.keys():
        raise ValueError("Connected Mini directed transfer refused a selector group without its original bank")
    return result


def _copy(source, spec, expected, output, digest, cancelled):
    source.seek(spec.offset)
    remaining = spec.byte_count
    observed = sha256()
    while remaining:
        _check(cancelled)
        block = source.read(min(remaining, _WINDOW))
        if not block:
            raise ValueError("Connected Mini inherited projection stream ended before its extent")
        observed.update(block)
        digest.update(block)
        output.write(block)
        remaining -= len(block)
    if observed.hexdigest() != expected:
        raise ValueError("Connected Mini inherited projection stream checksum differs from its sealed owner")


def stage_mini_connected_directed_bank(engine, architecture, template, parents, *, policy, cancelled=None):
    """Build a separate unpublished bank; never reopen or run a neural owner.

    The caller supplies only private reviewed selections. The original bank
    remains intact; cross-parent edges and the new top-level selector come
    from the destination template, never a guessed or overwritten source.
    """
    if (type(policy) is not ResourcePolicy or type(parents) is not tuple or not parents
            or any(type(parent) is not MiniConnectedBankSelection for parent in parents)
            or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini directed transfer needs owned selected parents and a bounded policy")
    _check(cancelled)
    engine = Path(engine)
    architecture = validate_mini_connected_architecture(architecture)
    selected = tuple(validate_mini_connected_architecture(parent.descriptor) for parent in parents)
    target_owner, bank_owner = _directory(engine), _directory(engine / _BANKS_DIR)
    locations = [Path(parent.engine) for parent in parents]
    if len(set([engine, *locations])) != len(parents) + 1 or any(
            parent.is_relative_to(engine) or engine.is_relative_to(parent) for parent in locations):
        raise ValueError("Connected Mini directed transfer needs distinct source and target directories")
    inherited = _inherited_roles(architecture, selected)
    basename = f"{uuid.uuid4().hex}.safetensors"
    relative = f"{_BANKS_DIR}/{basename}"
    output = engine / relative
    created = []
    try:
        with ExitStack() as held:
            base = MiniConnectedBankSelection(engine, architecture, template)
            banks = [held.enter_context(_open_bank(selection, descriptor, policy, cancelled))
                     for selection, descriptor in zip((base, *parents), (architecture, *selected), strict=True)]
            roles = mini_connected_connection_roles(architecture)
            held.enter_context(policy.reserve_ram(12 * _WINDOW + 8192 * len(roles), "Connected Mini remapped merge-bank inventory"))
            owners, header, ordered, cursor = {}, {}, [], 0
            for role in roles:
                _check(cancelled)
                source_index, original = inherited.get(role["name"], (0, role))
                bank = banks[source_index]
                owners[role["name"]] = bank.owners[original["name"]]
                for name, size in _stream_sizes(_link_layout(role), role["bias"]).items():
                    spec, expected = bank.streams[f"{_link_path(original)}.owner.{name}"]
                    header[f"{_link_path(role)}.owner.{name}"] = {"dtype": "U8", "shape": [size], "data_offsets": [cursor, cursor + size]}
                    ordered.append((bank.source, spec, expected))
                    cursor += size
            header["__metadata__"] = {"format": _FORMAT, "plan": architecture["sha256"], "controls": "{}",
                "owners": json.dumps(owners, sort_keys=True, separators=(",", ":"), allow_nan=False)}
            encoded = _padded_header(header)
            if len(encoded) > min(100_000_000, _WINDOW + 8192 * len(roles)):
                raise ValueError("Connected Mini remapped merge-bank exceeds its bounded header")
            prefix = struct.pack("<Q", len(encoded))
            extent = len(prefix) + len(encoded) + cursor
            policy.require_disk(extent, "Connected Mini remapped private merge bank")
            if _directory(engine) != target_owner or _directory(engine / _BANKS_DIR) != bank_owner:
                raise ValueError("Connected Mini directed transfer lost its private destination")
            checksum = sha256(prefix + encoded)
            with _candidate_file(output, created) as stream:
                stream.write(prefix)
                stream.write(encoded)
                for source, spec, expected in ordered:
                    _copy(source, spec, expected, stream, checksum, cancelled)
                stream.flush()
                os.fsync(stream.fileno())
                if stream.tell() != extent:
                    raise ValueError("Connected Mini remapped merge bank has another physical extent")
            actual = checksum.hexdigest()
            verified = {"format": _FORMAT, "descriptorSha256": architecture["sha256"], "path": relative,
                        "sha256": actual, "bytes": extent}
            destination = MiniConnectedBankSelection(engine, architecture, verified)
            with _open_bank(destination, architecture, policy, cancelled):
                pass
            if _directory(engine) != target_owner or _directory(engine / _BANKS_DIR) != bank_owner:
                raise ValueError("Connected Mini directed transfer lost its private destination")
        return verified
    except BaseException:
        for path, (device, inode) in created:
            try:
                info = path.lstat()
                if (info.st_dev, info.st_ino) == (device, inode):
                    path.unlink()
            except FileNotFoundError:
                pass
        raise
