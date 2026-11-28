"""Exact private persistence of the Mini cells that join format-9 regions."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import stat
import struct

import torch

from .bounded_tensor_io import BoundedTensorFile
from .mini_connected_layout import is_mini_connected_digest, mini_connected_connection_roles
from .mini_connected_links import (
    MiniConnectedLinks, _BANKS, _allocate_link_bank, _issue_link_bank, _link_layout,
    _link_path, _require_link_bank_graph, _selected_link_descriptor,
)
from .mini_decoder_checkpoint import _CHECKPOINT_KEY, _ModuleCheckpointSource, _save_module_checkpoint
from .mini_paged_owner import _stream_sizes


_FORMAT = "omni-mini-connected-link-bank-1"
_WINDOW = 65536


@dataclass(frozen=True)
class _LinkPlan:
    record_sha256: str


def _cancel(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini link checkpoint stopped")


@contextmanager
def _held_file(path):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Mini link checkpoint cannot follow a linked file or directory")
    identity = BoundedTensorFile._source_identity(path.stat(follow_symlinks=False))
    with path.open("rb") as source:
        if BoundedTensorFile._source_identity(os.fstat(source.fileno())) != identity:
            raise ValueError("Mini link checkpoint changed before reading")
        yield source, identity
        if (BoundedTensorFile._source_identity(os.fstat(source.fileno())) != identity
                or BoundedTensorFile._source_identity(path.stat(follow_symlinks=False)) != identity):
            raise ValueError("Mini link checkpoint changed during its original read")


def _digest(source, cancelled=None):
    result = sha256()
    source.seek(0)
    for chunk in iter(lambda: source.read(_WINDOW), b""):
        _cancel(cancelled)
        result.update(chunk)
    return result.hexdigest()


def save_mini_connected_links(links, path):
    """Write a new private bank artifact; return its exact selected file seal."""
    binding = _BANKS.get(links) if type(links) is MiniConnectedLinks else None
    if binding is None:
        raise ValueError("Mini link checkpoint requires an issued native link bank")
    path = Path(path)
    writes_to = path.resolve()
    if writes_to.is_relative_to(binding.stage / "regions") or writes_to == binding.stage / "mini-connected-sources.json":
        raise ValueError("Mini link checkpoint cannot write to the immutable parent region snapshots")
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise ValueError("Mini link checkpoint needs an existing private output directory")

    pager = binding.pager
    with pager._lock:
        owners = _require_link_bank_graph(links, binding)
        # An atomic writer replaces only our exclusive empty name, never the
        # caller's old bank or another selected file in this directory.
        with path.open("xb") as claimed:
            placeholder = os.fstat(claimed.fileno())
        try:
            _save_module_checkpoint(links, owners, pager, path, format_name=_FORMAT,
                                    plan_hash=binding.descriptor_sha256)
            with pager.shared_resource_policy.reserve_ram(2 * _WINDOW, "Mini link checkpoint digest"):
                with _held_file(path) as (source, identity):
                    return {"format": _FORMAT, "descriptorSha256": binding.descriptor_sha256,
                            "sha256": _digest(source), "bytes": identity[2]}
        except BaseException:
            # Preserve a published file with an uncertain return; the caller
            # owns selection of a particular successful receipt.
            try:
                current = path.stat(follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if (stat.S_ISREG(current.st_mode) and not current.st_size
                        and (current.st_dev, current.st_ino) == (placeholder.st_dev, placeholder.st_ino)):
                    path.unlink()
            raise


def _stream_schema(roles):
    sizes = {}
    for role in roles:
        sizes.update({f"{_link_path(role)}.owner.{name}": size
                      for name, size in _stream_sizes(_link_layout(role), role["bias"]).items()})
    return sizes


def load_mini_connected_links(stage, architecture, pager, path, *, expected_sha256, cancelled=None):
    """Reopen into the original shape's deferred LittleBit owners, not fresh QAT."""
    if not is_mini_connected_digest(expected_sha256) or cancelled is not None and not callable(cancelled):
        raise ValueError("Mini link checkpoint requires the selected file checksum and a valid cancellation check")
    _cancel(cancelled)
    path = Path(path)
    descriptor = _selected_link_descriptor(stage, architecture, pager, cancelled=cancelled)
    roles = mini_connected_connection_roles(descriptor)
    policy = pager.shared_resource_policy
    with pager._lock, pager.construction(from_checkpoint=True):
        # Keep rollback active until the exact held original file is released.
        with _held_file(path) as (source, identity):
            prefix = source.read(8)
            header = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
            if not 0 < header <= min(identity[2] - 8, _WINDOW + 8192 * len(roles), 100_000_000):
                raise ValueError("Mini link checkpoint exceeds its bounded header")
            with policy.reserve_ram(3 * header + 4 * _WINDOW + 4096 * len(roles),
                                    "Mini exact deferred link checkpoint"):
                if _digest(source, cancelled) != expected_sha256:
                    raise ValueError("Mini link checkpoint file checksum is not the selected seal")
                reader = BoundedTensorFile(path, chunk_bytes=min(_WINDOW, pager.chunk_bytes))
                if reader._identity != identity:
                    raise ValueError("Mini link checkpoint reader lost its actual held file")
                checkpoint = _ModuleCheckpointSource(_CHECKPOINT_KEY, _LinkPlan(descriptor["sha256"]), pager,
                                                      reader, format_name=_FORMAT)
                sizes = _stream_schema(roles)
                if (checkpoint.controls or set(checkpoint.owners) != {role["name"] for role in roles}
                        or any(len(checkpoint.owners[role["name"]][1]) != 2 + int(role["bias"]) for role in roles)
                        or set(reader.specs) != set(sizes)
                        or any(spec.dtype is not torch.uint8 or spec.shape != (sizes[name],)
                               for name, spec in reader.specs.items())):
                    raise ValueError("Mini link checkpoint does not match the exact selected role layout")
                bank = _allocate_link_bank(descriptor, pager, deferred=True, cancelled=cancelled)
                checkpoint.install(bank, tuple(view.owner for view in bank.connection_views()))
                _cancel(cancelled)
        return _issue_link_bank(bank, stage, descriptor, pager)
