"""CPU LittleBit component custody on the native core pager.

Only the packed projection and optional packed bias participate in inference.
The separate FP32 master stream contains factors/scales, not a dense weight.
The guarded APIs serialize publication, checkpointing and reads; they are not
an OS memory cap or a defence against arbitrary foreign writes to live tensors.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import re
import struct
import threading

import numpy as np
import torch
from torch import nn

from .bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded, load_module_bounded
from .chat_finalization import _ReadOnlyOriginals
from .mini_littlebit import MiniLayout, _segments, validate_payload
from .mini_littlebit_ops import PackedMiniProjection
from .mini_lookahead_source import active_mini_projection_sources
from .mini_littlebit_state import (
    MiniTrainingStreams, _require_shared_scale_values, _shapes, freeze_mini_training_state, restore_mini_training_state,
)
from .native_core_paging import NativeCorePager, NativePackedModuleMixin, current_native_core_pager
from .offload import ResourcePolicy


_WEIGHTS = "_mini_packed_weights"
_MASTERS = "_mini_fp32_masters"
_BIAS = "_mini_packed_bias"
_FORMAT = "omni-mini-projection-1"
_HEADER_BYTES = 4096
_WINDOW_BYTES = 65536
_MAX_REVISION = (1 << 63) - 1
_CHECKPOINT_LOAD = object()
_ROW_BIRTH_ISSUER = object()


@dataclass(frozen=True, slots=True)
class MiniInferenceSnapshot:
    projection: PackedMiniProjection
    bias: tuple[float, ...] | None
    revision: int


@dataclass(frozen=True, slots=True)
class _Publication:
    revision: int
    digests: tuple[str, ...]


def _stream_sizes(layout, has_bias):
    sizes = {_WEIGHTS: layout.payload_bytes,
             _MASTERS: 4 * sum(math.prod(shape) for shape in _shapes(layout, has_bias))}
    if has_bias:
        sizes[_BIAS] = 2 * layout.rows
    return sizes


class _MiniRowBirthWorkspace:
    """One charged scratch buffer budget for sequential rank-one births."""

    def __init__(self, pager, name, width, lease, *, _issuer=None):
        if _issuer is not _ROW_BIRTH_ISSUER:
            raise TypeError("Mini birth workspace requires issued RAM custody")
        self.pager, self.name, self.width, self.lease = pager, name, width, lease
        self.thread = threading.get_ident()
        self.active, self.borrowed = True, False

    @contextmanager
    def borrow(self, owner):
        tail = owner._name.removeprefix(self.name + ".")
        role, _, index = tail.partition(".")
        if (not self.active or self.borrowed or self.thread != threading.get_ident()
                or owner._pager is not self.pager or current_native_core_pager() is not self.pager
                or tail == owner._name or role not in {"vectors", "edges"} or not index.isascii() or not index.isdecimal()
                or owner._has_bias or owner.layout.rows != 1 or owner.layout.ranks != (1,)
                or owner.layout.cols > self.width):
            raise ValueError("Mini birth workspace cannot admit a foreign or overlapping owner")
        self.borrowed = True
        try:
            yield
        finally:
            self.borrowed = False


@contextmanager
def mini_row_birth_workspace(pager, name, width):
    if (type(pager) is not NativeCorePager or current_native_core_pager() is not pager
            or type(pager.shared_resource_policy) is not ResourcePolicy
            or type(name) is not str or not name or type(width) is not int or width < 1):
        raise ValueError("Mini birth workspace requires its original pager construction")
    layout = MiniLayout(1, width, (1,))
    amount = _HEADER_BYTES + 4 * _WINDOW_BYTES + sum(_stream_sizes(layout, False).values())
    with pager.shared_resource_policy.reserve_ram(amount, "Mini initialized stream admission",
            _optional_coalesced=True) as lease:
        workspace = _MiniRowBirthWorkspace(pager, name, width, lease, _issuer=_ROW_BIRTH_ISSUER)
        try:
            yield workspace
        finally:
            workspace.active = False


def _stream_values(streams):
    values = {_WEIGHTS: streams.packed_weights, _MASTERS: streams.masters}
    if streams.packed_bias is not None:
        values[_BIAS] = streams.packed_bias
    return values


def _bytes_view(value):
    return memoryview(value.numpy())  # original CPU bytes; no tensor clone


def _digest(value):
    digest, view = sha256(), memoryview(value)
    for start in range(0, len(view), _WINDOW_BYTES):
        digest.update(view[start:start + _WINDOW_BYTES])
    return digest.hexdigest()


def _verify_pair(layout, views):
    """Verify canonical inference against the masters in fixed-size windows."""
    packed, masters = views[_WEIGHTS], views[_MASTERS]
    validate_payload(layout, packed)
    master_offset = 0

    def compare(count, output, start, *, signs=False, group=1):
        nonlocal master_offset
        # Multiple of eight so each packed comparison starts on a byte.
        step = _WINDOW_BYTES // 4
        for first in range(0, count, step):
            used = min(count - first, step)
            floats = np.frombuffer(masters, dtype="<f4", count=used,
                                   offset=master_offset + 4 * first)
            if not np.isfinite(floats).all():
                raise ValueError("Mini FP32 masters must be finite")
            if signs:
                encoded = np.packbits(floats >= 0, bitorder="little")
                offset = start + first // 8
            else:
                if group != 1:
                    _require_shared_scale_values(floats, group)
                    floats = floats[::group]
                with np.errstate(over="ignore", invalid="ignore"):
                    halves = floats.astype("<f2")
                if not np.isfinite(halves).all():
                    raise ValueError("Mini scales and bias must fit finite FP16")
                encoded = halves.view(np.uint8)
                offset = start + 2 * (first // group)
            if memoryview(encoded) != memoryview(output)[offset:offset + encoded.size]:
                raise ValueError("Mini packed projection does not match its exact FP32 masters")
        master_offset += 4 * count

    rows, cols = layout.rows, layout.cols
    for rank, start, u, v, _ in _segments(layout):
        compare(rows, packed, start, group=layout.scale_group)
        compare(cols, packed, start + 2 * layout.scale_rows, group=layout.scale_group)
        compare(rank, packed, start + 2 * (layout.scale_rows + layout.scale_cols))
        compare(rows * rank, packed, u, signs=True)
        compare(rank * cols, packed, v, signs=True)
    if _BIAS in views:
        compare(rows, views[_BIAS], 0)
    if master_offset != len(masters):
        raise ValueError("Mini FP32 masters do not match the projection layout")


def _read_publication(path, layout, sizes, chunk_bytes):
    # The selected geometry is authoritative. Bound admission before the
    # general-purpose reader parses a caller-selected checkpoint header.
    with path.open("rb") as descriptor:
        prefix = descriptor.read(8)
    if len(prefix) != 8 or struct.unpack("<Q", prefix)[0] > _HEADER_BYTES:
        raise ValueError("Mini checkpoint header exceeds its component bound")
    reader = BoundedTensorFile(path, chunk_bytes=chunk_bytes)
    revision = reader.metadata.get("revision", "")
    scale = _checkpoint_layout_metadata(layout)
    expected = {"format", "revision", *sizes, *scale}
    if (set(reader.metadata) != expected or reader.metadata["format"] != _FORMAT
            or any(reader.metadata[key] != value for key, value in scale.items())
            or re.fullmatch(r"0|[1-9][0-9]{0,18}", revision) is None
            or int(revision) > _MAX_REVISION
            or any(re.fullmatch(r"[0-9a-f]{64}", reader.metadata[key]) is None for key in sizes)):
        raise ValueError("invalid Mini component checkpoint metadata")
    return reader, _Publication(int(revision), tuple(reader.metadata[key] for key in sizes))


def _checkpoint_layout_metadata(layout):
    record = {"layout": ":".join(map(str, (layout.rows, layout.cols, *layout.ranks)))}
    if layout.scale_group != 1:
        record["scaleGroup"] = str(layout.scale_group)
    return record


class _MiniUpdate:
    """An exclusive, one-shot staging scope, issued only by the live owner."""

    def __init__(self, owner, base, before):
        self._owner, self._base, self._before = owner, base, before
        self._training_state = restore_mini_training_state(before)
        self._thread, self._candidate, self._staging = threading.get_ident(), None, False

    def _require_active(self):
        if self._owner._active_update is not self or threading.get_ident() != self._thread:
            raise RuntimeError("Mini update is not the active owner on this thread")

    @property
    def training_state(self):
        self._require_active()
        return self._training_state

    def publish(self):
        """Freeze a candidate; publish the pair only on clean scope exit."""
        self._require_active()
        if self._staging or self._candidate is not None:
            raise RuntimeError("Mini update already staged a publication")
        if self._base.revision == _MAX_REVISION:
            raise RuntimeError("Mini projection revision exhausted")
        self._staging = True
        try:
            spill = getattr(self, "_spill", None)
            if spill is None:
                self._candidate = freeze_mini_training_state(self._owner.layout, self._training_state)
            else:
                with spill.owner_working():
                    self._candidate = spill.stage_candidate(self._owner,
                        freeze_mini_training_state(self._owner.layout, self._training_state))
        finally:
            self._staging = False


class MiniPagedProjection(NativePackedModuleMixin, nn.Module):
    """One explicitly provided Mini projection, not a brain or dense initializer."""

    def __init__(self, pager, *, name, layout, has_bias=False, streams=None, _loading=None, _birth_workspace=None):
        super().__init__()
        policy = self._require_declaration(pager, name, layout, has_bias)
        enclosing = current_native_core_pager()
        if enclosing is not None and enclosing is not pager:
            raise ValueError("Mini construction must use the same exact pager")
        if _loading is not _CHECKPOINT_LOAD and type(streams) is not MiniTrainingStreams:
            raise ValueError("Mini projection requires exact immutable initialized streams")
        if _birth_workspace is not None and (type(_birth_workspace) is not _MiniRowBirthWorkspace or _loading is _CHECKPOINT_LOAD):
            raise ValueError("Mini projection needs its exact fresh row workspace")
        self._pager, self._policy, self._name = pager, policy, name
        self._layout, self._has_bias = layout, has_bias
        self._sizes = _stream_sizes(layout, has_bias)
        self._operation = threading.Lock()
        self._active_update = None
        self._publication = None
        self._poisoned = False
        scope = pager.construction() if enclosing is None else nullcontext()
        with scope:
            self._init_native_paging()
            if self._native_loading_checkpoint != (_loading is _CHECKPOINT_LOAD):
                raise ValueError("Mini checkpoint loading requires its bounded reopen scope")
            if self._native_loading_checkpoint:
                self._allocate()
            else:
                reservation = (policy.reserve_ram(self._io_bytes(), "Mini initialized stream admission")
                    if _birth_workspace is None else _birth_workspace.borrow(self))
                with reservation:
                    values = self._validate_streams(streams)
                    self._allocate()
                    for key, value in values.items():
                        self._copy_stream(key, self._buffers[key], value)
                    publication = self._seal(values, revision=0)
                    self._verify_digests(self._buffers, publication)
                    self._publication = publication
            self._finish_native_paging()
            pager.bind_names(((name, self),))

    @staticmethod
    def _require_declaration(pager, name, layout, has_bias):
        if type(pager) is not NativeCorePager or type(pager.shared_resource_policy) is not ResourcePolicy:
            raise ValueError("Mini requires an actual NativeCorePager with its ResourcePolicy")
        if type(name) is not str or not name or name == "<unbound>":
            raise ValueError("Mini requires its exact bound projection name")
        if type(layout) is not MiniLayout or type(has_bias) is not bool:
            raise ValueError("Mini requires an exact projection layout and bias declaration")
        return pager.shared_resource_policy

    @property
    def layout(self):
        return self._layout

    @property
    def revision(self):
        with self._pager._lock:
            if self._publication is None or self._poisoned:
                raise RuntimeError("Mini owner has no usable publication")
            return self._publication.revision

    def _chunk_bytes(self):
        return min(_WINDOW_BYTES, self._pager.chunk_bytes)

    def _io_bytes(self):
        return _HEADER_BYTES + 4 * _WINDOW_BYTES + sum(self._sizes.values())

    def _allocate(self):
        for name, count in self._sizes.items():
            self.register_buffer(name, self._native_buffer(name, (count,)))

    def _copy_stream(self, name, target, value):
        if len(value) != self._sizes[name]:
            raise ValueError("Mini stream copy does not match the registered byte length")
        step = self._chunk_bytes()
        source, destination = memoryview(value), _bytes_view(target)
        try:
            for start in range(0, len(source), step):
                destination[start:start + step] = source[start:start + step]
        finally:
            # These exact internal raw writes bypass Torch dispatch. Notify
            # native mutation accounting even if a partial write unwinds.
            torch.autograd.graph.increment_version(target)

    def _validate_streams(self, streams):
        if type(streams) is not MiniTrainingStreams or streams.layout != self.layout:
            raise ValueError("Mini publication streams do not match the projection layout")
        values = _stream_values(streams)
        if (values.keys() != self._sizes.keys()
                or any(type(value) is not bytes or len(value) != self._sizes[key]
                       for key, value in values.items())
                or _digest(streams.masters) != streams.master_sha256):
            raise ValueError("Mini stream integrity does not match the projection declaration")
        _verify_pair(self.layout, values)
        return values

    def _seal(self, values, *, revision):
        return _Publication(revision, tuple(_digest(values[key]) for key in self._sizes))

    def _verify_digests(self, buffers, publication):
        for name, digest in zip(self._sizes, publication.digests, strict=True):
            if _digest(_bytes_view(buffers[name])) != digest:
                raise ValueError("Mini projection stream integrity changed")

    @contextmanager
    def _exclusive(self, pager):
        if pager is not self._pager or pager is not self._native_core_pager:
            raise ValueError("Mini operation requires the same exact pager")
        if not self._operation.acquire(blocking=False):
            raise RuntimeError("Mini projection already has an active operation")
        try:
            if self._poisoned or self._publication is None:
                raise RuntimeError("Mini owner has no usable publication")
            yield
        finally:
            self._operation.release()

    def _pin(self, pager):
        return pager.pin_cpu_source(self, expected_name=self._name, expected_policy=self._policy)

    @contextmanager
    def _scope(self, pager):
        with self._exclusive(pager), self._pin(pager) as pin:
            yield pin

    def _snapshot_bytes(self, buffers, name, publication):
        raw = bytes(_bytes_view(buffers[name]))
        if _digest(raw) != publication.digests[tuple(self._sizes).index(name)]:
            raise ValueError("Mini projection stream integrity changed")
        return raw

    def _inference_snapshot_sizes(self):
        packed = self._sizes[_WEIGHTS] + self._sizes.get(_BIAS, 0)
        return _HEADER_BYTES + packed + 48 * self.layout.rows * self._has_bias, packed

    def _make_inference_snapshot(self, buffers, publication):
        raw = self._snapshot_bytes(buffers, _WEIGHTS, publication)
        bias = None
        if self._has_bias:
            packed_bias = self._snapshot_bytes(buffers, _BIAS, publication)
            bias = struct.unpack(f"<{self.layout.rows}e", packed_bias)
        return MiniInferenceSnapshot(PackedMiniProjection(self.layout, raw), bias, publication.revision)

    def _require_inference_snapshot(self, buffers, publication, snapshot):
        # A version counter by itself cannot see a write through a raw alias.
        # Compare the original packed bytes without copying or decoding again.
        if (self.layout is not snapshot.projection.layout or (snapshot.bias is not None) is not self._has_bias
                or _bytes_view(buffers[_WEIGHTS]) != snapshot.projection.payload
                or self._has_bias and _digest(_bytes_view(buffers[_BIAS])) != publication.digests[-1]):
            raise ValueError("Mini private projection stream integrity changed")

    @contextmanager
    def inference(self, *, pager, workspace_bytes=0):
        """Borrow a charged immutable inference view; never read the FP32 stream."""
        if type(workspace_bytes) is not int or workspace_bytes < 0:
            raise ValueError("Mini inference workspace must be a nonnegative byte count")
        sources = active_mini_projection_sources(self, pager)
        if sources is not None:
            if workspace_bytes == 0:
                with sources.borrow(self) as snapshot:
                    yield snapshot
                return
            if self in sources.records:
                raise ValueError("Mini private packed source did not admit this extra workspace")
        with self._scope(pager) as pin:
            buffers = dict(pin.buffers)
            snapshot_bytes, packed_bytes = self._inference_snapshot_sizes()
            with _ReadOnlyOriginals(buffers.values()), self._policy.reserve_ram(
                snapshot_bytes + packed_bytes + workspace_bytes, "Mini packed inference admission",
            ) as lease:
                pin.require()
                snapshot = self._make_inference_snapshot(buffers, self._publication)
                pin.require()
                try:
                    yield snapshot
                finally:
                    # Immutable snapshots are allowed to outlive the scope.
                    lease.mark_allocated(snapshot_bytes)

    def forward(self, values, *, pager):
        size = 160 * (self.layout.rows + self.layout.cols + sum(self.layout.ranks))
        with self.inference(pager=pager, workspace_bytes=size) as snapshot:
            output = snapshot.projection.forward(values)
            return output if snapshot.bias is None else tuple(x + b for x, b in zip(output, snapshot.bias, strict=True))

    @contextmanager
    def update(self, *, pager, expected_revision):
        """Borrow private trainable factors; optimizer/activation custody is caller-owned."""
        with mini_group_update(pager, ((self, expected_revision),)) as (update,):
            yield update

    def save(self, path, *, pager):
        """Atomically write one bounded component file, not a brain checkpoint."""
        with self._scope(pager) as pin:
            buffers = dict(pin.buffers)
            publication = self._publication
            metadata = {"format": _FORMAT, **_checkpoint_layout_metadata(self.layout),
                        "revision": str(publication.revision),
                        **dict(zip(self._sizes, publication.digests, strict=True))}
            size = _HEADER_BYTES + sum(self._sizes.values())
            with _ReadOnlyOriginals(buffers.values()), self._policy.reserve_ram(
                self._io_bytes(), "Mini bounded component save admission",
            ), self._policy.reserve_spill(size, "Mini component checkpoint") as disk:
                pin.require()
                self._verify_digests(buffers, publication)
                atomic_save_tensors_bounded(Path(path), buffers, metadata=metadata, chunk_bytes=self._chunk_bytes(),
                                            on_chunk=lambda *_: pin.require(), spill_lease=disk)

    @classmethod
    def reopen(cls, path, *, pager, name, layout, has_bias=False):
        """Boundedly reload both streams, validating them before pager admission."""
        policy = cls._require_declaration(pager, name, layout, has_bias)
        enclosing = current_native_core_pager()
        if enclosing is not None:
            raise ValueError("Mini bounded reopen needs its own exact pager construction scope")
        sizes = _stream_sizes(layout, has_bias)
        chunk_bytes = min(_WINDOW_BYTES, pager.chunk_bytes)
        with policy.reserve_ram(_HEADER_BYTES + 4 * _WINDOW_BYTES + sum(sizes.values()),
                                "Mini bounded component load admission"):
            reader, publication = _read_publication(Path(path), layout, sizes, chunk_bytes)
            with pager.construction(from_checkpoint=True):
                owner = cls(pager, name=name, layout=layout, has_bias=has_bias, _loading=_CHECKPOINT_LOAD)
                load_module_bounded(owner, reader, "")
                owner._verify_digests(owner._buffers, publication)
                _verify_pair(layout, {key: _bytes_view(owner._buffers[key]) for key in sizes})
                # Only this component moves out of loading, never its siblings.
                owner._publication = publication
                owner._native_loading_checkpoint = False
                pager.attach(owner, loaded=True)
                return owner


@dataclass(slots=True)
class _MiniGroupMember:
    owner: MiniPagedProjection
    pin: object
    base: _Publication
    buffers: dict
    before: dict | None = None
    update: _MiniUpdate | None = None
    candidate: dict | None = None
    publication: _Publication | None = None

    def require_original(self):
        self.pin.require()
        if self.pin._owner.pins != 1:
            raise RuntimeError("Mini group requires exclusive native owner pins")
        if self.owner._publication is not self.base:
            raise RuntimeError("Mini update lost its original revision")


def _commit_mini_group(pager, members, pins, grants):
    changed = tuple(member for member in members if member.candidate is not None)
    if not changed:
        return
    with pager._lock:
        for member in members:
            member.require_original()
            member.owner._verify_digests(member.buffers, member.base)
        from .parameter_diagnostics import record_mini_group_before
        record_mini_group_before(changed)
        attempted, native_before = [], ()
        try:
            # Keep even a reentrant pager borrow out while the registered bytes
            # do not yet represent a published revision. Existing pins were
            # excluded above; other threads cannot enter under this lock.
            for member in members:
                member.pin._owner.loaded = False
            for member in changed:
                attempted.append(member)
                for name, value in member.candidate.items():
                    target = member.buffers[name]
                    # The internal same-byte alias leaves the original dispatch
                    # fence and version counter intact until the group settles.
                    alias = torch.frombuffer(_bytes_view(target), dtype=torch.uint8)
                    member.owner._copy_stream(name, alias, value)
            for member in members:
                member.owner._verify_digests(member.buffers, member.publication or member.base)
            grants.close()
            for member in members:
                # Reauthenticate the original receipt without exposing the
                # candidate to reentrant borrowers during pin retirement.
                entry = member.pin._owner
                if entry.loaded:
                    raise RuntimeError("Mini group lost its in-flight pager barrier")
                entry.loaded = True
                try:
                    member.require_original()
                finally:
                    entry.loaded = False
                member.owner._verify_digests(member.buffers, member.publication or member.base)
            pins.close()

            # Only this final, callback-free step changes native epochs or
            # public seals. Retain bookkeeping for an interrupted settle.
            epochs = pager._revision, pager._learning_revision
            native_before = tuple(
                (member, entry, entry.learned_tokens.copy(), entry.scoped_learning_revision,
                 tuple((page, page.dirty) for page in entry.maps.values()))
                for member in changed for entry in (member.pin._owner,)
            )
            for member in changed:
                torch.autograd.graph.increment_version(tuple(member.buffers.values()))
                pager._observe_mutations(member.owner, member.pin._owner)
            for member in changed:
                member.owner._publication = member.publication
        except BaseException as failure:
            rollback_failure = None
            for member in reversed(attempted):
                member.owner._publication = member.base
                try:
                    for name, value in member.before.items():
                        _bytes_view(member.buffers[name])[:] = value
                    member.owner._verify_digests(member.buffers, member.base)
                except BaseException as error:
                    member.owner._poisoned = True
                    rollback_failure = error
            if native_before:
                pager._revision, pager._learning_revision = epochs
                for member, entry, learned, scoped_revision, dirty in native_before:
                    # Match live counters without treating reverted bytes as
                    # a learned change if final accounting was interrupted.
                    entry.versions = {name: int(value._version) for name, value in member.buffers.items()}
                    entry.learned_tokens = {name: (id(member.buffers[name]), int(member.buffers[name]._version))
                                            for name in learned}
                    entry.scoped_learning_revision = scoped_revision
                    for page, was_dirty in dirty:
                        page.dirty = was_dirty
            if rollback_failure is not None:
                raise rollback_failure from failure
            raise
        finally:
            for member in members:
                member.pin._owner.loaded = not member.owner._poisoned


@contextmanager
def mini_group_update(
    pager: NativeCorePager,
    expected_revisions: tuple[tuple[MiniPagedProjection | MiniPagedVector, int], ...],
):
    """Stage exact owners in call order and publish them at one outer boundary."""
    from .mini_paged_vector import MiniPagedVector

    if type(pager) is not NativeCorePager or type(pager.shared_resource_policy) is not ResourcePolicy:
        raise ValueError("Mini update requires an actual NativeCorePager with its ResourcePolicy")
    if type(expected_revisions) is not tuple or not expected_revisions:
        raise ValueError("Mini update requires a nonempty tuple of exact owners and revisions")
    seen = set()
    for binding in expected_revisions:
        if type(binding) is not tuple or len(binding) != 2 or type(binding[0]) not in (MiniPagedProjection, MiniPagedVector):
            raise ValueError("Mini update requires an exact paged projection or vector owner")
        owner, revision = binding
        if type(revision) is not int or not 0 <= revision <= _MAX_REVISION:
            raise ValueError("Mini update requires an exact expected revision")
        if owner._pager is not pager or owner._native_core_pager is not pager:
            raise ValueError("Mini operation requires the same exact pager")
        if owner in seen:
            raise ValueError("Mini group cannot repeat a duplicate owner")
        seen.add(owner)

    from .mini_training_spill import mini_training_spill_if_needed
    spill = mini_training_spill_if_needed(pager, expected_revisions)
    if spill is not None:
        with spill.activate() as updates:
            yield updates
        return

    with ExitStack() as operations, ExitStack() as pins:
        for owner, _ in expected_revisions:
            operations.enter_context(owner._exclusive(pager))
        members = []
        with pager._lock:
            for owner, revision in expected_revisions:
                base = owner._publication
                if base.revision != revision:
                    raise RuntimeError("Mini update has a stale expected revision")
                pin = pins.enter_context(owner._pin(pager))
                member = _MiniGroupMember(owner, pin, base, dict(pin.buffers))
                member.require_original()
                members.append(member)
        with _ReadOnlyOriginals(value for member in members for value in member.buffers.values()), ExitStack() as grants:
            try:
                for member in members:
                    owner, base, buffers = member.owner, member.base, member.buffers
                    size = owner._io_bytes() + 8 * sum(owner._sizes.values())
                    grants.enter_context(owner._policy.reserve_ram(size, "Mini master update admission"))
                    member.require_original()
                    before = member.before = {key: owner._snapshot_bytes(buffers, key, base) for key in owner._sizes}
                    if type(owner) is MiniPagedProjection:
                        streams = MiniTrainingStreams(owner.layout, before[_WEIGHTS], before.get(_BIAS),
                                                      before[_MASTERS], base.digests[1])
                        update = _MiniUpdate(owner, base, streams)
                    else:
                        update = owner._issue_update(base, before)
                    member.update = owner._active_update = update
                yield tuple(member.update for member in members)
                for member in members:
                    if member.update._candidate is not None:
                        member.candidate = member.owner._validate_streams(member.update._candidate)
                        member.publication = member.owner._seal(member.candidate, revision=member.base.revision + 1)
            finally:
                for member in members:
                    if member.update is not None:
                        member.owner._active_update = None
                        member.update._training_state = member.update._before = member.update._candidate = None
            _commit_mini_group(pager, members, pins, grants)
