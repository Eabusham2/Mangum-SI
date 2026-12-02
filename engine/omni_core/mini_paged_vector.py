"""Exact Mini FP16 vectors and separate FP32 master custody on the native pager."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
import re
import struct
import threading

import numpy as np
import torch
from torch import nn

from .bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded, load_module_bounded
from .chat_finalization import _ReadOnlyOriginals
from .mini_lookahead_source import active_mini_projection_sources
from .mini_paged_owner import _HEADER_BYTES, _MAX_REVISION, _Publication, _WINDOW_BYTES, _bytes_view, _digest
from .native_core_paging import NativeCorePager, NativePackedModuleMixin, current_native_core_pager
from .offload import ResourcePolicy


_VALUES = "_mini_fp16_values"
_MASTER = "_mini_fp32_masters"
_FORMAT = "omni-mini-vector-1"


@dataclass(frozen=True, slots=True)
class MiniVectorSnapshot:
    values: tuple[float, ...]
    revision: int


def _rounded(values):
    with np.errstate(over="ignore", invalid="ignore"):
        half = values.astype("<f2")
    if not np.isfinite(half).all():
        raise ValueError("Mini vector masters must fit finite FP16")
    return half


def _require_master(value, length):
    if (type(value) is not torch.Tensor or value.dtype != torch.float32
            or value.device.type != "cpu" or value.layout != torch.strided
            or value.shape != (length,) or not value.is_contiguous()
            or value.is_conj() or value.is_neg() or not value.is_leaf or not value.requires_grad):
        raise ValueError("Mini vector requires its exact CPU FP32 master leaf")


class _HalfValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, master):
        half = master.to(dtype=torch.float16).to(dtype=torch.float32)
        if not bool(torch.isfinite(half).all()):
            raise ValueError("Mini vector masters must fit finite FP16")
        return half

    @staticmethod
    def backward(ctx, gradient):
        return gradient


def mini_qat_vector(master):
    """Use exactly the published half values with an FP32 straight-through adjoint."""
    _require_master(master, master.numel() if type(master) is torch.Tensor else 0)
    return _HalfValues.apply(master)


class _MiniVectorUpdate:
    def __init__(self, owner, base, before):
        self._owner, self._base, self._before = owner, base, before
        self._thread, self._candidate = threading.get_ident(), None
        with torch.inference_mode(False):
            master = np.frombuffer(before[_MASTER], dtype="<f4").astype(np.float32, copy=True)
            self._training_state = torch.from_numpy(master).requires_grad_()

    def _require_active(self):
        if self._owner._active_update is not self or threading.get_ident() != self._thread:
            raise RuntimeError("Mini vector update is not the active owner on this thread")

    @property
    def training_state(self):
        self._require_active()
        return self._training_state

    def publish(self):
        self._require_active()
        if self._candidate is not None:
            raise RuntimeError("Mini vector update already staged a publication")
        if self._base.revision == _MAX_REVISION:
            raise RuntimeError("Mini vector revision exhausted")
        spill = getattr(self, "_spill", None)
        with spill.owner_working() if spill is not None else nullcontext():
            state = self._training_state
            _require_master(state, self._owner.length)
            values = state.detach().numpy().astype("<f4", copy=False)
            # Snapshot masters first; never encode halves from a different state.
            master = values.tobytes()
            half = _rounded(np.frombuffer(master, dtype="<f4"))
            candidate = {_VALUES: half.tobytes(), _MASTER: master}
            self._candidate = candidate if spill is None else spill.stage_candidate(self._owner, candidate)


class MiniPagedVector(NativePackedModuleMixin, nn.Module):
    """One explicit CPU FP16 vector, not a dense learned module parameter."""

    def __init__(self, pager, *, name, initial):
        super().__init__()
        if type(initial) is not tuple or not initial or any(type(value) is not float for value in initial):
            raise ValueError("Mini vector requires a nonempty exact tuple of initial floats")
        self._initialize(pager, name=name, length=len(initial))
        enclosing = current_native_core_pager()
        if enclosing is not None and enclosing is not pager:
            raise ValueError("Mini vector construction must use the same exact pager")
        scope = pager.construction() if enclosing is None else nullcontext()
        with pager._lock, scope, torch.inference_mode(False), torch.device("cpu"):
            self._init_native_paging()
            if self._native_loading_checkpoint:
                raise ValueError("Mini initialized vector cannot be born in a checkpoint loading scope")
            if any(owner.name == name for owner in pager._owners.values()):
                raise ValueError("Mini vector owner path is already bound")
            with self._policy.reserve_ram(self._io_bytes() + 12 * self.length, "Mini vector birth admission"):
                with np.errstate(over="ignore", invalid="ignore"):
                    master = np.asarray(initial, dtype="<f4")
                values = {_VALUES: _rounded(master).tobytes(), _MASTER: master.tobytes()}
                publication = self._seal(values, revision=0)
                for key, count in self._sizes.items():
                    self.register_buffer(key, self._native_buffer(key, (count,)))
                    self._copy_stream(key, self._buffers[key], values[key])
                self._verify_digests(self._buffers, publication)
                self._publication = publication
            self._finish_native_paging()
            pager.bind_names(((name, self),))

    @staticmethod
    def _require_declaration(pager, name, length):
        if type(pager) is not NativeCorePager or type(pager.shared_resource_policy) is not ResourcePolicy:
            raise ValueError("Mini vector requires an actual NativeCorePager with its ResourcePolicy")
        if type(name) is not str or not name or name == "<unbound>":
            raise ValueError("Mini vector requires its exact bound owner name")
        if type(length) is not int or length < 1:
            raise ValueError("Mini vector requires an exact positive length")
        return pager.shared_resource_policy

    def _initialize(self, pager, *, name, length):
        policy = self._require_declaration(pager, name, length)
        if any(owner.name == name for owner in pager._owners.values()):
            raise ValueError("Mini vector owner path is already bound")
        self._pager, self._policy, self._name = pager, policy, name
        self._length = length
        self._sizes = {_VALUES: 2 * length, _MASTER: 4 * length}
        self._operation = threading.Lock()
        self._active_update = self._publication = None
        self._poisoned = False
        self.training = False

    @property
    def length(self):
        return self._length

    @property
    def revision(self):
        with self._pager._lock:
            if self._publication is None or self._poisoned:
                raise RuntimeError("Mini vector has no usable publication")
            return self._publication.revision

    def _io_bytes(self):
        return _HEADER_BYTES + min(4 * _WINDOW_BYTES, 12 * self.length) + sum(self._sizes.values())

    @contextmanager
    def _exclusive(self, pager):
        if pager is not self._pager or pager is not self._native_core_pager:
            raise ValueError("Mini vector operation requires the same exact pager")
        if not self._operation.acquire(blocking=False):
            raise RuntimeError("Mini vector already has an active operation")
        try:
            if self._publication is None or self._poisoned:
                raise RuntimeError("Mini vector has no usable publication")
            yield
        finally:
            self._operation.release()

    def _pin(self, pager):
        return pager.pin_cpu_source(self, expected_name=self._name, expected_policy=self._policy)

    @contextmanager
    def _scope(self, pager):
        with self._exclusive(pager), self._pin(pager) as pin:
            yield pin

    def _copy_stream(self, name, target, value):
        if len(value) != self._sizes[name]:
            raise ValueError("Mini vector copy does not match its registered byte length")
        step = min(_WINDOW_BYTES, self._pager.chunk_bytes)
        source, destination = memoryview(value), _bytes_view(target)
        try:
            for start in range(0, len(source), step):
                destination[start:start + step] = source[start:start + step]
        finally:
            torch.autograd.graph.increment_version(target)

    def _validate_streams(self, values):
        if (type(values) is not dict or values.keys() != self._sizes.keys()
                or any(type(value) is not bytes or len(value) != self._sizes[key]
                       for key, value in values.items())):
            raise ValueError("Mini vector streams do not match their exact declared size")
        self._verify_pair(values)
        return values

    def _verify_pair(self, values):
        master = np.frombuffer(values[_MASTER], dtype="<f4")
        canonical = memoryview(values[_VALUES])
        step = _WINDOW_BYTES // 4
        for start in range(0, self.length, step):
            rounded = _rounded(master[start:start + step]).view(np.uint8)
            if memoryview(rounded) != canonical[2 * start:2 * start + rounded.size]:
                raise ValueError("Mini packed vector does not match its exact FP32 masters")

    def _seal(self, values, *, revision):
        return _Publication(revision, tuple(_digest(values[key]) for key in self._sizes))

    def _verify_digests(self, buffers, publication):
        for name, digest in zip(self._sizes, publication.digests, strict=True):
            if _digest(_bytes_view(buffers[name])) != digest:
                raise ValueError("Mini vector stream integrity changed")

    def _snapshot_bytes(self, buffers, name, publication):
        raw = bytes(_bytes_view(buffers[name]))
        if _digest(raw) != publication.digests[tuple(self._sizes).index(name)]:
            raise ValueError("Mini vector stream integrity changed")
        return raw

    def _issue_update(self, base, before):
        self._validate_streams(before)
        return _MiniVectorUpdate(self, base, before)

    def _inference_snapshot_sizes(self):
        return 4096 + 40 * self.length, self._sizes[_VALUES]

    def _make_inference_snapshot(self, buffers, publication):
        raw = self._snapshot_bytes(buffers, _VALUES, publication)
        return MiniVectorSnapshot(struct.unpack(f"<{self.length}e", raw), publication.revision)

    def _require_inference_snapshot(self, buffers, publication, snapshot):
        if (snapshot.revision != publication.revision or len(snapshot.values) != self.length
                or _digest(_bytes_view(buffers[_VALUES])) != publication.digests[tuple(self._sizes).index(_VALUES)]):
            raise ValueError("Mini private vector source changed its published FP16 values")

    @contextmanager
    def inference(self, *, pager, workspace_bytes=0):
        if type(workspace_bytes) is not int or workspace_bytes < 0:
            raise ValueError("Mini vector inference workspace must be a nonnegative byte count")
        sources = active_mini_projection_sources(self, pager)
        if sources is not None:
            if workspace_bytes:
                raise ValueError("Mini private vector source did not admit this extra workspace")
            with sources.borrow(self) as snapshot:
                yield snapshot
            return
        with self._scope(pager) as pin:
            buffers = dict(pin.buffers)
            snapshot_bytes, packed_bytes = self._inference_snapshot_sizes()
            with _ReadOnlyOriginals(buffers.values()), self._policy.reserve_ram(
                snapshot_bytes + packed_bytes + workspace_bytes, "Mini packed vector inference admission",
            ) as lease:
                pin.require()
                snapshot = self._make_inference_snapshot(buffers, self._publication)
                pin.require()
                try:
                    yield snapshot
                finally:
                    lease.mark_allocated(snapshot_bytes)

    @contextmanager
    def update(self, *, pager, expected_revision):
        from .mini_paged_owner import mini_group_update

        with mini_group_update(pager, ((self, expected_revision),)) as (update,):
            yield update

    def save(self, path, *, pager):
        """Atomically save both exact vector streams with native/RCC custody."""
        with self._exclusive(pager), self._pin(pager) as pin:
            buffers = dict(pin.buffers)
            publication = self._publication
            metadata = {"format": _FORMAT, "length": str(self.length),
                        "revision": str(publication.revision),
                        **dict(zip(self._sizes, publication.digests, strict=True))}
            with _ReadOnlyOriginals(buffers.values()), self._policy.reserve_ram(
                self._io_bytes(), "Mini bounded vector save admission",
            ), self._policy.reserve_spill(_HEADER_BYTES + sum(self._sizes.values()),
                                          "Mini vector component checkpoint") as disk:
                pin.require()
                self._verify_digests(buffers, publication)
                atomic_save_tensors_bounded(Path(path), buffers, metadata=metadata,
                    chunk_bytes=min(_WINDOW_BYTES, pager.chunk_bytes),
                    on_chunk=lambda *_: pin.require(), spill_lease=disk)

    @classmethod
    def reopen(cls, path, *, pager, name, length):
        """Restore one bounded component without an initialized/dense fallback."""
        cls._require_declaration(pager, name, length)
        if current_native_core_pager() is not None:
            raise ValueError("Mini vector bounded reopen needs its own exact pager construction scope")
        with pager.construction(from_checkpoint=True):
            return cls._reopen_bound(path, pager=pager, name=name, length=length)

    @classmethod
    def _reopen_bound(cls, path, *, pager, name, length):
        """Restore only this owner in an enclosing checkpoint construction scope."""
        policy = cls._require_declaration(pager, name, length)
        if current_native_core_pager() is not pager:
            raise ValueError("Mini vector bound reopen requires its exact pager checkpoint scope")
        # Validate the caller's loading mode before any page allocation.
        probe = cls.__new__(cls)
        nn.Module.__init__(probe)
        probe._init_native_paging()
        if not probe._native_loading_checkpoint:
            raise ValueError("Mini vector bound reopen requires its exact pager checkpoint scope")
        sizes = {_VALUES: 2 * length, _MASTER: 4 * length}
        path = Path(path)
        step = min(_WINDOW_BYTES, pager.chunk_bytes)
        admitted = _HEADER_BYTES + min(4 * _WINDOW_BYTES, 12 * length) + sum(sizes.values())
        with policy.reserve_ram(admitted, "Mini bounded vector load admission"):
            # Admit a geometry-bounded header before general-purpose parsing.
            with path.open("rb") as source:
                prefix = source.read(8)
            if len(prefix) != 8 or struct.unpack("<Q", prefix)[0] > _HEADER_BYTES:
                raise ValueError("Mini vector checkpoint header exceeds its component bound")
            reader = BoundedTensorFile(path, chunk_bytes=step)
            revision = reader.metadata.get("revision", "")
            if (set(reader.metadata) != {"format", "length", "revision", *sizes}
                    or reader.metadata["format"] != _FORMAT
                    or reader.metadata["length"] != str(length)
                    or re.fullmatch(r"0|[1-9][0-9]{0,18}", revision) is None
                    or int(revision) > _MAX_REVISION
                    or any(re.fullmatch(r"[0-9a-f]{64}", reader.metadata[key]) is None
                           for key in sizes)):
                raise ValueError("invalid Mini vector component checkpoint metadata")
            if (set(reader.specs) != set(sizes)
                    or any(reader.specs[key].dtype != torch.uint8
                           or reader.specs[key].shape != (count,)
                           for key, count in sizes.items())):
                raise ValueError("Mini vector checkpoint shape/dtype mismatch")
            publication = _Publication(int(revision), tuple(reader.metadata[key] for key in sizes))
            with pager._lock, torch.inference_mode(False), torch.device("cpu"):
                owner = cls._allocate_for_restore(pager, name=name, length=length)
                load_module_bounded(owner, reader, "")
                owner._verify_digests(owner._buffers, publication)
                owner._verify_pair({key: _bytes_view(owner._buffers[key]) for key in owner._sizes})
                owner._publication = publication
                owner._native_loading_checkpoint = False
                pager.attach(owner, loaded=True)
                return owner

    @classmethod
    def _allocate_for_restore(cls, pager, *, name, length):
        """Allocate unloaded two-stream custody for a caller-owned bounded restore."""
        cls._require_declaration(pager, name, length)
        if current_native_core_pager() is not pager:
            raise ValueError("Mini vector restore allocation requires its exact pager checkpoint scope")
        with pager._lock, torch.inference_mode(False), torch.device("cpu"):
            owner = cls.__new__(cls)
            nn.Module.__init__(owner)
            owner._initialize(pager, name=name, length=length)
            owner._init_native_paging()
            if not owner._native_loading_checkpoint:
                raise ValueError("Mini vector restore allocation requires its exact pager checkpoint scope")
            for key, count in owner._sizes.items():
                owner.register_buffer(key, owner._native_buffer(key, (count,)))
            owner._finish_native_paging()
            pager.bind_names(((name, owner),))
            return owner
