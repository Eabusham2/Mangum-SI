"""Explicit packed26 logical-batch rollback, without legacy Tensor stand-ins.

The current projection closure is captured once and can be restored repeatedly
for physical-batch retries. RAM denial may use an actual private UltraStateStore
whose byte leaves stream directly from fenced owner buffers. Disk restoration
admits complete resident2 candidates or streams explicit owner3 pages into the
same authorized pool before atomic publication. This module does not claim a
full brain checkpoint or atomicity with unsupported nonprojection learned state.

The legacy ``reserve(size)`` API may be a checker returning None, or return an
owned releasable lease. Neither means a new persistent RAM charge is invented.
Disk checkers likewise preflight actual storage; real per-file spill leases are
used when the callback supplies bind/commit/release authority.
"""
from __future__ import annotations

from array import array
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import uuid

import torch
from torch import nn

from . import ultra_native_checkpoint as checkpoint
from .ultra_native_runtime import REGISTRY_ATTRIBUTE, ultra_native_owners
from .ultra_state_store import ByteSource, VerifiedBlob, UltraStateStore, UltraStateCommitUncertain, _safe_ancestors
from .ultra_temporal import ResourceHooks
from .ultra_torch import UltraTorchMatrixOwner


class UltraNativeRollbackError(ValueError):
    """An Ultra-only batch boundary cannot safely include this closure."""


class _Admission:
    """Adapt the documented checker-or-owned-lease callback, not learned state."""
    def __init__(self, token):
        if token is not None and not callable(getattr(token, "release", None)):
            raise TypeError("Ultra rollback RAM admission must return None or a releasable lease")
        self.token, self.released = token, False

    def release(self):
        if not self.released:
            if self.token is not None:
                self.token.release()
            self.released = True


@dataclass
class _Retired:
    resource: object
    payload: object
    kind: str


def _root(roots):
    modules, owners = {}, {}
    for root in roots:
        if not isinstance(root, nn.Module):
            raise TypeError("Ultra rollback roots must be actual modules")
        actual = {id(module) for module in root.modules() if isinstance(module, UltraTorchMatrixOwner)}
        registered = ultra_native_owners(root)
        if actual != {id(owner) for owner in registered}:
            raise UltraNativeRollbackError("Ultra batch root lacks a complete explicit owner registry")
        owners.update((id(owner), owner) for owner in registered)
        modules.update((id(module), module) for module in root.modules())
    if not owners:
        raise UltraNativeRollbackError("Ultra rollback needs actual registered packed authorities")
    for module in modules.values():
        if (getattr(module, "_ultra_native_recurrence", False) or
                "_ultra_native_recurrence_registry" in module.__dict__):
            raise UltraNativeRollbackError("learned Ultra recurrence needs its explicit whole-batch rollback adapter")
        if ("_ultra_native_substrate_registry" in module.__dict__ or
                "_ultra_native_cortical_registry" in module.__dict__):
            raise UltraNativeRollbackError("additional learned Ultra owners need their explicit whole-batch rollback adapter")
        if any(parameter is not None for parameter in module._parameters.values()):
            raise UltraNativeRollbackError("mixed floating learned parameters are not an atomic Ultra rollback")
        if (callable(getattr(module, "authoritative_packed_tensors", None))
                or getattr(module, "ternary_eligible", False) or getattr(module, "packed_synapse_container", False)):
            raise UltraNativeRollbackError("mixed legacy or unsupported packed state is not an atomic Ultra rollback")
        for name, value in module._buffers.items():
            if value is not None and name not in module._non_persistent_buffers_set:
                raise UltraNativeRollbackError("mixed persistent auxiliary buffers are not an atomic Ultra rollback")
        if isinstance(module, UltraTorchMatrixOwner) and type(module) is not UltraTorchMatrixOwner:
            raise UltraNativeRollbackError("Ultra rollback requires exact owner publication semantics")
    wrapper = nn.Module()
    wrapper.roots = nn.ModuleList(roots)
    wrapper.__dict__[REGISTRY_ATTRIBUTE] = tuple(sorted(owners.values(), key=lambda owner: owner.owner_id))
    domains = {id(domain): domain for root in roots
               if (domain := root.__dict__.get("_ultra_native_registry_domain")) is not None}
    if domains:
        wrapper.__dict__["_ultra_native_registry_domains"] = tuple(domains.values())
    return wrapper, tuple(modules.values())


def _stream_buffer(value, chunk_bytes):
    """Stream CPU bytes/compact arrays; int16 credits are persistently little-endian."""
    size = len(value) if type(value) is bytes else len(value) * value.itemsize
    def chunks():
        if type(value) is bytes:
            for offset in range(0, len(value), chunk_bytes):
                yield value[offset:offset + chunk_bytes]
        elif value.typecode == "h" and sys.byteorder != "little":
            step = max(1, chunk_bytes // 2)
            for start in range(0, len(value), step):
                block = array("h", value[start:start + step])
                block.byteswap()
                yield block.tobytes()
        else:
            view = memoryview(value).cast("B")
            for offset in range(0, len(view), chunk_bytes):
                yield view[offset:offset + chunk_bytes].tobytes()
    return ByteSource(size, chunks)


def _stream_matrix(matrix, chunk_bytes):
    if matrix is None:
        return None
    state = matrix.snapshot()
    for name in ("signs", "strengths", "resistance"):
        state[name] = _stream_buffer(state[name], chunk_bytes)
    for name in ("endpoints", "signs", "strengths", "resistance"):
        state["parallel"][name] = _stream_buffer(state["parallel"][name], chunk_bytes)
    return state


def _stream_owner(owner, chunk_bytes, *, capability=None):
    if owner._paged_activity_state:
        from .ultra_torch_paged_state import snapshot
        return snapshot(owner, capability=capability)
    from .ultra_torch import FORMAT, VERSION
    return {"format": FORMAT, "version": VERSION, "owner_id": owner.owner_id,
        "matrix": _stream_matrix(owner._matrix, chunk_bytes), "bias": _stream_matrix(owner._bias, chunk_bytes),
        "eligibility": _stream_buffer(owner._eligibility, chunk_bytes),
        "bias_eligibility": _stream_buffer(owner._bias_eligibility, chunk_bytes),
        "row_stability": _stream_buffer(owner._row_stability, chunk_bytes),
        "bias_row_stability": _stream_buffer(owner._bias_row_stability, chunk_bytes),
        "stability_strength": owner._packed_stability_strength,
        "pending_stability_events": owner._pending_stability_events,
        "scale": owner.scale, "learning_rate": owner.learning_rate, "revision": owner.revision}


def _stream_paged_leaves(value, chunk_bytes):
    """Copy trusted pinned pages into the rollback store's own byte scope.

    StateStore must still reject arbitrary foreign-owner references. This
    explicit host-only ByteSource rebinds the verified bytes, not permissions
    or executable metadata, and leaves original topology/pool identity intact.
    """
    if type(value) is VerifiedBlob:
        def chunks():
            for block in value.iter_chunks():
                for start in range(0, len(block), chunk_bytes):
                    yield block[start:start + chunk_bytes]
        return ByteSource(value.size, chunks)
    if type(value) is dict: return {key: _stream_paged_leaves(item, chunk_bytes) for key, item in value.items()}
    if type(value) is tuple: return tuple(_stream_paged_leaves(item, chunk_bytes) for item in value)
    if type(value) is list: return [_stream_paged_leaves(item, chunk_bytes) for item in value]
    return value


class UltraNativeMutationSnapshot:
    """The PackedMutationSnapshot lifetime/API over actual packed26 owners."""
    def __init__(self, root, modules, reserve):
        self.root, self.modules, self.reserve = root, modules, reserve
        self._lock, self._busy, self._closed = threading.RLock(), False, False
        self._state = self._state_store = self._disk_checkpoint = None
        # This is not the legacy single Tensor-file backend. Existing callers
        # must not bind their one-file spill lease to a multi-file manifest.
        self._disk_snapshot = None
        self._retired, self._committed_cleanup = [], False
        self.byte_count = 0
        self.storage_mode = "reserved-cpu-packed-bytes"
        self.snapshot_backend = "ultra-packed26-projection-memory"
        self.scope = "ultra-rollback:" + uuid.uuid4().hex
        self.metadata_budget = 131072 + len(modules) * 8192
        self.max_nodes = max(100000, len(modules) * 16)
        self._admissions = []

    def _admit(self, size, purpose):
        if self.reserve is not None:
            return _Admission(self.reserve(size))
        owner = self.root.__dict__[REGISTRY_ATTRIBUTE][0]
        return owner.resources.acquire(size, purpose)

    def _bridge(self):
        return ResourceHooks(lambda size, label: self._admit(size, label), lambda lease: lease.release())

    def _cleanup(self, *, committed=None, original=None):
        if committed is not None:
            self._committed_cleanup = committed
        while self._retired:
            entry = self._retired[0]
            try:
                if entry.kind == "owner": entry.resource.close()
                elif entry.kind == "store": entry.resource.discard_ephemeral()
                else: entry.resource.release()
            except Exception as error:
                failure = checkpoint.UltraNativeCheckpointCleanupError(len(self._retired),
                    committed=self._committed_cleanup, operation_error=original)
                failure.retirement_owner = self
                raise failure from error
            entry.payload = None
            self._retired.pop(0)
        self._committed_cleanup = False

    @classmethod
    def capture(cls, roots, *, reserve=None, disk_directory=None, disk_reserve=None,
                disk_allocate=None, disk_chunk_bytes=4 * 1024 * 1024, include_all_uint8=False):
        del include_all_uint8  # Persistent auxiliaries are rejected, never omitted.
        wrapper, modules = _root(tuple(roots))
        result = cls(wrapper, modules, reserve)
        try:
            result._capture(disk_directory, disk_reserve, disk_allocate, disk_chunk_bytes)
        except BaseException as error:
            try:
                result.close()
            except BaseException as cleanup:
                cleanup.retirement_owner = result
                raise cleanup from error
            raise
        from .optimizers import _BATCH_SNAPSHOTS
        active = _BATCH_SNAPSHOTS.get()
        if active is not None:
            active.append(result)
        return result

    def _capture(self, disk_directory, disk_reserve, disk_allocate, chunk_bytes):
        self.closure = checkpoint._closure(self.root, max_nodes=self.max_nodes, metadata_budget=self.metadata_budget)
        owners, paths, views, _edges = self.closure
        scopes = {owner.paged_state_pool.owner_scope for owner in owners if owner._paged_activity_state}
        if len(scopes) > 1:
            raise UltraNativeRollbackError("paged logical rollback cannot combine different brain allocation scopes")
        if scopes:
            # Its path is still exclusive/random. The byte store belongs to
            # the same brain allocation, so verified page imports retain their
            # actual scope instead of disguising foreign bytes at restoration.
            self.scope = next(iter(scopes))
        with checkpoint._locked(owners):
            before = tuple(checkpoint._signature(owner) for owner in owners)
            inventories = tuple(owner.owned_payload_accounting() for owner in owners)
            payload = sum(item["ownedPayloadBytes"] for item in inventories)
            disk_payload = sum(item["ownedPayloadBytes"] + item.get("pagedPayloadBytes", 0) for item in inventories)
        self.byte_count = 2 * payload + self.metadata_budget * 32 + len(owners) * 8192
        try:
            admission = self._admit(self.byte_count, "Ultra logical batch complete RAM rollback snapshot")
        except Exception:
            if disk_directory is None or not callable(disk_reserve):
                raise
            self._capture_disk(before, disk_payload, disk_directory, disk_reserve, disk_allocate, chunk_bytes)
            return
        self._admissions.append(admission)
        states = []
        # Journal before a later owner's page-pin admission can fail. The
        # partial capture is explicitly closed even while a traceback holds it.
        retirement = _Retired(checkpoint._SnapshotRetirement(states), states, "owner")
        self._retired.append(retirement)
        with checkpoint._locked(owners):
            if checkpoint._closure(self.root, max_nodes=self.max_nodes, metadata_budget=self.metadata_budget) != self.closure:
                raise UltraNativeRollbackError("Ultra rollback module closure changed during admission")
            if tuple(checkpoint._signature(owner) for owner in owners) != before:
                raise UltraNativeRollbackError("Ultra rollback authority changed during admission")
            checkpoint._snapshot_owner_states(owners, staged=states)
            self._state = {"format": checkpoint.FORMAT, "version": checkpoint.VERSION, "ownerScope": self.scope,
                "revision": 0, "views": views,
                "owners": tuple({"ownerId": owner.owner_id, "paths": aliases, "state": state}
                                for owner, (_identity, aliases), state in zip(owners, paths, states))}
        self._retired.remove(retirement)  # Successful snapshot now owns these readers.

    def _capture_disk(self, before, payload, directory, disk_reserve, disk_allocate, chunk_bytes):
        if type(chunk_bytes) is not int or not 8 <= chunk_bytes <= 16 * 1024 * 1024:
            raise UltraNativeRollbackError("Ultra rollback disk chunk must be between eight bytes and sixteen MiB")
        owners, paths, views, _edges = self.closure
        if disk_allocate is not None:
            if not callable(disk_allocate):
                raise TypeError("Ultra rollback disk allocator must be callable")
            placed = disk_allocate(payload, "Ultra projection logical batch rollback", ".packed-rollback")
            if placed is not None:
                self._retired.append(_Retired(placed, None, "lease"))
                raise UltraNativeRollbackError("a single-file drive grant cannot authorize a multi-file Ultra state store")
        io_size = self.metadata_budget * 32 + 8 * chunk_bytes + len(owners) * 16384
        admission = self._admit(io_size, "Ultra bounded disk rollback transfer and metadata")
        self._admissions.append(admission)
        disk_size = payload + self.metadata_budget + (len(owners) * 32 + 8) * 4096
        directory = _safe_ancestors(Path(directory).absolute())
        target = directory / ("ultra-rollback-" + uuid.uuid4().hex)
        probe = disk_reserve(4096, "Ultra rollback first immutable state file")
        spill = None
        if probe is None:
            disk_reserve(disk_size, "Ultra projection logical batch rollback storage")
        else:
            if any(not callable(getattr(probe, name, None)) for name in ("bind_path", "commit", "release")):
                if callable(getattr(probe, "release", None)):
                    self._retired.append(_Retired(probe, None, "lease"))
                raise UltraNativeRollbackError("Ultra disk admission must be a checker or native per-file spill lease")
            first = [probe]
            def spill(size, purpose):
                if first:
                    if size > 4096:
                        raise UltraNativeRollbackError("first Ultra state file exceeded pre-admitted spill size")
                    return first.pop()
                return disk_reserve(size, purpose)
        try:
            directory.mkdir(mode=0o700, exist_ok=True)
            self._state_store = UltraStateStore.create_ephemeral(target, self.scope,
                metadata_budget_bytes=self.metadata_budget, payload_budget_bytes=max(1, payload * 2),
                chunk_bytes=chunk_bytes, max_nodes=self.max_nodes, reserve_spill=spill)
        except BaseException as error:
            self._state_store = getattr(error, "retirement_owner", None)
            if probe is not None and first:
                self._retired.append(_Retired(first.pop(), None, "lease"))
            raise
        with checkpoint._locked(owners):
            if tuple(checkpoint._signature(owner) for owner in owners) != before:
                raise UltraNativeRollbackError("Ultra rollback authority changed before disk capture")
            with ExitStack() as fences:
                capabilities = {id(owner): fences.enter_context(owner._mutation("logical-batch-disk-capture"))
                                for owner in owners}
                entries = []
                self._retired.append(_Retired(checkpoint._SnapshotRetirement(entries), entries, "owner"))
                for owner, (_identity, aliases) in zip(owners, paths):
                    entries.append({"ownerId": owner.owner_id, "paths": aliases,
                        "state": _stream_owner(owner, chunk_bytes, capability=capabilities[id(owner)])})
                state = {"format": checkpoint.FORMAT, "version": checkpoint.VERSION,
                    "ownerScope": self.scope, "revision": 0, "views": views, "owners": tuple(entries)}
                try:
                    self._state_store.save(_stream_paged_leaves(state, chunk_bytes), 0)
                except UltraStateCommitUncertain:
                    # The complete private snapshot may exist, but this capture
                    # failed: the owned ephemeral store is retained for cleanup.
                    raise
                self._cleanup()
            if (tuple(checkpoint._signature(owner) for owner in owners) != before
                    or checkpoint._closure(self.root, max_nodes=self.max_nodes, metadata_budget=self.metadata_budget) != self.closure):
                raise UltraNativeRollbackError("Ultra source changed through its streaming snapshot boundary")
        self._disk_checkpoint = checkpoint.UltraNativeCheckpoint(self.root, self._state_store, resources=self._bridge())
        self.storage_mode = "private-disk-packed-snapshot"
        self.snapshot_backend = "ultra-packed26-state-store"

    def restore(self):
        with self._lock:
            if self._closed or self._busy:
                raise RuntimeError("Ultra logical batch rollback is closed or active")
            if self._retired:
                failure = checkpoint.UltraNativeCheckpointCleanupError(len(self._retired), committed=self._committed_cleanup)
                failure.retirement_owner = self
                raise failure
            self._busy = True
            try:
                if self._disk_checkpoint is not None:
                    try:
                        self._disk_checkpoint.restore()
                    except checkpoint.UltraNativeCheckpointCleanupError as error:
                        error.retirement_owner = self
                        raise
                    return
                owners = self.closure[0]
                with checkpoint._locked(owners):
                    before = tuple(checkpoint._signature(owner) for owner in owners)
                admission = self._admit(self.byte_count, "Ultra logical batch atomic restore candidates")
                staged, committed, original = [], False, None
                try:
                    checkpoint._prepare_projection_restore(owners, self._state["owners"], staged)
                    checkpoint._publish_projection_restore(self.root, self.closure, before, staged,
                        max_nodes=self.max_nodes, metadata_budget=self.metadata_budget)
                    committed = True
                except BaseException as error:
                    original = error
                    raise
                finally:
                    for candidate in staged:
                        self._retired.append(_Retired(candidate, candidate, "owner"))
                    self._retired.append(_Retired(admission, None, "lease"))
                    self._cleanup(committed=committed, original=original)
            finally:
                self._busy = False

    def retry_cleanup(self):
        with self._lock:
            if self._busy:
                raise RuntimeError("cannot reenter Ultra rollback cleanup")
            self._busy = True
            try:
                count = len(self._retired)
                self._cleanup()
                if self._disk_checkpoint is not None:
                    try:
                        count += self._disk_checkpoint.retry_cleanup()
                    except checkpoint.UltraNativeCheckpointCleanupError as error:
                        error.retirement_owner = self
                        raise
                return count
            finally:
                self._busy = False

    @property
    def state_store(self):
        return self._state_store

    def close(self):
        with self._lock:
            if self._closed:
                return
            if self._busy:
                raise RuntimeError("cannot close an active Ultra logical batch rollback")
            self._busy = True
            try:
                if self._disk_checkpoint is not None:
                    try:
                        self._disk_checkpoint.close()
                    except checkpoint.UltraNativeCheckpointCleanupError as error:
                        error.retirement_owner = self
                        raise
                    self._disk_checkpoint = None
                if self._state_store is not None:
                    self._retired.append(_Retired(self._state_store, None, "store"))
                    self._state_store = None
                if self._state is not None:
                    self._retired.append(_Retired(checkpoint._SnapshotRetirement(self._state), self._state, "owner"))
                for admission in self._admissions:
                    self._retired.append(_Retired(admission, self._state, "lease"))
                self._admissions.clear()
                self._cleanup()
                self._state = None
                self._closed = True
            finally:
                self._busy = False


__all__ = ["UltraNativeMutationSnapshot", "UltraNativeRollbackError"]
