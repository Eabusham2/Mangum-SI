"""One prepaid, callback-free rollback of preserved Ultra memory roots.

The actual all-domain neural writer is supplied by the native experience
transaction. This participant retains only native memory beforeimages; it
does not create a brain, replace canonical substrate objects, or use the old
native16 sparse overlay. Its publication joins the neural/control publication.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
import threading

from .ultra_substrate import UltraNeuralSubstrate
from .ultra_substrate_mutation import (UltraSubstrateMutationSnapshot,
    UltraSubstrateMutationCleanupError, UltraSubstrateMutationRecoveryRequired,
    _FIELD, _CONTROL_FIELDS)


_KEY = object()


class UltraMemoryGroupCleanupError(RuntimeError):
    def __init__(self, group, cause):
        self.retirement_owner, self.operation_error = group, cause
        self.recovery_committed, self.source_accepted = group.restored, group.accepted
        self.committed = group.restored or group.accepted
        super().__init__("Ultra memory group retains exact " +
            ("committed rollback" if group.restored else "accepted source" if group.accepted else "refused admission") + " cleanup")


class _Fence:
    def __init__(self, group, purpose):
        self.group, self.purpose, self.key = group, purpose, object()
        self.stack, self.records = ExitStack(), []

    def __enter__(self):
        group = self.group
        group._require()
        if group._fence is not None: raise RuntimeError("Ultra memory group cannot inherit a callback's publication authority")
        try:
            # No acquisition below invokes a resource/plugin callback. Every
            # canonical source is frozen before the FIRST such callback.
            for owner in group.memories:
                self.stack.enter_context(owner._lock)
                if owner._paged_authority is None: raise RuntimeError("Ultra collective memory lost complete paging")
                graph, cache, activity = owner.synapses, owner._paged_authority.cache, owner._activity()
                self.stack.enter_context(graph._lock); self.stack.enter_context(cache._lock)
                if (owner._closed or owner._busy or owner._admitting or owner._parameter_capability is not None
                        or graph._busy or cache._depth or cache._admitting or activity._busy
                        or getattr(cache, "_save_boundary", None) is not None):
                    raise RuntimeError("Ultra collective memory awaits the real quiescent source boundary")
                self.records.append([owner, graph, cache, activity])
            for owner, graph, cache, activity in self.records:
                owner._busy, graph._busy, activity._busy, cache._save_boundary = True, True, True, self
            group._fence = self
            return self.key
        except BaseException:
            self.stack.close()
            raise

    def _switch(self, owner, bundle):
        """Keep the adopted root fenced while the displaced bundle retires."""
        record = next(item for item in self.records if item[0] is owner)
        _source, graph, cache, activity = record
        graph._busy, activity._busy, cache._save_boundary = False, False, None
        bundle.synapses._busy, bundle.attention._busy, bundle.cache._save_boundary = True, True, self
        record[1:] = [bundle.synapses, bundle.cache, bundle.attention]

    def __exit__(self, *_error):
        for owner, graph, cache, activity in reversed(self.records):
            owner._busy, graph._busy, activity._busy = False, False, False
            if getattr(cache, "_save_boundary", None) is self: cache._save_boundary = None
        self.group._fence = None
        self.stack.close()


@dataclass
class _MemoryRootPlan:
    group: object
    capability: object
    before: tuple
    after: tuple
    applied: bool = False

    def apply(self):
        group = self.group
        group._require_fence(self.capability)
        self.applied = True
        for snapshot, fields in self.after:
            owner = snapshot.owner
            group._fence._switch(owner, fields["_paged_authority"])
            snapshot._remove_absent_controls(owner)
            owner.__dict__.update(fields)
        for snapshot, _fields in self.after:
            snapshot.prepared, snapshot.recovery_restored = None, True
            snapshot.owner._paged_authority.cache._published = True
        group.restored = True

    def rollback(self):
        if not self.applied: return
        for snapshot, values, absent, prepared in reversed(self.before):
            owner = snapshot.owner
            self.group._fence._switch(owner, values["_paged_authority"])
            for name in absent: owner.__dict__.pop(name, None)
            owner.__dict__.update(values)
            snapshot.prepared, snapshot.recovery_restored = prepared, False
        self.group.restored, self.applied = False, False


class _GroupRetirement:
    def __init__(self, group): self.group = group
    def close(self): self.group.retry_cleanup()


class UltraMemoryMutationGroup:
    """Exact memory participant, admitted before an experience may mutate."""
    def __init__(self, memories, directory, *, reserve_spill=None, cancelled=None):
        values = tuple(memories)
        if (not values or any(type(owner) is not UltraNeuralSubstrate for owner in values)
                or len({id(owner) for owner in values}) != len(values)):
            raise TypeError("Ultra collective rollback needs unique actual canonical memory owners")
        self.memories = tuple(sorted(values, key=lambda owner: (owner.owner_id, id(owner))))
        self.directory, self.reserve_spill, self.cancelled = Path(directory), reserve_spill, cancelled
        self._key, self.thread, self._fence = _KEY, threading.get_ident(), None
        self.snapshots, self._captured, self._active = [], False, False
        self.restored, self.accepted, self.closed = False, False, False

    def _require(self):
        if self._key is not _KEY or self.closed or self.thread != threading.get_ident():
            raise RuntimeError("Ultra collective memory lost exact thread/lifetime custody")

    def fence(self, purpose): return _Fence(self, purpose)

    def _require_fence(self, capability, owner=None):
        self._require()
        if (self._fence is None or capability is not self._fence.key
                or owner is not None and all(owner is not value for value in self.memories)):
            raise RuntimeError("Ultra collective memory operation needs its explicit held capability")

    def _discard_unadopted_snapshot(self, snapshot, capability):
        self._require_fence(capability, snapshot.owner)
        if all(snapshot is not value for value in self.snapshots): self.snapshots.append(snapshot)
        snapshot._active = False
        self._close_snapshot(snapshot)

    def capture_fenced(self, capability):
        self._require_fence(capability)
        if self._captured or self.snapshots: raise RuntimeError("Ultra memory group is captured only once")
        try:
            for ordinal, owner in enumerate(self.memories):
                snapshot = UltraSubstrateMutationSnapshot._capture(owner, self.directory / str(ordinal),
                    reserve_spill=self.reserve_spill, cancelled=self.cancelled, group=self, capability=capability)
                self.snapshots.append(snapshot)
            self._captured = True
        except BaseException as error:
            try:
                for snapshot in self.snapshots: snapshot._active = False
                self._cleanup_fenced()
            except BaseException as cleanup: raise cleanup from error
            raise

    def activate(self):
        self._require()
        if not self._captured or self._active: raise RuntimeError("Ultra memory participant lacks its admitted beforeimages")
        self._active = True

    def publication_plan(self, capability):
        self._require_fence(capability)
        if not self._active or self.accepted or self.restored: raise RuntimeError("Ultra memory rollback was not admitted or is already consumed")
        before, after = [], []
        try:
            for snapshot in self.snapshots:
                snapshot._busy = True
                fields = snapshot._publication(snapshot.owner)
                names = set(fields) | set(_CONTROL_FIELDS)
                values = {name: snapshot.owner.__dict__[name] for name in names if name in snapshot.owner.__dict__}
                absent = frozenset(name for name in names if name not in snapshot.owner.__dict__)
                before.append((snapshot, values, absent, snapshot.prepared)); after.append((snapshot, fields))
            return _MemoryRootPlan(self, capability, tuple(before), tuple(after))
        finally:
            for snapshot in self.snapshots: snapshot._busy = False

    def retirement(self): return _GroupRetirement(self)

    @property
    def recovery_restored(self): return self.restored

    def _close_snapshot(self, snapshot):
        owner = snapshot.owner
        if snapshot.prepared is not None:
            owner._retired.append(snapshot.prepared); snapshot.prepared = None
        if snapshot.lease is not None:
            owner._retired.append(snapshot.lease); snapshot.lease = None
        # The canonical owner and every peer remain write-fenced throughout
        # callbacks. Only displaced private bundles are allowed to close.
        owner._cleanup(committed=self.restored or self.accepted)
        if owner.__dict__.get(_FIELD) is snapshot: owner.__dict__.pop(_FIELD)
        snapshot.closed, snapshot._active = True, False

    def _cleanup_fenced(self):
        try:
            for snapshot in self.snapshots:
                if not snapshot.closed: self._close_snapshot(snapshot)
        except BaseException as cause: raise UltraMemoryGroupCleanupError(self, cause) from cause

    def retry_cleanup(self):
        self._require()
        if self._active and not (self.restored or self.accepted):
            raise RuntimeError("cannot discard the live collective before-state")
        if self._fence is not None: self._cleanup_fenced()
        else:
            with self.fence("collective-retirement"): self._cleanup_fenced()

    def accept(self):
        self._require()
        if not self._active or self.restored or self.accepted: raise RuntimeError("Ultra collective source acceptance is not live")
        with self.fence("collective-acceptance"):
            self.mark_accepted(self._fence.key)
            self._cleanup_fenced()

    def mark_accepted(self, capability):
        self._require_fence(capability)
        if not self._active or self.restored or self.accepted: raise RuntimeError("collective source acceptance has no live before-state")
        self.accepted = True
        for snapshot in self.snapshots: snapshot.accepted = True

    def retain_recovery(self):
        for owner in self.memories:
            owner.__dict__["_ultra_episode_recovery_required"] = True
            owner.__dict__["_ultra_mutation_recovery_owner"] = self

    def clear_recovery(self, capability):
        self._require_fence(capability)
        if not self.restored: raise RuntimeError("cannot acknowledge an unrewound collective memory source")
        if any(owner.__dict__.get("_ultra_mutation_recovery_owner") not in (None, self) for owner in self.memories):
            raise RuntimeError("another source owns this memory recovery block")
        for owner in self.memories:
            owner.__dict__["_ultra_episode_recovery_required"] = False
            owner.__dict__["_ultra_mutation_recovery_owner"] = None

    def close(self):
        if self.closed: return
        self._require()
        if self._active and not (self.restored or self.accepted):
            self.retain_recovery()
            raise UltraSubstrateMutationRecoveryRequired(self)
        self.retry_cleanup()
        self.closed = True


__all__ = ["UltraMemoryMutationGroup", "UltraMemoryGroupCleanupError"]
