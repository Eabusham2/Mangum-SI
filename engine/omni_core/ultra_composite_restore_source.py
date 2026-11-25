"""Exact global-neural3 byte provenance for original component page pools.

No Blob is relabeled and no foreign namespace is generally accepted. A real
global restore issues an ephemeral grant for one exact unpublished candidate,
one saved owner record, one selected Store pointer and that actual native
pool. Ordinary single-owner restore keeps its original scope checks.
"""
from __future__ import annotations
import threading

from .ultra_state_store import VerifiedBlob, StatePointer

_KEY = object()


class _OwnerGrant:
    def __init__(self, key, source, canonical, candidate, value):
        if key is not _KEY: raise ValueError("composite restore grant must be issued by its verified neural parent")
        self.source, self.canonical, self.candidate, self.value = source, canonical, candidate, value
        self.pool = canonical.paged_state_pool if hasattr(canonical, "paged_state_pool") else canonical.pool
        self.leaves = {}
        def visit(item, depth=0):
            if depth > 128: raise ValueError("composite restored leaf nesting exceeds its admitted schema")
            if type(item) is VerifiedBlob:
                if item.store is not source.adapter.store or item.pointer != source.pointer:
                    raise ValueError("composite restored blob has another authoritative Store generation")
                self.leaves[id(item)] = item
            elif type(item) is dict:
                for child in item.values(): visit(child, depth + 1)
            elif type(item) in (tuple, list):
                for child in item: visit(child, depth + 1)
        visit(value)

    def require_candidate(self, candidate, value):
        self.source.require_active()
        if (candidate is not self.candidate or value is not self.value or candidate.owner_id != self.canonical.owner_id
                or (candidate.paged_state_pool if hasattr(candidate, "paged_state_pool") else candidate.pool) is not self.pool):
            raise ValueError("composite byte grant belongs to another exact restore candidate/record/pool")

    def require_blob(self, blob, pool):
        self.require_candidate(self.candidate, self.value)
        candidate = self.candidate
        active = (getattr(candidate, "_mutation_phase", None) == "restore-packed-state"
            if hasattr(candidate, "paged_state_pool") else getattr(candidate, "_busy", False))
        if (not active or pool is not self.pool or self.leaves.get(id(blob)) is not blob
                or type(blob) is not VerifiedBlob or blob.pointer != self.source.pointer or blob.store is not self.source.adapter.store):
            raise ValueError("foreign byte grant is not in its exact active canonical restore phase")

    def read_blob(self, blob, pool):
        self.require_blob(blob, pool)
        source = self.source.reader.byte_source(blob, min(65536, pool.page_bytes))
        return b"".join(source._chunks(min(65536, pool.page_bytes)))


class UltraCompositeRestoreSource:
    def __init__(self, key, adapter, closure, state, pointer, reader):
        from .ultra_native_neural_state import UltraNativeNeuralState, FORMAT
        if (key is not _KEY or type(adapter) is not UltraNativeNeuralState or type(pointer) is not StatePointer
                or not adapter._busy or closure.ownership is None or state.get("format") != FORMAT
                or state.get("version") != 3 or state.get("connectedOwnership") != closure.ownership.descriptor()
                or pointer.owner_scope != adapter.store.owner_scope or state.get("ownerScope") != pointer.owner_scope
                or state.get("revision") != pointer.revision):
            raise ValueError("composite page restore needs its actual validated global neural3 pointer/ownership")
        from .ultra_verified_store_source import UltraVerifiedStoreSource
        if type(reader) is not UltraVerifiedStoreSource or reader.store is not adapter.store or reader.pointer != pointer:
            raise ValueError("composite restore needs its exact retained verified Store source")
        self.adapter, self.closure, self.state, self.pointer, self.reader = adapter, closure, state, pointer, reader
        self.thread, self.active = threading.get_ident(), True
        self.records = {id(owner): (owner, entry["state"]) for family in ("projections", "recurrences")
            for owner, entry in zip(getattr(closure, family), state[family])}

    def require_active(self):
        if (not self.active or self.thread != threading.get_ident() or not self.adapter._busy
                or self.adapter.store.owner_scope != self.pointer.owner_scope):
            raise ValueError("composite page restore provenance expired or belongs to another thread/store")

    def grant(self, canonical, candidate, value):
        self.require_active()
        record = self.records.get(id(canonical))
        if record is None or record[0] is not canonical or record[1] is not value:
            raise ValueError("composite page restore omitted or changed a canonical owner record")
        return _OwnerGrant(_KEY, self, canonical, candidate, value)

    def close(self):
        self.active = False
        self.records.clear()
        self.closure = self.state = None
        self.adapter = self.reader = None


def require_composite_blob(source, blob, pool):
    if type(source) is not _OwnerGrant: raise ValueError("foreign packed bytes require their exact typed global-parent restore grant")
    source.require_blob(blob, pool)


def _verified_composite_restore_source(adapter, closure, state, pointer, reader):
    return UltraCompositeRestoreSource(_KEY, adapter, closure, state, pointer, reader)


def read_composite_blob(source, blob, pool):
    if type(source) is not _OwnerGrant: raise ValueError("composite packed read needs its exact restore candidate grant")
    return source.read_blob(blob, pool)


__all__ = ["UltraCompositeRestoreSource", "require_composite_blob"]
