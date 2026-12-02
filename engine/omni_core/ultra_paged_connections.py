"""Explicit disk-backed Ultra26 authority, sharing the resident codec contract.

Only small touched immutable pages are written by local updates. Every matrix
view owns a reader pin; old autograd readers therefore retain their generation
while new readers see updated contacts. The shared bounded cache contains raw
packed bytes, never a float weight mirror. Full byte-stream properties fail
explicitly: native callers must request a bounded resident_tile first.

Page batches use the durable state store's exclusive disposable namespace and
VerifiedBlob pages. Snapshots expose those binary leaves under snapshot-owned
pins, allowing a normal full checkpoint/export to close its own blob inventory.
RAM hooks and native reserve_spill/bind/commit hooks are separate. This module
does not page a Torch owner's eligibility arrays or its complete learning work.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
import gc
import hashlib
from _thread import RLock as _RLock
from itertools import islice
import os
from pathlib import Path
import struct
import sys
import threading
from time import perf_counter_ns
from types import MappingProxyType
import uuid
import weakref

from .acceleration import acceleration_enabled
from .ultra_connections import (UltraConnectionMatrix, UltraParallelContacts, UltraConnectionUpdate,
    UltraContact, UltraConnectionError, ULTRA_CONNECTION_FORMAT, ULTRA_CONNECTION_VERSION,
    ULTRA_STRENGTH_CODEBOOK, MAX_LOCAL_UPDATES, MAX_TILE_CONTACTS, _parallel_append_records)
from .ultra_state_store import (UltraStateStore, VerifiedBlob, _Directory, _safe_ancestors,
    _ORIGINAL_BLOB_MATERIALIZE, _PACKED_READ_AHEAD)
from .ultra_temporal import ResourceHooks, UltraTemporalPause, UltraTemporalCleanupError
from . import ultra_connections as _packed_codec
from . import ultra_packed_slices as _raw_slices
from . import jsonl_span_runtime as _slice_runtime


FORMAT = "omni-ultra-paged-connections"
VERSION = 1
_ENDPOINT = struct.Struct("<QQQ")
_ROLES = ("signs", "strengths", "resistance", "parallel_endpoints", "parallel_flags",
    "parallel_signs", "parallel_strengths", "parallel_resistance")
_PACKED_READ_ORDER = (False, True, True, False) * 2


class PagedAuthorityAccessError(UltraConnectionError):
    pass


def _int(value, name, minimum=0, maximum=(1 << 63) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise UltraConnectionError(f"invalid paged {name}")
    return value


def _stride(columns, bits): return (columns * bits + 7) // 8


def _fields(value, expected):
    if type(value) is not dict or set(value) != set(expected):
        raise UltraConnectionError("paged snapshot has unknown/missing fields")
    return value


@dataclass(eq=False)
class _Batch:
    store: UltraStateStore
    pages: dict
    disk_bytes: int
    metadata_lease: object
    pins: int = 0
    adopted: bool = False
    removed: bool = False


@dataclass(frozen=True)
class _Page:
    digest: str
    size: int
    blob: VerifiedBlob
    batch: _Batch


@dataclass
class _StagedPage:
    digest: str
    size: int
    page: _Page | None = None


@dataclass(frozen=True)
class _Stream:
    pool: "UltraPagePool"
    length: int
    pages: tuple[_Page, ...]

    def __post_init__(self):
        _int(self.length, "stream length")
        expected = (self.length + self.pool.page_bytes - 1) // self.pool.page_bytes
        if type(self.pages) is not tuple or len(self.pages) != expected:
            raise UltraConnectionError("paged stream inventory does not match its length")
        for index, page in enumerate(self.pages):
            if type(page) is not _Page or page.size != min(self.pool.page_bytes, self.length - index * self.pool.page_bytes):
                raise UltraConnectionError("paged stream has a malformed page boundary")

    def read(self, start, count):
        _int(start, "byte offset", 0, self.length)
        _int(count, "read length", 0, self.length - start)
        if count > max(self.pool.page_bytes, MAX_TILE_CONTACTS):
            raise UltraConnectionError("paged read requires a smaller admitted byte range")
        page_bytes = self.pool.page_bytes
        if (acceleration_enabled() and count > 1 and count > page_bytes - start % page_bytes and count <= 7 * page_bytes
                and os.name == "posix"
                and type(self.pool) is UltraPagePool
                and getattr(self.pool.borrow, "__func__", None) is _ORIGINAL_PAGE_BORROW):
            first, last = start // page_bytes, (start + count - 1) // page_bytes
            batch = self.pages[first].batch
            if batch.adopted and batch.pins and not batch.removed and type(batch.store) is UltraStateStore:
                requested = self.pages[first:last + 1]
                if (sum(page.digest not in self.pool._cache for page in requested) >= 2
                        and all(page.batch is batch and batch.pages.get(page.digest) is page
                            and type(page.blob) is VerifiedBlob
                            and getattr(page.blob.materialize, "__func__", None) is _ORIGINAL_BLOB_MATERIALIZE
                            for page in requested)):
                    return self._read_held(start, count, batch, requested)
        return self._read_range(start, count)

    def _read_held(self, start, count, batch, requested):
        pool, ahead, ticket = self.pool, False, None
        eligible = (_PACKED_READ_AHEAD and len(requested) == 2
                    and len(batch.pages) == pool.batch_pages
                    and requested[0].size == requested[1].size == pool.page_bytes >= 65536
                    and requested[0].digest != requested[1].digest)
        if eligible:
            with pool._lock:
                prices = pool._packed_read_prices
                if type(prices) is list:
                    ticket = len(prices)
                    ahead = _PACKED_READ_ORDER[ticket]
                else:
                    ahead = prices
        started = perf_counter_ns() if ticket is not None else 0
        with ExitStack() as scope:
            read, misses = None, 0

            def materialize(blob):
                nonlocal read, misses
                if read is None:
                    pair = (requested[0].blob, requested[1].blob) if ahead else None
                    read = scope.enter_context(batch.store._held_packed_pages(blob.pointer, batch.pages, _ahead=pair))
                misses += 1
                return read(blob)

            output = self._read_range(start, count, materialize)
        if eligible and misses == 2 and (ticket is not None or (ahead and not read.used_ahead)):
            elapsed = perf_counter_ns() - started if ticket is not None else 0
            with pool._lock:
                # A cache hit, aborted read, or concurrent sample is not a
                # complete comparison. No extra reads are made for pricing.
                if pool._packed_read_prices is prices:
                    if ahead and not read.used_ahead:
                        pool._packed_read_prices = False
                    elif ticket is not None and len(prices) == ticket:
                        prices.append(elapsed)
                        if len(prices) == len(_PACKED_READ_ORDER):
                            # Require separation in both ABBA rounds. Ties and
                            # noise retain the original demand reader.
                            demand = min(t for t, use in zip(prices, _PACKED_READ_ORDER) if not use)
                            hinted = max(t for t, use in zip(prices, _PACKED_READ_ORDER) if use)
                            pool._packed_read_prices = hinted * 10 <= demand * 9
        return output

    def _read_range(self, start, count, materialize=None):
        output = bytearray(count)
        position = 0
        while position < count:
            absolute = start + position
            index, offset = divmod(absolute, self.pool.page_bytes)
            page = self.pages[index]
            borrowed = self.pool.borrow(page) if materialize is None else self.pool.borrow(page, _held_pages=materialize)
            with borrowed as data:
                copied = min(count - position, page.size - offset)
                output[position:position + copied] = data[offset:offset + copied]
            position += copied
        return bytes(output)

    def chunks(self):
        for page in self.pages:
            with self.pool.borrow(page) as data:
                yield data


class _Pin:
    def __init__(self, pool, batches, lease):
        self.pool, self.batches, self.lease, self.closed = pool, batches, lease, False

    def close(self):
        with self.pool._lock:
            if self.pool._in_callback: raise RuntimeError("packed pin mutation cannot reenter resource callbacks")
            if self.closed: return
            self.lease.release()
            for batch in self.batches: batch.pins -= 1
            self.pool._pin_count -= 1
            self.closed = True


def _finalize_pin(pin):
    if pin in pin.pool._retired_pins: return  # Explicit retirement owns retry now.
    try:
        pin.close()
    except Exception:
        if pin not in pin.pool._retired_pins: pin.pool._retired_pins.append(pin)


@dataclass
class _CacheEntry:
    data: bytes
    lease: object
    borrows: int = 0


class _SnapshotToken:
    def __init__(self, pin):
        self.pin = pin
        self.finalizer = weakref.finalize(self, _finalize_pin, pin)

    def close(self):
        try:
            self.pin.close()
        except Exception as cause:
            if self.pin not in self.pin.pool._retired_pins:
                self.pin.pool._retired_pins.append(self.pin)
            raise self.pin.pool._cleanup_error(False) from cause
        with self.pin.pool._lock:
            if self.pin in self.pin.pool._retired_pins:
                self.pin.pool._retired_pins.remove(self.pin)
        self.finalizer.detach()


def release_snapshot_readers(value):
    """Explicitly retire only source snapshot pins, never a canonical store.

    This is a host lifecycle operation on snapshots it owns. It prevents an
    exception traceback from indefinitely retaining admitted page readers.
    Failed pin release remains charged on its original pool and is retryable.
    """
    tokens = {}
    def visit(item):
        if type(item) is VerifiedBlob and type(item.store) is _SnapshotStoreView:
            token = item.store._snapshot_pin
            tokens[id(token)] = token
        elif type(item) is dict:
            for child in item.values(): visit(child)
        elif type(item) in (tuple, list):
            for child in item: visit(child)
    visit(value)
    for token in tokens.values(): token.close()


class _GuardedLease:
    def __init__(self, pool, lease): self.pool, self.lease = pool, lease
    def release(self):
        if self.pool._in_callback: raise RuntimeError("packed release cannot recursively reenter resource callbacks")
        self.pool._in_callback = True
        try: return self.lease.release()
        finally: self.pool._in_callback = False


class _GuardedResources:
    def __init__(self, pool, hooks): self.pool, self.hooks = pool, hooks
    def acquire(self, size, purpose):
        if self.pool._in_callback: raise RuntimeError("packed admission cannot recursively reenter resource callbacks")
        self.pool._in_callback = True
        try: lease = self.hooks.acquire(size, purpose)
        finally: self.pool._in_callback = False
        return _GuardedLease(self.pool, lease)


class _GuardedDiskLease:
    def __init__(self, pool, lease): self.pool, self.lease = pool, lease
    def _call(self, method, *args, **kwargs):
        if self.pool._in_callback: raise RuntimeError("packed disk accounting cannot recursively reenter callbacks")
        self.pool._in_callback = True
        try: return getattr(self.lease, method)(*args, **kwargs)
        finally: self.pool._in_callback = False
    def bind_path(self, path): return self._call("bind_path", path)
    def commit(self, **kwargs): return self._call("commit", **kwargs)
    def release(self): return self._call("release")


class _SnapshotStoreView(UltraStateStore):
    """Read-only store view whose lifetime owns the snapshot's page pins."""
    def __init__(self, source, pin): self._source, self._snapshot_pin = source, pin
    def __getattr__(self, name): return getattr(self._source, name)
    def _reserve(self, *args, **kwargs): return self._source._reserve(*args, **kwargs)
    def _blob_chunks(self, blob): return self._source._blob_chunks(blob)
    def close(self): pass  # Never close the batch's canonical store through a view.


class _Transaction:
    def __init__(self, pool):
        self.pool, self.new, self.pending, self.batches = pool, {}, {}, []
        self.finished = False
        self.catalog_scratch = None
        self.scratch = pool.resources.acquire(pool.page_bytes * (pool.batch_pages * 2 + 8) + 16384,
            "Ultra paged packed transaction transfer scratch")

    def page(self, data):
        if type(data) is not bytes or not 0 < len(data) <= self.pool.page_bytes:
            raise UltraConnectionError("immutable packed page has invalid bytes/size")
        digest = hashlib.sha256(data).hexdigest()
        existing = self.pool._pages.get(digest)
        if existing is not None:
            if existing.size != len(data): raise UltraConnectionError("conflicting packed page digest size")
            return existing
        if digest in self.new:
            if self.new[digest].size != len(data): raise UltraConnectionError("conflicting staged page digest size")
            return self.new[digest]
        page = _StagedPage(digest, len(data))
        self.new[digest], self.pending[digest] = page, data
        if len(self.pending) >= self.pool.batch_pages: self.flush()
        return page

    def flush(self):
        if not self.pending: return
        count = len(self.pending)
        estimate = sum(((len(value) + 4095) // 4096) * 4096 for value in self.pending.values()) + 32768
        if self.pool.disk_bytes + sum(batch.disk_bytes for batch in self.batches) + estimate > self.pool.max_disk_bytes:
            raise UltraTemporalPause("Ultra immutable packed pages await disk allocation")
        metadata = self.pool.resources.acquire(8192 + count * 1024, "Ultra immutable packed page metadata")
        store, batch = None, None
        try:
            store = UltraStateStore.create_ephemeral(self.pool.root / ("batch-" + uuid.uuid4().hex), self.pool.owner_scope,
                chunk_bytes=self.pool.page_bytes, metadata_budget_bytes=self.pool.max_metadata_bytes,
                payload_budget_bytes=self.pool.page_bytes * self.pool.batch_pages,
                reserve=self.pool._temporary, reserve_spill=self.pool.reserve_spill)
            batch = _Batch(store, {}, estimate, metadata)
            self.batches.append(batch)
            store.save({"pages": dict(self.pending)}, 0)
            self.pool._execution_io["coreWriteBytes"] += sum(len(value) for value in self.pending.values())
            blobs = store.load(lazy=True)["pages"]
            if set(blobs) != set(self.pending): raise UltraConnectionError("packed page batch closure changed")
            batch.disk_bytes = self.pool._batch_disk_bytes(store)
            if self.pool.disk_bytes + sum(value.disk_bytes for value in self.batches if not value.removed) > self.pool.max_disk_bytes:
                raise UltraTemporalPause("Ultra actual packed file allocation exceeds its disk budget")
            for digest, data in self.pending.items():
                blob = blobs[digest]
                if type(blob) is not VerifiedBlob or blob.size != len(data) or blob.sha256 != digest:
                    raise UltraConnectionError("packed page blob binding changed")
                page = _Page(digest, len(data), blob, batch)
                batch.pages[digest] = page
            for digest, page in batch.pages.items(): self.new[digest].page = page
            self.pending.clear()
        except BaseException as original:
            # A factory failure may retain an exclusive partly-built namespace.
            # Keep its cleanup owner and charge; never adopt it into authority.
            store = store or getattr(original, "retirement_owner", None)
            if batch is None and isinstance(store, UltraStateStore):
                batch = _Batch(store, {}, estimate, metadata)
                self.batches.append(batch)
            if batch is not None:
                try: self.pool._discard_batch(batch)
                except Exception as cleanup: raise self.pool._cleanup_error(False) from cleanup
            else:
                try: metadata.release()
                except Exception:
                    self.pool._retired_cache.append(_CacheEntry(b"", metadata))
                    raise self.pool._cleanup_error(False)
            raise

    def resolve(self, page):
        if type(page) is _StagedPage:
            if page.page is None: raise UltraConnectionError("packed transaction has an unresolved page")
            return page.page
        return page

    def commit(self):
        self.flush()
        if not self.batches:
            self.finished = True
            return
        self.catalog_scratch = self.pool.resources.acquire(4096 +
            (len(self.pool._pages) + sum(len(batch.pages) for batch in self.batches)) * 192 +
            (len(self.pool._batches) + len(self.batches)) * 64, "Ultra packed catalog staging metadata")
        batches, pages = [*self.pool._batches, *self.batches], dict(self.pool._pages)
        for batch in self.batches: pages.update(batch.pages)
        self.pool._batches, self.pool._pages = batches, pages
        for batch in self.batches: batch.adopted = True
        self.finished = True

    def close(self):
        failure = None
        try:
            if not self.finished:
                for batch in reversed(self.batches):
                    if batch not in self.pool._retired_batches: self.pool._discard_batch(batch)
        except BaseException as error:
            failure = error
            # A refusal stops this rollback before earlier batches are tried.
            # Hand all remaining unpublished stores to the same retry owner;
            # the transaction is about to lose its only reference to them.
            for batch in reversed(self.batches):
                if not batch.removed and batch not in self.pool._retired_batches:
                    self.pool._retired_batches.append(batch)
        finally:
            for lease in (self.scratch, self.catalog_scratch):
                if lease is None: continue
                try: lease.release()
                except BaseException as error:
                    self.pool._retired_cache.append(_CacheEntry(b"", lease))
                    failure = failure or error
        if failure is not None:
            error = self.pool._cleanup_error(self.finished)
            if self.finished and hasattr(self, "result"): error.result_owner = self.result
            raise error from failure


class UltraPagePool:
    """A bounded shared packed-page cache and explicitly owned disk batches."""
    def __init__(self, root, owner_scope, *, page_bytes=65536, cache_bytes=2 * 1024 * 1024,
                 max_disk_bytes=1 << 30, max_metadata_bytes=8 * 1024 * 1024,
                 batch_pages=8, resources=None, reserve_spill=None):
        from .ultra_state_store import _scope
        self.owner_scope = _scope(owner_scope)
        self.page_bytes = _int(page_bytes, "page byte size", 32, 1024 * 1024)
        self.cache_bytes = _int(cache_bytes, "cache byte budget")
        self.max_disk_bytes = _int(max_disk_bytes, "disk byte budget", 1)
        self.max_metadata_bytes = _int(max_metadata_bytes, "metadata byte budget", 4096)
        self.batch_pages = _int(batch_pages, "pages per batch", 1, 64)
        self._in_callback = False
        self.resources = _GuardedResources(self, resources or ResourceHooks())
        self.reserve_spill = None if reserve_spill is None else lambda size, purpose: self._reserve_disk(reserve_spill, size, purpose)
        if reserve_spill is not None and not callable(reserve_spill): raise TypeError("disk reservation hook must be callable")
        self._pages, self._batches, self._cache = {}, [], OrderedDict()
        self._packed_read_prices = []
        # Actual logical packed-file I/O, never physical-disk throughput or
        # a fabricated legacy16 owner/accelerator counter. All writes and
        # borrows already hold this pool's lock.
        self._execution_io = {"coreReadBytes": 0, "coreWriteBytes": 0}
        self._retired_pins, self._retired_cache, self._retired_batches, self._retired_clients = deque(), deque(), deque(), deque()
        self._pin_count, self._cache_used, self._closed, self._busy = 0, 0, False, False
        self._lock = threading.RLock()
        self.root = _safe_ancestors(root)
        self.root.mkdir(mode=0o700, exist_ok=True)

    def _reserve_disk(self, callback, size, purpose):
        if self._in_callback: raise RuntimeError("packed disk admission cannot recursively reenter callbacks")
        self._in_callback = True
        try: lease = callback(size, purpose)
        finally: self._in_callback = False
        if lease is None or any(not callable(getattr(lease, name, None)) for name in ("bind_path", "commit", "release")):
            raise TypeError("paged disk hook requires a native bind/commit/release lease")
        return _GuardedDiskLease(self, lease)

    @contextmanager
    def _temporary(self, size, purpose):
        lease = self.resources.acquire(size, purpose)
        try: yield lease
        finally:
            try: lease.release()
            except Exception as cause:
                self._retired_cache.append(_CacheEntry(b"", lease))
                raise self._cleanup_error(False) from cause

    def _table_temporary(self, lengths, purpose):
        allowance = _table_allowance(lengths, self.page_bytes)
        if allowance > self.max_metadata_bytes:
            raise UltraTemporalPause("Ultra packed page table exceeds its admitted metadata allocation")
        return self._temporary(allowance, purpose)

    @contextmanager
    def transaction(self):
        with self._lock:
            if self._closed: raise RuntimeError("Ultra packed page pool is closed")
            if self._busy or self._in_callback: raise RuntimeError("paged authority mutation cannot reenter resource callbacks")
            if self.pending_retirements: raise self._cleanup_error(False)
            self._busy = True
            transaction = None
            try:
                transaction = _Transaction(self)
                yield transaction
            except UltraTemporalCleanupError as error:
                # A surrounding plan/table lease can fail after publication,
                # not only transaction.close(). Preserve the returned reader
                # and its independent charge so callers can adopt, not repeat,
                # that already-published append/update.
                if transaction is not None and transaction.finished and hasattr(transaction, "result"):
                    error.committed = True
                    error.result_owner = transaction.result
                    error.retirement_owner = self
                raise
            finally:
                try:
                    if transaction is not None: transaction.close()
                finally:
                    self._busy = False

    @property
    def disk_bytes(self):
        batches = {id(batch): batch for batch in (*self._batches, *self._retired_batches)}
        return sum(batch.disk_bytes for batch in batches.values() if not batch.removed)
    @property
    def cached_bytes(self): return self._cache_used

    def execution_io_counters(self):
        with self._lock:
            if self._closed: raise RuntimeError("Ultra packed I/O counters outlived their real pool")
            return dict(self._execution_io)

    def trim_cache(self, target_bytes, *, cancelled=None):
        """Reclaim actual decoded cache only, never canonical packed pages.

        Immutable generation pins do not pin disposable decoded copies. Live
        borrows do: callers receive an explicit blocked result rather than a
        fictional reclamation. Failed releases retain both charge and bytes in
        the existing retry queue, and do not change the configured ceiling.
        """
        _int(target_bytes, "decoded cache target")
        if cancelled is not None and not callable(cancelled):
            raise TypeError("cache trim cancellation must be callable")
        with self._lock:
            if self._closed or self._busy or self._in_callback:
                raise RuntimeError("cannot trim a closed, active or reentered Ultra packed cache")
            if self.pending_retirements: raise self._cleanup_error(False)
            self._busy = True
            before, entries = self._cache_used, 0
            try:
                while self._cache_used > target_bytes:
                    if cancelled is not None:
                        self._in_callback = True
                        try: stopped = cancelled()
                        finally: self._in_callback = False
                        if stopped: raise InterruptedError("Ultra decoded cache trim cancelled between pages")
                    candidate = next(((key, value) for key, value in self._cache.items() if not value.borrows), None)
                    if candidate is None: break
                    key, entry = candidate
                    del self._cache[key]
                    size = len(entry.data)
                    try: entry.lease.release()
                    except BaseException as cause:
                        self._retired_cache.append(entry)
                        raise self._cleanup_error(False) from cause
                    self._cache_used -= size
                    entry.data = b""
                    entries += 1
                return {"requestedBytes": target_bytes, "beforeBytes": before,
                    "remainingBytes": self._cache_used, "freedBytes": before - self._cache_used,
                    "evictedEntries": entries, "targetReached": self._cache_used <= target_bytes,
                    "borrowedEntries": sum(bool(entry.borrows) for entry in self._cache.values()),
                    "canonicalReadersInvalidated": False, "learnedGenerationChanged": False}
            finally: self._busy = False

    def set_cache_budget(self, target_bytes, *, cancelled=None):
        """Publish a new cache ceiling only after genuine reclamation fits it."""
        _int(target_bytes, "decoded cache budget")
        with self._lock:
            old = self.cache_bytes
            result = self.trim_cache(target_bytes, cancelled=cancelled)
            if result["targetReached"]: self.cache_bytes = target_bytes
            return {**result, "previousBudgetBytes": old, "budgetBytes": self.cache_bytes,
                "budgetChanged": self.cache_bytes != old}

    @property
    def pinned_readers(self): return self._pin_count
    @property
    def pending_retirements(self):
        return len(self._retired_pins) + len(self._retired_cache) + len(self._retired_batches) + len(self._retired_clients)

    def retain_cleanup_owner(self, owner):
        """Keep an abandoned opt-in client's already-charged cleanup state."""
        with self._lock:
            if not callable(getattr(owner, "_retry_local_cleanup", None)):
                raise TypeError("packed cleanup owner requires a nonrecursive local retry")
            if not any(value is owner for value in self._retired_clients): self._retired_clients.append(owner)

    def _cleanup_error(self, committed):
        error = UltraTemporalCleanupError(self.pending_retirements, committed=committed)
        error.retirement_owner = self
        return error

    @staticmethod
    def _batch_disk_bytes(store):
        total = 0
        with _Directory.root(store.root) as root:
            for name, identity in store._ephemeral_root_files.items():
                try: value = root.stat(name)
                except FileNotFoundError: continue
                if (value.st_dev, value.st_ino) != identity: raise UltraConnectionError("packed page batch metadata identity changed")
                total += value.st_blocks * 512 if hasattr(value, "st_blocks") else value.st_size
            for record in store._ephemeral_generations:
                with root.child(record["name"]) as gen:
                    for name, identity in record["files"].items():
                        value = gen.stat(name)
                        if (value.st_dev, value.st_ino) != identity: raise UltraConnectionError("packed metadata file identity changed")
                        total += value.st_blocks * 512 if hasattr(value, "st_blocks") else value.st_size
                    with gen.child("blobs") as blobs:
                        for name, identity in record["blobs"].items():
                            value = blobs.stat(name)
                            if (value.st_dev, value.st_ino) != identity: raise UltraConnectionError("packed blob file identity changed")
                            total += value.st_blocks * 512 if hasattr(value, "st_blocks") else value.st_size
        return total

    def _pin(self, pages, metadata_bytes):
        with self._lock:
            if self._in_callback: raise RuntimeError("packed pin admission cannot reenter resource callbacks")
            if self._closed: raise RuntimeError("Ultra packed page pool is closed")
            batches = tuple({id(page.batch): page.batch for page in pages}.values())
            if any(batch.removed for batch in batches): raise UltraConnectionError("packed reader refers to a retired batch")
            if metadata_bytes > self.max_metadata_bytes: raise UltraTemporalPause("Ultra packed page table awaits metadata allocation")
            lease = self.resources.acquire(metadata_bytes, "Ultra immutable packed generation reader pin")
            try: pin = _Pin(self, batches, lease)
            except BaseException:
                lease.release(); raise
            for batch in batches: batch.pins += 1
            self._pin_count += 1
            return pin

    @contextmanager
    def borrow(self, page, *, _held_pages=None):
        with self._lock:
            if self._closed or page.batch.removed: raise UltraConnectionError("packed page reader outlived its owned batch")
            if page.digest in self._cache:
                entry = self._cache.pop(page.digest); self._cache[page.digest] = entry
                entry.borrows += 1
                try: yield entry.data
                finally: entry.borrows -= 1
                return
            if self.pending_retirements: raise self._cleanup_error(False)
            while self._cache and self._cache_used + page.size > self.cache_bytes:
                candidate = next(((digest, entry) for digest, entry in self._cache.items() if not entry.borrows), None)
                if candidate is None: break
                _digest, entry = candidate
                self._cache.pop(_digest)
                try: entry.lease.release()
                except Exception as cause:
                    self._retired_cache.append(entry)
                    raise self._cleanup_error(False) from cause
                self._cache_used -= len(entry.data)
            lease = self.resources.acquire(page.size * 4 + 1024, "Ultra bounded packed page read")
            data = None
            retained = False
            try:
                reserve = lambda _size, _purpose: _NoopContext()
                data = (page.blob.materialize(reserve=reserve) if _held_pages is None
                        else page.blob.materialize(reserve=reserve, _held_pages=_held_pages))
                self._execution_io["coreReadBytes"] += len(data)
                if len(data) != page.size or hashlib.sha256(data).hexdigest() != page.digest:
                    raise UltraConnectionError("packed page content digest changed")
                if self._cache_used + page.size <= self.cache_bytes:
                    entry = _CacheEntry(data, lease, 1)
                    self._cache[page.digest] = entry
                    self._cache_used += page.size
                    retained = True
                yield data
            finally:
                if retained: entry.borrows -= 1
                if not retained:
                    try: lease.release()
                    except Exception as cause:
                        self._retired_cache.append(_CacheEntry(data or b"", lease))
                        self._cache_used += len(data or b"")
                        raise self._cleanup_error(False) from cause

    def _discard_batch(self, batch):
        if batch.removed: return
        if batch.pins: raise RuntimeError("cannot discard a packed page batch while readers pin it")
        try:
            batch.store.discard_ephemeral()
            batch.metadata_lease.release()
        except Exception:
            if batch not in self._retired_batches: self._retired_batches.append(batch)
            raise
        batch.removed = True
        for digest, page in batch.pages.items():
            if self._pages.get(digest) is page: self._pages.pop(digest, None)

    def collect(self):
        with self._lock:
            if self._busy or self._in_callback: raise RuntimeError("cannot collect packed pages inside a mutation/callback")
            self.retry_cleanup()
            count = 0
            for batch in tuple(self._batches):
                if batch.pins or batch.removed: continue
                for digest in batch.pages:
                    entry = self._cache.pop(digest, None)
                    if entry is not None:
                        if entry.borrows:
                            self._cache[digest] = entry
                            raise RuntimeError("cannot collect an actively borrowed packed page")
                        try: entry.lease.release()
                        except Exception as cause:
                            self._retired_cache.append(entry)
                            raise self._cleanup_error(False) from cause
                        self._cache_used -= len(entry.data)
                self._discard_batch(batch); count += 1
            self._batches[:] = [batch for batch in self._batches if not batch.removed]
            return count

    def retry_cleanup(self):
        with self._lock:
            if self._in_callback: raise RuntimeError("cannot retry packed cleanup inside a callback")
            while self._retired_pins:
                self._retired_pins[0].close(); self._retired_pins.popleft()
            while self._retired_cache:
                entry = self._retired_cache[0]
                entry.lease.release(); self._cache_used -= len(entry.data); self._retired_cache.popleft()
            while self._retired_batches:
                batch = self._retired_batches[0]
                self._discard_batch(batch)
                self._retired_batches.popleft()
            while self._retired_clients:
                self._retired_clients[0]._retry_local_cleanup()
                self._retired_clients.popleft()

    def close(self):
        with self._lock:
            if self._busy or self._in_callback: raise RuntimeError("cannot close packed pool inside a mutation/callback")
            if self._closed: return
            if self._pin_count: raise RuntimeError("Ultra packed page pool still has pinned readers")
            self.collect()
            for entry in self._cache.values(): entry.lease.release()
            self._cache.clear(); self._cache_used = 0
            self._closed = True


class _NoopContext:
    def __enter__(self): return self
    def __exit__(self, *_): return False


class _StreamWriter:
    def __init__(self, transaction):
        self.transaction, self.buffer, self.pages, self.length = transaction, bytearray(), [], 0

    def write_byte(self, value):
        page_bytes = self.transaction.pool.page_bytes
        if len(self.buffer) >= page_bytes:
            # Preserve retry of a full page left by an interrupted flush.
            return self.write(bytes((value,)))
        self.buffer.append(value)
        self.length += 1
        if len(self.buffer) == page_bytes:
            self.pages.append(self.transaction.page(bytes(self.buffer))); self.buffer.clear()

    def write(self, data):
        view = memoryview(data)
        position = 0
        while position < len(view):
            count = min(self.transaction.pool.page_bytes - len(self.buffer), len(view) - position)
            self.buffer.extend(view[position:position + count]); position += count; self.length += count
            if len(self.buffer) == self.transaction.pool.page_bytes:
                self.pages.append(self.transaction.page(bytes(self.buffer))); self.buffer.clear()

    def finish(self):
        if self.buffer:
            self.pages.append(self.transaction.page(bytes(self.buffer))); self.buffer.clear()
        return self

    def resolved(self):
        return _Stream(self.transaction.pool, self.length, tuple(self.transaction.resolve(page) for page in self.pages))


class _PackedWriter:
    def __init__(self, writer, bits):
        self.writer, self.bits, self.accumulator, self.used = writer, bits, 0, 0

    def write(self, code):
        self.accumulator |= code << self.used
        self.used += self.bits
        if self.used >= 8:
            self.writer.write_byte(self.accumulator & 255)
            self.accumulator >>= 8; self.used -= 8

    def end_row(self):
        if self.used:
            if self.bits == 2: self.accumulator |= 0x55 & (255 << self.used)
            self.writer.write_byte(self.accumulator)
        self.accumulator, self.used = 0, 0


def _table_allowance(lengths, page_bytes):
    return 4096 + sum((length + page_bytes - 1) // page_bytes for length in lengths) * 256


def _geometry(rows, columns):
    _int(rows, "rows"); _int(columns, "columns")
    return tuple(_int(rows * _stride(columns, bits), "packed stream size") for bits in (2, 5, 4))


@dataclass(frozen=True)
class _PagedParallel:
    """Stable independent contacts; deleted slots are explicit tombstones."""
    matrix: object = field(repr=False)
    slots: int
    active: int
    next_id: int

    def __len__(self): return self.active
    @property
    def packed_authoritative_bytes(self):
        return sum(self.matrix._streams[role].length for role in _ROLES[3:])

    def _slot(self, index):
        _int(index, "parallel slot", 0, self.slots - 1)
        m = self.matrix
        identity, row, column = _ENDPOINT.unpack(m._streams["parallel_endpoints"].read(index * 24, 24))
        flag = m._streams["parallel_flags"].read(index, 1)[0]
        return identity, row, column, flag

    def _contact(self, index, identity, row, column):
        m = self.matrix
        return UltraContact(row, column, m._code("parallel_signs", 0, index, self.slots, 2) - 1,
            m._code("parallel_strengths", 0, index, self.slots, 5) + 1,
            m._code("parallel_resistance", 0, index, self.slots, 4), identity)

    def iter_contacts(self, *, _projection=None):
        slots = self.iter_contact_slots() if _projection is None else self.iter_contact_slots(_projection=_projection)
        for _index, contact in slots: yield contact

    def iter_contact_slots(self, *, _projection=None):
        self.matrix._check_open()
        limit = self.slots  # The stock range captures the slot count before the first read.
        index = 0
        if _projection is not None:
            while index < limit:
                if index:
                    # After a real contact is consumed, a projection validator
                    # may have installed a new observer. Decline before making
                    # an extra Python call and resume at the next unread slot.
                    if (sys.getprofile is not _packed_codec._COLD_PROFILE or sys.gettrace is not _packed_codec._COLD_TRACE
                            or _packed_codec._cold_profile() is not None or _packed_codec._cold_trace() is not None):
                        break
                    locate, locate_code = _PROJECTION_WARM_GAP
                    if _projection_warm_gap is not locate or not _slice_runtime.matches(locate, locate_code):
                        break
                    next_index = locate(self, index, _projection)
                    if next_index is None:
                        break
                    index = next_index
                    if index == limit:
                        return
                identity, row, column, flag = self._slot(index)
                if flag:
                    yield index, self._contact(index, identity, row, column)
                index += 1
        for index in range(index, limit):
            identity, row, column, flag = self._slot(index)
            if flag: yield index, self._contact(index, identity, row, column)

    def iter_slot_bindings(self):
        self.matrix._check_open()
        for index in range(self.slots):
            identity, row, column, flag = self._slot(index)
            yield index, identity, row, column, bool(flag)

    def locate(self, contact_id):
        _int(contact_id, "contact id", 0, (1 << 64) - 1)
        # IDs remain sorted even when deletion leaves a tombstone.
        low, high = 0, self.slots
        while low < high:
            middle = (low + high) // 2
            identity, row, column, flag = self._slot(middle)
            if identity < contact_id: low = middle + 1
            elif identity > contact_id: high = middle
            else:
                if flag: return middle, self._contact(middle, identity, row, column)
                break
        raise UltraConnectionError("parallel contact identity is missing")

    def contact(self, contact_id): return self.locate(contact_id)[1]
    def slot(self, contact_id): return self.locate(contact_id)[0]


class UltraPagedConnectionMatrix(UltraConnectionMatrix):
    """Opt-in immutable paged authority using the ordinary Ultra26 arithmetic.

    A generation owns only page references. Read operations reserve bounded
    tiles; updates replace only touched pages, not complete packed streams.
    Old graph readers and snapshot leaves retain explicit batch pins.
    """
    def __init__(self, *args, **kwargs):
        raise TypeError("use from_values/from_resident/from_snapshot with an explicit UltraPagePool")

    def __repr__(self):
        return f"UltraPagedConnectionMatrix(shape={self.shape!r}, packed_bytes={self.packed_authoritative_bytes})"

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def __setattr__(self, name, value): raise AttributeError("paged authority generations are immutable")
    def __delattr__(self, name): raise AttributeError("paged authority generations are immutable")

    @property
    def signs(self): raise PagedAuthorityAccessError("paged signs require a bounded resident_tile")
    @property
    def strengths(self): raise PagedAuthorityAccessError("paged strengths require a bounded resident_tile")
    @property
    def resistance(self): raise PagedAuthorityAccessError("paged resistance requires a bounded resident_tile")

    @classmethod
    def _construct(cls, pool, rows, columns, streams, slots=0, active=0, next_id=0, *, validate=True):
        expected = (*_geometry(rows, columns), slots * 24, slots,
            *(_stride(slots, bits) for bits in (2, 5, 4)))
        if set(streams) != set(_ROLES) or any(streams[role].length != size for role, size in zip(_ROLES, expected)):
            raise UltraConnectionError("packed stream geometry does not match the matrix")
        _int(slots, "parallel slot count"); _int(active, "active contact count", 0, slots)
        _int(next_id, "next contact id", 0, 1 << 64)
        matrix = object.__new__(cls)
        for name, value in (("rows", rows), ("columns", columns), ("pool", pool),
                            ("_streams", MappingProxyType(dict(streams))), ("_closed", False)):
            object.__setattr__(matrix, name, value)
        object.__setattr__(matrix, "parallel", _PagedParallel(matrix, slots, active, next_id))
        pin = pool._pin((page for stream in streams.values() for page in stream.pages),
            _table_allowance(expected, pool.page_bytes))
        object.__setattr__(matrix, "_pin_owner", pin)
        object.__setattr__(matrix, "_finalizer", weakref.finalize(matrix, _finalize_pin, pin))
        try:
            if validate: matrix._validate()
        except BaseException:
            matrix.close(); raise
        return matrix

    def _check_open(self):
        if self._closed or self._pin_owner.closed: raise RuntimeError("paged connection reader is closed")

    def close(self):
        if self._closed: return
        try: self._pin_owner.close()
        except Exception as cause:
            if self._pin_owner not in self.pool._retired_pins: self.pool._retired_pins.append(self._pin_owner)
            raise self.pool._cleanup_error(False) from cause
        self._finalizer.detach()
        object.__setattr__(self, "_closed", True)

    def __enter__(self): self._check_open(); return self
    def __exit__(self, *_): self.close()

    def pin(self):
        self._check_open()
        return self._construct(self.pool, self.rows, self.columns, self._streams,
            self.parallel.slots, len(self.parallel), self.parallel.next_id, validate=False)

    @classmethod
    def from_resident(cls, pool, matrix):
        if type(matrix) is not UltraConnectionMatrix:
            raise TypeError("resident conversion requires the exact resident codec authority")
        lengths = (len(matrix.signs), len(matrix.strengths), len(matrix.resistance),
            len(matrix.parallel.endpoints), len(matrix.parallel),
            len(matrix.parallel.signs), len(matrix.parallel.strengths), len(matrix.parallel.resistance))
        with pool._table_temporary(lengths, "Ultra paged conversion page table"), pool.transaction() as tx:
            writers = {role: _StreamWriter(tx) for role in _ROLES}
            values = (matrix.signs, matrix.strengths, matrix.resistance, matrix.parallel.endpoints,
                None, matrix.parallel.signs, matrix.parallel.strengths, matrix.parallel.resistance)
            for role, value in zip(_ROLES, values):
                if value is None:
                    remaining = len(matrix.parallel)
                    while remaining:
                        count = min(remaining, pool.page_bytes); writers[role].write(b"\x01" * count); remaining -= count
                else:
                    view = memoryview(value)
                    for offset in range(0, len(view), pool.page_bytes): writers[role].write(view[offset:offset + pool.page_bytes])
                writers[role].finish()
            tx.flush()
            result = cls._construct(pool, matrix.rows, matrix.columns,
                {role: writer.resolved() for role, writer in writers.items()}, len(matrix.parallel),
                len(matrix.parallel), matrix.parallel.next_id)
            try: tx.commit()
            except BaseException: result.close(); raise
            tx.result = result
            return result

    @classmethod
    def from_values(cls, pool, rows, columns, signs, strengths=None, resistance=None):
        lengths = (*_geometry(rows, columns), 0, 0, 0, 0, 0)
        with pool._table_temporary(lengths, "Ultra paged initial page table"), pool.transaction() as tx:
            writers = {role: _StreamWriter(tx) for role in _ROLES}
            packers = tuple(_PackedWriter(writers[role], bits) for role, bits in zip(_ROLES[:3], (2, 5, 4)))
            iterators = iter(signs), None if strengths is None else iter(strengths), None if resistance is None else iter(resistance)
            try:
                if columns:
                    for _row in range(rows):
                        for _column in range(columns):
                            sign = _int(next(iterators[0]), "sign", -1, 1)
                            strength = 1 if iterators[1] is None else _int(next(iterators[1]), "strength", 1, 26)
                            resist = 0 if iterators[2] is None else _int(next(iterators[2]), "resistance", 0, 15)
                            for packer, code in zip(packers, (sign + 1, strength - 1, resist)): packer.write(code)
                        for packer in packers: packer.end_row()
            except StopIteration as cause: raise UltraConnectionError("incomplete packed input values") from cause
            sentinel = object()
            if any(source is not None and next(source, sentinel) is not sentinel for source in iterators):
                raise UltraConnectionError("excess packed input values")
            for writer in writers.values(): writer.finish()
            tx.flush()
            result = cls._construct(pool, rows, columns, {role: writer.resolved() for role, writer in writers.items()})
            try: tx.commit()
            except BaseException: result.close(); raise
            tx.result = result
            return result

    @property
    def packed_authoritative_bytes(self): return sum(stream.length for stream in self._streams.values())
    @property
    def metadata_allowance_bytes(self):
        return _table_allowance((stream.length for stream in self._streams.values()), self.pool.page_bytes)
    @property
    def resident_authoritative_bytes(self): return 0

    def accounting(self):
        streams = sum(self._streams[role].length for role in (*_ROLES[:3], *_ROLES[5:]))
        all_bits = 11 * (self.rows * self.columns + self.parallel.slots)
        return {"logicalContactCount": self.rows * self.columns + len(self.parallel),
            "learnedContactBits": self.learned_contact_bits, "rowPaddingBits": streams * 8 - all_bits,
            "parallelEndpointBytes": self._streams["parallel_endpoints"].length,
            "parallelTombstoneBits": 11 * (self.parallel.slots - len(self.parallel)),
            "packedSignBytes": self._streams["signs"].length + self._streams["parallel_signs"].length,
            "packedStrengthBytes": self._streams["strengths"].length + self._streams["parallel_strengths"].length,
            "packedResistanceBytes": self._streams["resistance"].length + self._streams["parallel_resistance"].length,
            "parallelFlagBytes": self.parallel.slots, "packedAuthoritativeBytes": self.packed_authoritative_bytes,
            "metadataAllowanceBytes": self.metadata_allowance_bytes, "residentAuthoritativeBytes": 0,
            "sharedCacheBytes": self.pool.cached_bytes, "sharedPhysicalDiskBytes": self.pool.disk_bytes}

    def _code(self, role, row, column, columns, bits):
        absolute, shift = divmod(column * bits, 8)
        absolute += row * _stride(columns, bits)
        count = 2 if shift + bits > 8 else 1
        data = self._streams[role].read(absolute, count)
        value = data[0] | (data[1] << 8 if count == 2 else 0)
        return (value >> shift) & ((1 << bits) - 1)

    def _validate_codes(self, role, rows, columns, bits, largest):
        if not rows or not columns: return
        stride, used = _stride(columns, bits), (columns * bits) % 8
        stream = self._streams[role]
        # Bounded byte spans are visited once per row/tile, including row padding.
        for row in range(rows):
            for start in range(0, columns, MAX_TILE_CONTACTS):
                end = min(columns, start + MAX_TILE_CONTACTS)
                first, last = (start * bits) // 8, (end * bits + 7) // 8
                data = stream.read(row * stride + first, last - first)
                for column in range(start, end):
                    byte, shift = divmod(column * bits, 8); byte -= first
                    value = data[byte] | (data[byte + 1] << 8 if shift + bits > 8 else 0)
                    if ((value >> shift) & ((1 << bits) - 1)) > largest:
                        raise UltraConnectionError("paged authority contains a reserved connection code")
            if used:
                actual = stream.read((row + 1) * stride - 1, 1)[0] & (255 << used)
                expected = (0x55 & (255 << used)) if bits == 2 else 0
                if actual != expected: raise UltraConnectionError("paged authority has noncanonical row padding")

    def _validate(self):
        for prefix, rows, columns in (("", self.rows, self.columns), ("parallel_", 1, self.parallel.slots)):
            for role, bits, largest in (("signs", 2, 2), ("strengths", 5, 25), ("resistance", 4, 15)):
                self._validate_codes(prefix + role, rows, columns, bits, largest)
        previous, active = -1, 0
        for index in range(self.parallel.slots):
            identity, row, column, flag = self.parallel._slot(index)
            if identity <= previous or identity >= self.parallel.next_id or flag not in (0, 1):
                raise UltraConnectionError("paged parallel identities/flags are invalid")
            self._endpoint(row, column)
            previous, active = identity, active + flag
            if not flag:
                value = self.parallel._contact(index, identity, row, column)
                if (value.sign, value.strength, value.resistance) != (0, 1, 0):
                    raise UltraConnectionError("paged tombstone is not canonical")
        if active != len(self.parallel): raise UltraConnectionError("paged active contact count is invalid")

    def contact(self, row, column):
        self._check_open(); self._endpoint(row, column)
        return UltraContact(row, column, self._code("signs", row, column, self.columns, 2) - 1,
            self._code("strengths", row, column, self.columns, 5) + 1,
            self._code("resistance", row, column, self.columns, 4))

    def _tile_geometry(self, row, rows, column, columns):
        self._check_open()
        _int(row, "tile row", 0, self.rows); _int(column, "tile column", 0, self.columns)
        _int(rows, "tile rows", 0, self.rows - row); _int(columns, "tile columns", 0, self.columns - column)
        if rows > MAX_TILE_CONTACTS or columns > MAX_TILE_CONTACTS or rows * columns > MAX_TILE_CONTACTS:
            raise UltraConnectionError("decoded tile exceeds the bounded contact limit")

    def resident_tile(self, row, rows, column, columns):
        self._tile_geometry(row, rows, column, columns)
        with self.pool._temporary(8192 + rows * columns * 96 + min(len(self.parallel), MAX_TILE_CONTACTS) * 128,
                                 "Ultra paged resident tile scratch"):
            result = self._resident_base_tile(row, rows, column, columns)
            for contact in self.parallel.iter_contacts():
                if row <= contact.row < row + rows and column <= contact.column < column + columns:
                    if len(result.parallel) >= MAX_TILE_CONTACTS: raise UltraTemporalPause("parallel tile needs a smaller admitted range")
                    result = result.with_parallel_contact(contact.row - row, contact.column - column,
                        sign=contact.sign, strength=contact.strength, resistance=contact.resistance)
            return result

    def _resident_base_tile(self, row, rows, column, columns, *, callback_codes=()):
        """Private caller-admitted tile; source pins/verified reads stay live.

        resident_tile holds its existing pool scratch. Device projection holds
        its existing larger host-transfer scratch, avoiding a new/double RCC
        reservation for the same bounded byte tile.
        """
        self._tile_geometry(row, rows, column, columns)
        with _warm_packed_slice(self, row, rows, column, columns, _ROLES[:3], callback_codes) as grouped:
            if grouped:
                from .ultra_packed_slices import packed_base_tile
                def read(role, start, count):
                    self._check_open()
                    return self._streams[role].read(start, count)
                result = packed_base_tile(self.rows, self.columns, read, row, rows, column, columns)
                self._check_open()
                return result
        def codes(role, bits, offset):
            return (self._code(role, r, c, self.columns, bits) + offset
                for r in range(row, row + rows) for c in range(column, column + columns))
        if (acceleration_enabled() and _packed_codec._COLD_RUNTIME and rows * columns >= 512 and _slice_runtime.configured()
                and _packed_codec.sys.getprofile is _packed_codec._COLD_PROFILE
                and _packed_codec.sys.gettrace is _packed_codec._COLD_TRACE
                and _packed_codec._cold_profile() is None and _packed_codec._cold_trace() is None
                and _packed_slice_shapes(self) and self.pool.cache_bytes > 0 and _cold_pack_factory_is_stock()):
            def after_first(first):
                return _cold_tile_handoff(self, row, rows, column, columns, first)
            return UltraConnectionMatrix.from_values(rows, columns, codes("signs", 2, -1),
                codes("strengths", 5, 1), codes("resistance", 4, 0),
                _after_first=(_packed_codec._COLD_TILE_HANDOFF, after_first))
        return UltraConnectionMatrix.from_values(rows, columns, codes("signs", 2, -1),
            codes("strengths", 5, 1), codes("resistance", 4, 0))

    def decode_tile(self, row_start, row_count, column_start, column_count):
        self._tile_geometry(row_start, row_count, column_start, column_count)
        with self.pool._temporary(8192 + row_count * column_count * 40, "Ultra bounded integer tile decode"):
            # Keep the established ≥32×32 lane, and admit only useful
            # long-edge shapes through the same original tile reservation.
            if (acceleration_enabled() and type(self) is UltraPagedConnectionMatrix and type(self.rows) is int
                    and ((32 <= self.rows <= 64 and type(self.columns) is int and 32 <= self.columns <= 64)
                        or (23 <= self.rows <= 64 and _slice_runtime.configured() and _quiet_recurrent_weight_reader()
                            and _packed_slice_shapes(self) and type(self.columns) is int and 23 <= self.columns <= 64
                            and (self.rows >= 48 or self.columns >= 48)))
                    and type(row_start) is int and row_start % 8 == 0
                    and type(row_count) is int and (row_count == 8 or row_count == self.rows - row_start)
                    and 1 <= row_count <= 8
                    and type(column_start) is int and column_start == 0
                    and type(column_count) is int and column_count == self.columns and row_count * column_count >= 128
                    and _slice_runtime.configured() and _quiet_recurrent_weight_reader()):
                # The first ordinary pair does the same cold loads, including
                # any late callback installed by the original page admission.
                def read_row(row):
                    return ((self._code("signs", row, col, self.columns, 2) - 1)
                        * (self._code("strengths", row, col, self.columns, 5) + 1) for col in range(column_count))
                row_values = read_row(row_start)
                assemble = tuple
                first = next(row_values)
                helper, address = _RECURRENT_WEIGHT_RECEIVER
                weights = (helper(self, row_start, row_count, column_count, first) if _maybe_warm_recurrent_weights is helper
                    and _slice_runtime.matches(helper, address) else None)
                if weights is not None:
                    return weights
                return ((first,) + assemble(row_values),) + assemble(
                    tuple(read_row(row)) for row in range(row_start + 1, row_start + row_count))
            return tuple(
                tuple((self._code("signs", row, col, self.columns, 2) - 1)
                    * (self._code("strengths", row, col, self.columns, 5) + 1)
                    for col in range(column_start, column_start + column_count))
                for row in range(row_start, row_start + row_count))

    def iter_forward(self, inputs, **options):
        self._check_open()
        for values in inputs:
            with self.pool._temporary(8192 + (self.rows + self.columns) * 64, "Ultra paged reference forward vectors"):
                yield from super().iter_forward((values,), **options)

    def _accumulate_forward_repeats(self, vector, output, cancelled):
        parallel = self.parallel
        if (not acceleration_enabled() or cancelled is not None or type(self) is not UltraPagedConnectionMatrix
                or type(self.rows) is not int or type(self.columns) is not int
                or not (32 <= self.rows <= 64 and 32 <= self.columns <= 64)
                or type(parallel) is not _PagedParallel
                or type(parallel.slots) is not int or parallel.slots != 1024
                or type(parallel.active) is not int or not 768 <= parallel.active <= 1024
                or not _quiet_recurrent_weight_reader()
                or not _repeat_forward_builtins_are_stock()
                or type(vector) is not tuple or type(output) is not list
                or any(type(value) is not float for value in vector)
                or any(type(value) is not float for value in output)):
            return super()._accumulate_forward_repeats(vector, output, cancelled)
        literal = parallel.iter_contacts()
        first = next(literal, _REPEAT_FORWARD_EMPTY)
        if first is _REPEAT_FORWARD_EMPTY:
            return
        # The original read can issue five cold pages and install a late
        # observer. Its first update also remains literal.
        output[first.row] += vector[first.column] * first.weight
        helper, address = _REPEAT_FORWARD_RECEIVER
        if (_maybe_warm_repeated_forward is helper and _slice_runtime.matches(helper, address)
                and helper(self, parallel, first, vector, output)):
            return
        for contact in literal:
            output[contact.row] += vector[contact.column] * contact.weight

    def iter_input_gradient(self, gradients, **options):
        self._check_open()
        for values in gradients:
            with self.pool._temporary(8192 + (self.rows + self.columns) * 64, "Ultra paged reference adjoint vectors"):
                yield from super().iter_input_gradient((values,), **options)

    def apply_eligibility(self, eligibility, **options):
        self._check_open()
        with self.pool._temporary(4096 + MAX_LOCAL_UPDATES * 192, "Ultra paged sparse eligibility update plan"):
            return super().apply_eligibility(eligibility, **options)

    def _replace(self, tx, changes, *, lengths=None, slots=None, active=None, next_id=None):
        streams = {}
        for role, old in self._streams.items():
            length = old.length if lengths is None else lengths.get(role, old.length)
            pages = []
            for index in range((length + self.pool.page_bytes - 1) // self.pool.page_bytes):
                size = min(self.pool.page_bytes, length - index * self.pool.page_bytes)
                patches = changes.get(role, {}).get(index)
                if not patches and index < len(old.pages) and old.pages[index].size == size:
                    pages.append(old.pages[index]); continue
                data = bytearray(size)
                if index < len(old.pages):
                    with self.pool.borrow(old.pages[index]) as original: data[:min(size, len(original))] = original[:size]
                for offset, (mask, value) in (patches or {}).items():
                    data[offset] = (data[offset] & ~mask) | value
                pages.append(tx.page(bytes(data)))
            streams[role] = length, pages
        tx.flush()
        resolved = {role: _Stream(self.pool, size, tuple(tx.resolve(page) for page in pages)) for role, (size, pages) in streams.items()}
        result = self._construct(self.pool, self.rows, self.columns, resolved,
            self.parallel.slots if slots is None else slots, len(self.parallel) if active is None else active,
            self.parallel.next_id if next_id is None else next_id, validate=False)
        try: tx.commit()
        except BaseException: result.close(); raise
        tx.result = result
        return result

    def _patch_byte(self, changes, role, position, mask, value):
        index, offset = divmod(position, self.pool.page_bytes)
        patches = changes.setdefault(role, {}).setdefault(index, {})
        previous_mask, previous_value = patches.get(offset, (0, 0))
        patches[offset] = previous_mask | mask, (previous_value & ~mask) | (value & mask)

    def _patch_code(self, changes, role, row, column, columns, bits, code):
        byte, shift = divmod(column * bits, 8); byte += row * _stride(columns, bits)
        mask, value = ((1 << bits) - 1) << shift, code << shift
        self._patch_byte(changes, role, byte, mask & 255, value & 255)
        if mask > 255: self._patch_byte(changes, role, byte + 1, mask >> 8, value >> 8)

    def apply_local_updates(self, updates):
        self._check_open()
        with self.pool.transaction() as tx:
            staged, targets = [], set()
            # Admission precedes any bounded update list or byte-patch table.
            with self.pool._temporary(MAX_LOCAL_UPDATES * 384 + self.metadata_allowance_bytes + 4096,
                                      "Ultra paged local update plan"):
                for update in updates:
                    if len(staged) >= MAX_LOCAL_UPDATES: raise UltraConnectionError("too many local updates")
                    if not isinstance(update, UltraConnectionUpdate): raise UltraConnectionError("local update has an invalid type")
                    self._endpoint(update.row, update.column)
                    if update.contact_id is None:
                        original, position = self.contact(update.row, update.column), (update.row, update.column)
                        key = ("base", *position)
                    else:
                        index, original = self.parallel.locate(update.contact_id)
                        if (original.row, original.column) != (update.row, update.column): raise UltraConnectionError("parallel endpoint differs from identity")
                        position, key = (0, index), ("parallel", update.contact_id)
                    if key in targets: raise UltraConnectionError("duplicate local update target")
                    if update.sign is None and update.strength is None and update.resistance is None:
                        raise UltraConnectionError("local update has no replacement")
                    values = (original.sign if update.sign is None else _int(update.sign, "sign", -1, 1),
                        original.strength if update.strength is None else _int(update.strength, "strength", 1, 26),
                        original.resistance if update.resistance is None else _int(update.resistance, "resistance", 0, 15))
                    staged.append((position, update.contact_id is not None, values)); targets.add(key)
                if not staged: return self
                changes = {}
                for (row, column), parallel, values in staged:
                    for role, bits, value in zip(_ROLES[:3], (2, 5, 4), (values[0] + 1, values[1] - 1, values[2])):
                        self._patch_code(changes, ("parallel_" if parallel else "") + role,
                            row, column, self.parallel.slots if parallel else self.columns, bits, value)
                return self._replace(tx, changes)

    def with_parallel_contact(self, row, column, *, sign, strength=1, resistance=0):
        return self.with_parallel_contacts((UltraContact(row, column, sign, strength, resistance),))

    def with_parallel_contacts(self, contacts):
        """Publish one append generation, sharing every unchanged prefix page.

        No per-contact file transactions or unbounded byte-patch dictionaries
        are built. Only a bounded record plan, page tails and new page tables
        are resident. Validation completes before any new payload is written.
        """
        self._check_open()
        bound = len(contacts) if type(contacts) in (tuple, list) else MAX_LOCAL_UPDATES
        if bound > MAX_LOCAL_UPDATES:
            raise UltraConnectionError("parallel append exceeds the bounded contact limit")
        with self.pool.transaction() as tx:
            with self.pool._temporary(4096 + bound * 256, "Ultra parallel append record plan"):
                records = _parallel_append_records(contacts, self.rows, self.columns,
                    self.parallel.next_id, limit=bound)
                if not records: return self
                slots = self.parallel.slots + len(records)
                lengths = {"parallel_endpoints": slots * 24, "parallel_flags": slots,
                    **{"parallel_" + role: _stride(slots, bits) for role, bits in zip(_ROLES[:3], (2, 5, 4))}}
                all_lengths = tuple(lengths.get(role, stream.length) for role, stream in self._streams.items())
                with self.pool._table_temporary(all_lengths, "Ultra parallel append page table"):
                    writers = {}
                    def append_writer(role, prefix_bytes):
                        old = self._streams[role]
                        writer = _StreamWriter(tx)
                        full, remainder = divmod(prefix_bytes, self.pool.page_bytes)
                        writer.pages = list(old.pages[:full])
                        writer.length = full * self.pool.page_bytes
                        if remainder: writer.write(old.read(writer.length, remainder))
                        writers[role] = writer
                        return writer
                    endpoints = append_writer("parallel_endpoints", self._streams["parallel_endpoints"].length)
                    flags = append_writer("parallel_flags", self.parallel.slots)
                    for offset, contact in enumerate(records):
                        endpoints.write(_ENDPOINT.pack(self.parallel.next_id + offset, contact.row, contact.column))
                        flags.write(b"\x01")
                    for role, bits, attribute, offset in (("signs", 2, "sign", 1),
                            ("strengths", 5, "strength", -1), ("resistance", 4, "resistance", 0)):
                        role = "parallel_" + role
                        prefix_bytes, used = divmod(self.parallel.slots * bits, 8)
                        writer = append_writer(role, prefix_bytes)
                        packer = _PackedWriter(writer, bits)
                        if used:
                            packer.accumulator = self._streams[role].read(prefix_bytes, 1)[0] & ((1 << used) - 1)
                            packer.used = used
                        for contact in records: packer.write(getattr(contact, attribute) + offset)
                        packer.end_row()
                    for writer in writers.values(): writer.finish()
                    tx.flush()
                    streams = {role: writers[role].resolved() if role in writers else stream
                        for role, stream in self._streams.items()}
                    result = self._construct(self.pool, self.rows, self.columns, streams,
                        slots, len(self.parallel) + len(records), self.parallel.next_id + len(records), validate=False)
                    try: tx.commit()
                    except BaseException: result.close(); raise
                    tx.result = result
                    return result

    def without_parallel_contact(self, contact_id):
        self._check_open(); index, _contact = self.parallel.locate(contact_id)
        changes = {}
        self._patch_byte(changes, "parallel_flags", index, 255, 0)
        for role, bits, code in zip(_ROLES[:3], (2, 5, 4), (1, 0, 0)):
            self._patch_code(changes, "parallel_" + role, 0, index, self.parallel.slots, bits, code)
        with self.pool._temporary(self.metadata_allowance_bytes, "Ultra parallel removal page table"), self.pool.transaction() as tx:
            return self._replace(tx, changes, active=len(self.parallel) - 1)

    def snapshot(self):
        self._check_open()
        pin = self.pool._pin((page for stream in self._streams.values() for page in stream.pages), self.metadata_allowance_bytes)
        token = _SnapshotToken(pin)
        views = {}
        def blob(page):
            source = page.blob
            view = views.setdefault(id(source.store), _SnapshotStoreView(source.store, token))
            return VerifiedBlob(view, source.pointer, source.sha256, source.size, source.chunk_hashes)
        return {"format": FORMAT, "version": VERSION, "owner_scope": self.pool.owner_scope,
            "shape": self.shape, "page_bytes": self.pool.page_bytes,
            "parallel": {"slots": self.parallel.slots, "active": len(self.parallel), "next_id": self.parallel.next_id},
            "streams": {role: {"length": stream.length, "pages": [
                {"sha256": page.digest, "size": page.size, "blob": blob(page)} for page in stream.pages]}
                for role, stream in self._streams.items()}}

    @classmethod
    def from_snapshot(cls, pool, snapshot, *, _restore_source=None):
        _fields(snapshot, ("format", "version", "owner_scope", "shape", "page_bytes", "parallel", "streams"))
        if snapshot["format"] != FORMAT or type(snapshot["version"]) is not int or snapshot["version"] != VERSION:
            raise UltraConnectionError("unsupported paged connection format/version")
        if snapshot["owner_scope"] != pool.owner_scope or snapshot["page_bytes"] != pool.page_bytes:
            raise UltraConnectionError("paged snapshot owner/page geometry differs")
        shape = snapshot["shape"]
        if type(shape) not in (tuple, list) or len(shape) != 2: raise UltraConnectionError("paged shape is invalid")
        base = _geometry(*shape)
        parallel = _fields(snapshot["parallel"], ("slots", "active", "next_id"))
        slots = _int(parallel["slots"], "parallel slots")
        _int(parallel["active"], "parallel active", 0, slots); _int(parallel["next_id"], "next contact", 0, 1 << 64)
        expected = (*base, slots * 24, slots, *(_stride(slots, bits) for bits in (2, 5, 4)))
        streams = _fields(snapshot["streams"], _ROLES)
        with pool._table_temporary(expected, "Ultra paged restored page table"), pool.transaction() as tx:
            writers = {}
            for role, length in zip(_ROLES, expected):
                record = _fields(streams[role], ("length", "pages"))
                if type(record["length"]) is not int or record["length"] != length or type(record["pages"]) not in (list, tuple):
                    raise UltraConnectionError("paged stream lengths are invalid")
                if len(record["pages"]) != (length + pool.page_bytes - 1) // pool.page_bytes:
                    raise UltraConnectionError("paged stream closure is incomplete")
                writer = _StreamWriter(tx); writers[role] = writer
                for index, value in enumerate(record["pages"]):
                    value = _fields(value, ("sha256", "size", "blob"))
                    expected_size = min(pool.page_bytes, length - index * pool.page_bytes)
                    if type(value["size"]) is not int or value["size"] != expected_size: raise UltraConnectionError("paged leaf boundary differs")
                    leaf = value["blob"]
                    if type(leaf) is VerifiedBlob:
                        if leaf.size != expected_size:
                            raise UltraConnectionError("foreign/oversized packed blob")
                        if leaf.pointer.owner_scope != pool.owner_scope:
                            from .ultra_composite_restore_source import require_composite_blob
                            require_composite_blob(_restore_source, leaf, pool)
                        if _restore_source is not None:
                            from .ultra_composite_restore_source import read_composite_blob
                            data = read_composite_blob(_restore_source, leaf, pool)
                        else: data = leaf.materialize(reserve=lambda _size, _purpose: _NoopContext())
                    elif type(leaf) is bytes: data = leaf
                    else: raise UltraConnectionError("paged leaf is not a verified blob/byte page")
                    if len(data) != expected_size or hashlib.sha256(data).hexdigest() != value["sha256"]:
                        raise UltraConnectionError("paged leaf digest differs")
                    writer.write(data)
                writer.finish()
            tx.flush()
            result = cls._construct(pool, *shape, {role: writer.resolved() for role, writer in writers.items()},
                slots, parallel["active"], parallel["next_id"])
            try: tx.commit()
            except BaseException: result.close(); raise
            tx.result = result
            return result

    def identity(self):
        self._check_open()
        digest = hashlib.sha256()
        digest.update(ULTRA_CONNECTION_FORMAT.encode("ascii"))
        digest.update(struct.pack("<IQQQ", ULTRA_CONNECTION_VERSION, self.rows, self.columns, len(self.parallel)))
        digest.update(self.parallel.next_id.to_bytes(9, "little"))
        for role in _ROLES[:3]:
            for chunk in self._streams[role].chunks(): digest.update(chunk)
        for contact in self.parallel.iter_contacts(): digest.update(_ENDPOINT.pack(contact.contact_id, contact.row, contact.column))
        # Repack active contacts only, so tombstones do not change logical identity.
        for attribute, bits in (("sign", 2), ("strength", 5), ("resistance", 4)):
            accumulator, used = 0, 0
            for contact in self.parallel.iter_contacts():
                code = getattr(contact, attribute) + (1 if attribute == "sign" else -1 if attribute == "strength" else 0)
                accumulator |= code << used; used += bits
                if used >= 8:
                    digest.update(bytes((accumulator & 255,))); accumulator >>= 8; used -= 8
            if used:
                if bits == 2: accumulator |= 0x55 & (255 << used)
                digest.update(bytes((accumulator,)))
        return digest.hexdigest()


_ORIGINAL_PAGE_BORROW = UltraPagePool.borrow

_PACKED_SLICE_READ_BINDINGS = tuple((owner, name, owner.__dict__[name], owner.__dict__[name].__code__,
    owner.__dict__[name].__defaults__, getattr(owner.__dict__[name], "__wrapped__", None))
    for owner, name in ((UltraPagedConnectionMatrix, "contact"), (UltraPagedConnectionMatrix, "_code"),
        (UltraPagedConnectionMatrix, "_check_open"), (_Stream, "read"), (_Stream, "_read_range"),
        (_Stream, "_read_held"), (UltraPagePool, "borrow")))
_PACKED_SLICE_FUNCTION_BINDINGS = tuple((name, globals()[name], globals()[name].__code__, globals()[name].__defaults__)
    for name in ("_int", "_stride"))
_PACKED_SLICE_READ_CLOSURES = tuple((function, function.__closure__,
    tuple(cell.cell_contents for cell in function.__closure__ or ()))
    for _owner, _name, function, _code, _defaults, _wrapped in _PACKED_SLICE_READ_BINDINGS)
_PACKED_SLICE_ATTRIBUTES = tuple((owner, name, owner.__dict__.get(name))
    for owner, names in ((UltraConnectionMatrix, ("__getattribute__", "__getattr__", "__dict__", "rows", "columns")),
        (UltraPagedConnectionMatrix, ("pool", "_streams", "_closed", "_pin_owner", "rows", "columns")),
        (UltraPagePool, ("_cache", "_lock", "_closed", "page_bytes", "cache_bytes")),
        (_Stream, ("pool", "pages", "length")), (_Page, ("digest", "size", "batch", "blob")),
        (_Batch, ("removed",)), (_CacheEntry, ("data", "borrows")))
    for name in (*names, "__getattribute__", "__getattr__", "__dict__"))
_PACKED_SLICE_CLASSES = (UltraPagedConnectionMatrix, UltraPagePool, _Stream, _Page, _Batch, _CacheEntry,
    OrderedDict, _RLock)


def _packed_slice_shapes(matrix):
    if (any(actual is not original for actual, original in zip(
            (UltraPagedConnectionMatrix, UltraPagePool, _Stream, _Page, _Batch, _CacheEntry, OrderedDict, _RLock),
            _PACKED_SLICE_CLASSES)) or type(matrix) is not UltraPagedConnectionMatrix):
        return False
    for owner, name, value in _PACKED_SLICE_ATTRIBUTES:
        if owner.__dict__.get(name) is not value:
            return False
    return (type(matrix.pool) is UltraPagePool and type(matrix.pool._lock) is _RLock
        and type(matrix.pool._cache) is OrderedDict)


def _canonical_packed_slice_source(matrix, *, callback_codes=(), _quiet=False):
    if _PACKED_SLICE_OBSERVER_CODES is None or type(callback_codes) is not tuple:
        return False
    if not _packed_slice_shapes(matrix):
        return False
    if not (_packed_codec._canonical_packed_slice_codec(_quiet=True) if _quiet else
            _packed_codec._canonical_packed_slice_codec(callback_codes=(*_PACKED_SLICE_OBSERVER_CODES, *callback_codes))):
        return False
    for owner, name, function, code, defaults, wrapped in _PACKED_SLICE_READ_BINDINGS:
        actual = owner.__dict__.get(name)
        if (actual is not function or not (_slice_runtime.matches(actual, _COLD_PAGED_IDS[code]) if _quiet
                else getattr(actual, "__code__", None) is code)
                or not (_slice_runtime.matches_defaults(actual, _COLD_PAGED_DEFAULT_IDS[code]) if _quiet
                        else actual.__defaults__ is defaults) or getattr(actual, "__wrapped__", None) is not wrapped):
            return False
        if wrapped is not None:
            wrapped_code, wrapped_defaults = _PACKED_SLICE_WRAPPED_CODES[wrapped]
            if (not (_slice_runtime.matches(wrapped, _COLD_PAGED_IDS[wrapped_code]) if _quiet
                     else wrapped.__code__ is wrapped_code)
                    or not (_slice_runtime.matches_defaults(wrapped, _COLD_PAGED_DEFAULT_IDS[wrapped_code]) if _quiet
                            else wrapped.__defaults__ is wrapped_defaults)):
                return False
    for function, cells, values in _PACKED_SLICE_READ_CLOSURES:
        if function.__closure__ is not cells:
            return False
        try:
            if any(cell.cell_contents is not value for cell, value in zip(cells or (), values)):
                return False
        except ValueError:  # An emptied original closure is unknown code custody.
            return False
    for name, function, code, defaults in _PACKED_SLICE_FUNCTION_BINDINGS:
        actual = globals().get(name)
        if (actual is not function or not (_slice_runtime.matches(actual, _COLD_PAGED_IDS[code]) if _quiet
                else getattr(actual, "__code__", None) is code)
                or not (_slice_runtime.matches_defaults(actual, _COLD_PAGED_DEFAULT_IDS[code]) if _quiet
                        else actual.__defaults__ is defaults)):
            return False
    if (getattr(matrix.contact, "__func__", None) is not UltraPagedConnectionMatrix.contact
            or getattr(matrix._code, "__func__", None) is not UltraPagedConnectionMatrix._code
            or getattr(matrix.pool.borrow, "__func__", None) is not UltraPagePool.borrow):
        return False
    return all(type(matrix._streams[role]) is _Stream
        and getattr(matrix._streams[role].read, "__func__", None) is _Stream.read for role in _ROLES[:3])


def _packed_slice_cache_ready(matrix, row, rows, column, columns, roles):
    """Caller holds the actual pool lock; no admission or provider is called."""
    pool = matrix.pool
    if (pool._closed or matrix._closed or matrix._pin_owner.closed
            or type(pool.page_bytes) is not int or pool.page_bytes < 32
            or type(matrix.rows) is not int or type(matrix.columns) is not int
            or type(row) is not int or type(rows) is not int or type(column) is not int or type(columns) is not int
            or not 0 <= row <= row + rows <= matrix.rows or not 0 <= column <= column + columns <= matrix.columns):
        return False
    for role, bits in (("signs", 2), ("strengths", 5), ("resistance", 4)):
        if role not in roles or not columns or not rows:
            continue
        stream = matrix._streams[role]
        if stream.pool is not pool or type(stream.pages) is not tuple:
            return False
        stride = (matrix.columns * bits + 7) // 8
        first, shift = divmod(column * bits, 8)
        count = (shift + columns * bits + 7) // 8
        # Fixed-width row spans are monotonically increasing. The first and
        # last byte prove whether every row is on the same page; look up that
        # one verified cache entry only once, without changing its LRU order.
        index = (row * stride + first) // pool.page_bytes
        if index != ((row + rows - 1) * stride + first + count - 1) // pool.page_bytes:
            return False
        page = stream.pages[index]
        if (type(page) is not _Page or type(page.batch) is not _Batch or page.batch.removed
                or type(page.digest) is not str or type(page.size) is not int):
            return False
        entry = pool._cache.get(page.digest)
        if (type(entry) is not _CacheEntry or type(entry.data) is not bytes
                or len(entry.data) != page.size or type(entry.borrows) is not int or entry.borrows < 0):
            return False
    return True


@contextmanager
def _warm_packed_slice(matrix, row, rows, column, columns, roles, callback_codes=()):
    # Literal cold borrows may call arbitrary admission/cancellation/read hooks.
    # Warm verified hits call none. One page per role across the whole extent
    # also preserves the literal final LRU key order without replaying reads.
    # The existing RLock prevents cache eviction
    # or pool closure between this extent proof and the final grouped read.
    if acceleration_enabled() and _packed_slice_shapes(matrix):
        pool = matrix.pool
        lock = pool._lock
        with lock:
            if (matrix.pool is pool and pool._lock is lock
                    and _canonical_packed_slice_source(matrix, callback_codes=callback_codes)
                    and _packed_slice_cache_ready(matrix, row, rows, column, columns, roles)):
                yield True
                if matrix.pool is not pool or pool._lock is not lock:
                    raise UltraConnectionError("packed slice lost its original held cache lock")
                return
    yield False


def _cold_pack_factory_is_stock():
    matrix_type, factory, _factory_code, factory_address, pack, _pack_code, pack_address = _COLD_FACTORY
    return (UltraConnectionMatrix is matrix_type and _packed_codec.UltraConnectionMatrix is matrix_type
            and matrix_type.__dict__.get("from_values") is factory and _packed_codec._pack is pack
            and _slice_runtime.matches(factory.__func__, factory_address) and _slice_runtime.matches(pack, pack_address))


def _cold_cache_spans_tile(matrix, row, rows, column, columns, first, slicer, streams):
    # TensorFold's FSR batch plans all bounded spans before publication.
    # These pages are already verified by their owner. A miss must still
    # reach the original scalar reader's ordered disk/admission callbacks.
    pool = matrix.pool
    page_bytes, cache = pool.page_bytes, pool._cache
    if (type(page_bytes) is not int or page_bytes != 65536 or not (1 <= rows <= 32 and 1 <= columns <= 256)
            or pool._closed or matrix._closed or matrix._pin_owner.closed
            or type(matrix._streams) is not MappingProxyType
            or type(matrix.rows) is not int or type(matrix.columns) is not int
            or not 0 <= row <= matrix.rows - rows or not 0 <= column <= matrix.columns - columns):
        return None
    try:
        records, last_touch, verified, multi = {}, {}, {}, False
        for ordinal, (role, bits, _) in enumerate(streams):
            stream = matrix._streams[role]
            if stream.pool is not pool or type(stream.pages) is not tuple or type(stream.length) is not int:
                return None
            stride = (matrix.columns * bits + 7) // 8
            start, shift = divmod(column * bits, 8)
            count = (shift + columns * bits + 7) // 8
            if (row + rows - 1) * stride + start + count > stream.length:
                return None
            role_pages = records[role] = {}
            for current in range(row, row + rows):
                row_start = current * stride
                begin = row_start + start
                end = begin + count - 1
                for index in range(begin // page_bytes, end // page_bytes + 1):
                    if index >= len(stream.pages):
                        return None
                    record = role_pages.get(index)
                    if record is None:
                        page = stream.pages[index]
                        if (type(page) is not _Page or type(page.batch) is not _Batch or page.batch.removed is not False
                                or type(page.digest) is not str or type(page.size) is not int
                                or page.size != min(page_bytes, stream.length - index * page_bytes)):
                            return None
                        digest = page.digest
                        entry = cache.get(digest)
                        if (type(entry) is not _CacheEntry or type(entry.data) is not bytes
                                or len(entry.data) != page.size or type(entry.borrows) is not int or entry.borrows < 0):
                            return None
                        if digest not in verified:
                            if len(verified) >= 16 or _COLD_DIGEST(entry.data).hexdigest() != digest:
                                return None
                            verified[digest] = entry, entry.data
                        elif verified[digest][0] is not entry or verified[digest][1] is not entry.data:
                            return None
                        record = role_pages[index] = (digest, memoryview(entry.data))
                    digest = record[0]
                    # Last scalar use: row, contact column, role, then the
                    # fragment order of a potentially split packed cell.
                    final_byte = min(end, (index + 1) * page_bytes - 1) - row_start
                    cell = min(column + columns - 1, ((final_byte + 1) * 8 - 1) // bits)
                    position = current, cell, ordinal, index
                    previous = last_touch.get(digest)
                    if previous is None or previous < position:
                        last_touch[digest] = position
            multi |= len(role_pages) > 1
        if not multi:
            return None

        def read(role, start, count):
            index, offset = divmod(start, page_bytes)
            pages = records[role]
            here = pages[index][1][offset:offset + count]
            missing = count - len(here)
            if not missing:
                return here
            return bytes(here) + bytes(pages[index + 1][1][:missing])

        result = slicer(matrix.rows, matrix.columns, read, row, rows, column, columns, _first=first)
        touch = cache.move_to_end
        order = sorted(last_touch, key=last_touch.__getitem__)
        if (matrix.pool is not pool or pool._cache is not cache or pool._closed or matrix._closed
                or matrix._pin_owner.closed or gc.callbacks or _packed_codec._cold_profile() is not None
                or _packed_codec._cold_trace() is not None
                or any(cache.get(digest) is not entry or entry.data is not data
                    for digest, (entry, data) in verified.items())):
            return None
    except MemoryError:
        return None
    for digest in order:
        touch(digest)
    return result


def _cold_tile_handoff(matrix, row, rows, column, columns, first):
    slicer, _code, address, streams = _raw_slices._COLD_SLICER
    if (_raw_slices.packed_base_tile is not slicer or not _slice_runtime.matches(slicer, address)
            or _raw_slices._STREAMS is not streams or _raw_slices._integer is not _packed_codec._integer
            or hashlib.sha256 is not _COLD_DIGEST):
        return None
    if not _packed_slice_shapes(matrix):
        return None
    pool, lock = matrix.pool, matrix.pool._lock
    with lock:
        if (matrix.pool is not pool or pool._lock is not lock
                or sys.getprofile is not _packed_codec._COLD_PROFILE or sys.gettrace is not _packed_codec._COLD_TRACE
                or _packed_codec._cold_profile() is not None or _packed_codec._cold_trace() is not None or gc.callbacks
                or not _cold_pack_factory_is_stock()
                or not _canonical_packed_slice_source(matrix, _quiet=True)):
            return None
        if not _packed_slice_cache_ready(matrix, row, rows, column, columns, _ROLES[:3]):
            return _cold_cache_spans_tile(matrix, row, rows, column, columns, first, slicer, streams)
        try:
            # Stage using the existing verified immutable cache images. Leave
            # the cache order and borrow counters untouched until all three
            # copies succeed, so optional scratch refusal stays literal.
            records, verified = {}, set()
            for role, bits, _ in streams:
                index = (row * ((matrix.columns * bits + 7) // 8) + column * bits // 8) // pool.page_bytes
                page = matrix._streams[role].pages[index]
                digest = page.digest
                data = pool._cache[digest].data
                if digest not in verified:
                    if _COLD_DIGEST(data).hexdigest() != digest:
                        return None
                    verified.add(digest)
                records[role] = index * pool.page_bytes, memoryview(data), digest
            def read(role, start, count):
                offset, data, _digest = records[role]
                return data[start - offset:start - offset + count]
            result = slicer(matrix.rows, matrix.columns, read, row, rows, column, columns, _first=first)
        except MemoryError:
            return None
        # Each role touched only one verified page. Its last scalar touch
        # was in this order, also when two roles refer to the same digest.
        for _offset, _data, digest in records.values():
            pool._cache.move_to_end(digest)
        return result


def device_embedding_packed_handoff(matrix, ids, column, columns):
    """Offer the existing post-first-cell handoff to an ordinal row gather."""
    if (not acceleration_enabled() or not _packed_codec._COLD_RUNTIME or not _slice_runtime.configured()
            or sys.getprofile is not _packed_codec._COLD_PROFILE or sys.gettrace is not _packed_codec._COLD_TRACE
            or _packed_codec._cold_profile() is not None or _packed_codec._cold_trace() is not None
            or type(matrix) is not UltraPagedConnectionMatrix or type(ids) is not list
            or type(column) is not int or type(columns) is not int or len(ids) * columns < 512
            or not _packed_slice_shapes(matrix) or not _cold_pack_factory_is_stock()):
        return None
    if (any(type(row) is not int or not 0 <= row < matrix.rows for row in ids)
            or not 0 <= column <= matrix.columns or not 0 < columns <= matrix.columns - column
            or len(ids) * columns > MAX_TILE_CONTACTS):
        return None
    try:
        ordinals = tuple(ids)
        def after_first(first):
            helper, address = _EMBEDDING_HANDOFF
            if _embedding_tile_handoff is not helper or not _slice_runtime.matches(helper, address):
                return None
            return helper(matrix, ordinals, column, columns, first)
        return _packed_codec._COLD_TILE_HANDOFF, after_first
    except MemoryError:
        return None


def _embedding_tile_handoff(matrix, ids, column, columns, first):
    """Only authenticated warm spans; no cold admission or speculative LRU."""
    slicer, _code, address, streams = _raw_slices._COLD_SLICER
    if (_raw_slices.packed_base_tile is not slicer or not _slice_runtime.matches(slicer, address)
            or _raw_slices._STREAMS is not streams or _raw_slices._integer is not _packed_codec._integer
            or hashlib.sha256 is not _COLD_DIGEST or not _packed_slice_shapes(matrix)):
        return None
    pool, lock = matrix.pool, matrix.pool._lock
    with lock:
        if (matrix.pool is not pool or pool._lock is not lock or pool._closed or matrix._closed or matrix._pin_owner.closed
                or sys.getprofile is not _packed_codec._COLD_PROFILE or sys.gettrace is not _packed_codec._COLD_TRACE
                or _packed_codec._cold_profile() is not None or _packed_codec._cold_trace() is not None or gc.callbacks
                or not _cold_pack_factory_is_stock() or not _canonical_packed_slice_source(matrix, _quiet=True)
                or type(pool.page_bytes) is not int or pool.page_bytes < 32 or type(matrix._streams) is not MappingProxyType
                or type(matrix.rows) is not int or type(matrix.columns) is not int):
            return None
        try:
            # TensorFold's distinct-row gather, but in original ordinal
            # order: it may share readonly spans, never reorder the initial
            # cold read/Stop or a real page admission.
            records, strides, authenticated, ordered = {}, {}, set(), []
            for row in ids:
                for role, bits, _ in streams:
                    previous = records.get((role, row))
                    if previous is not None:
                        ordered.append(previous[0])
                        continue
                    stream = matrix._streams[role]
                    if stream.pool is not pool or type(stream.pages) is not tuple:
                        return None
                    stride = (matrix.columns * bits + 7) // 8
                    first_byte, shift = divmod(column * bits, 8)
                    length = (shift + columns * bits + 7) // 8
                    start = row * stride + first_byte
                    index, inner = divmod(start, pool.page_bytes)
                    if not 0 <= row < matrix.rows or index >= len(stream.pages) or inner + length > pool.page_bytes:
                        return None
                    page = stream.pages[index]
                    if (type(page) is not _Page or type(page.batch) is not _Batch or page.batch.removed
                            or type(page.digest) is not str or type(page.size) is not int or inner + length > page.size):
                        return None
                    digest = page.digest
                    entry = pool._cache.get(digest)
                    if (type(entry) is not _CacheEntry or type(entry.data) is not bytes
                            or len(entry.data) != page.size or type(entry.borrows) is not int or entry.borrows < 0):
                        return None
                    if digest not in authenticated:
                        if _COLD_DIGEST(entry.data).hexdigest() != digest:
                            return None
                        authenticated.add(digest)
                    strides[role] = stride, first_byte
                    records[role, row] = digest, memoryview(entry.data)[inner:inner + length]
                    ordered.append(digest)

            def read(role, start, count):
                stride, first_byte = strides[role]
                position, offset = divmod(start, stride)
                if offset != first_byte:
                    raise UltraConnectionError("packed embedding reader lost its original row extent")
                return records[role, ids[position]][1][:count]

            result = slicer(len(ids), matrix.columns, read, 0, len(ids), column, columns, _first=first)
        except MemoryError:
            return None
        # The last contact in each row visits these warm roles in this
        # order. Reproduce that exact LRU order even for digest aliases.
        for digest in ordered:
            pool._cache.move_to_end(digest)
        return result


_EMBEDDING_HANDOFF = _embedding_tile_handoff, id(_embedding_tile_handoff.__code__)


_PACKED_SLICE_WRAPPED_CODES = {wrapped: (wrapped.__code__, wrapped.__defaults__)
    for _owner, _name, _function, _code, _defaults, wrapped in _PACKED_SLICE_READ_BINDINGS if wrapped is not None}
_PACKED_SLICE_OBSERVER_CODES = _packed_codec._slice_instrumentation.callback_code_tree((
    *(code for _owner, _name, _function, code, _defaults, _wrapped in _PACKED_SLICE_READ_BINDINGS),
    *(code for code, _defaults in _PACKED_SLICE_WRAPPED_CODES.values()),
    *(code for _name, _function, code, _defaults in _PACKED_SLICE_FUNCTION_BINDINGS),
    UltraPagedConnectionMatrix.decode_tile.__code__, UltraPagedConnectionMatrix._resident_base_tile.__code__,
    _packed_slice_shapes.__code__, _canonical_packed_slice_source.__code__, _packed_slice_cache_ready.__code__,
    _warm_packed_slice.__code__, _warm_packed_slice.__wrapped__.__code__))
_COLD_PAGED_IDS = {code: id(code) for code in (_PACKED_SLICE_OBSERVER_CODES or ())} if _packed_codec._COLD_RUNTIME else {}
_COLD_PAGED_DEFAULT_IDS = {code: None if defaults is None else id(defaults) for code, defaults in (
    *((code, defaults) for _, _, _, code, defaults, _ in _PACKED_SLICE_READ_BINDINGS),
    *((code, defaults) for _, _, code, defaults in _PACKED_SLICE_FUNCTION_BINDINGS),
    *_PACKED_SLICE_WRAPPED_CODES.values())} if _packed_codec._COLD_RUNTIME else {}
_COLD_FACTORY = (UltraConnectionMatrix, UltraConnectionMatrix.__dict__["from_values"],
    UltraConnectionMatrix.from_values.__func__.__code__, id(UltraConnectionMatrix.from_values.__func__.__code__),
    _packed_codec._pack, _packed_codec._pack.__code__, id(_packed_codec._pack.__code__))
_COLD_DIGEST = hashlib.sha256


# A recurrent block (including a qualified edge block) has three base fields which each fit one
# ordinary packed page. Count only the sign lanes, without constructing the
# per-neuron contacts that the caller otherwise immediately discards.
_RECURRENT_COUNT_CODEC = _canonical_packed_slice_source, id(_canonical_packed_slice_source.__code__)
_RECURRENT_COUNT_SHAPES = _packed_slice_shapes, id(_packed_slice_shapes.__code__)
_RECURRENT_COUNT_MIN_CELLS = 64  # Measured crossover margin, not a codec or storage limit.
_RECURRENT_COUNT_ROLE_BITS = (("signs", 2), ("strengths", 5), ("resistance", 4))
_RECURRENT_COUNT_MASK = int.from_bytes(b"\x55" * 32, "little")
_RECURRENT_COUNT_CONTACT = UltraContact
_RECURRENT_COUNT_ENDPOINT = UltraConnectionMatrix._endpoint, id(UltraConnectionMatrix._endpoint.__code__)
_RECURRENT_COUNT_FIELDS = tuple((name, UltraContact.__dict__.get(name))
    for name in ("__getattribute__", "__getattr__", "__new__", "__setattr__", "row", "column",
                 "sign", "strength", "resistance", "contact_id"))
_RECURRENT_COUNT_GC = gc.get_count, gc.get_threshold
_recurrent_gc_count, _recurrent_gc_threshold = map(partial, _RECURRENT_COUNT_GC)
_RECURRENT_COUNT_OBSERVERS = _packed_codec._row_extensions.ordinary_native_observers_qualified


def quiet_recurrent_count_boundary():
    return (_packed_codec._COLD_RUNTIME and _slice_runtime.configured()
        and sys.getprofile is _packed_codec._COLD_PROFILE and sys.gettrace is _packed_codec._COLD_TRACE
        and _packed_codec._cold_profile() is None and _packed_codec._cold_trace() is None
        and not gc.callbacks and gc.get_count is _RECURRENT_COUNT_GC[0] and gc.get_threshold is _RECURRENT_COUNT_GC[1]
        and _recurrent_gc_threshold()[0] - _recurrent_gc_count()[0] >= 128
        and _packed_codec._row_extensions.ordinary_native_observers_qualified is _RECURRENT_COUNT_OBSERVERS
        and _RECURRENT_COUNT_OBSERVERS())


_QUIET_RECURRENT_COUNT = quiet_recurrent_count_boundary, id(quiet_recurrent_count_boundary.__code__)


_RECURRENT_WEIGHT_BUILTINS = int, range, tuple, any, next


def _quiet_recurrent_weight_reader():
    quiet, address = _QUIET_RECURRENT_COUNT
    return ((int, range, tuple, any, next) == _RECURRENT_WEIGHT_BUILTINS
        and quiet_recurrent_count_boundary is quiet and _slice_runtime.matches(quiet, address) and quiet())


def _maybe_warm_recurrent_weights(matrix, row_start, row_count, columns, first):
    """Borrow only the authenticated warm sign and strength pages of one tile."""
    codec, codec_address = _RECURRENT_COUNT_CODEC
    shapes, shapes_address = _RECURRENT_COUNT_SHAPES
    if (not _quiet_recurrent_weight_reader()
            or _canonical_packed_slice_source is not codec or not _slice_runtime.matches(codec, codec_address)
            or _packed_slice_shapes is not shapes or not _slice_runtime.matches(shapes, shapes_address)
            or hashlib.sha256 is not _COLD_DIGEST or not shapes(matrix)
            or type(matrix.rows) is not int or type(matrix.columns) is not int or type(columns) is not int
            or matrix.columns != columns
            or not ((32 <= matrix.rows <= 64 and 32 <= columns <= 64)
                or (23 <= matrix.rows <= 64 and 23 <= columns <= 64 and (matrix.rows >= 48 or columns >= 48)))
            or type(row_start) is not int or row_start < 0 or row_start % 8
            or type(row_count) is not int or not 1 <= row_count <= 8 or row_start + row_count > matrix.rows
            or (row_count < 8 and row_start + row_count != matrix.rows) or row_count * columns < 128):
        return None
    height = matrix.rows
    sign_stride, strength_stride = (columns * 2 + 7) // 8, (columns * 5 + 7) // 8
    pool, lock = matrix.pool, matrix.pool._lock
    with lock:
        cache, streams, pin = pool._cache, matrix._streams, matrix._pin_owner
        if (pool._closed or pool._busy or pool._in_callback or matrix._closed
                or type(pin) is not _Pin or pin.pool is not pool or pin.closed
                or type(streams) is not MappingProxyType or pool.page_bytes != 65536
                or not codec(matrix, _quiet=True)):
            return None
        try:
            plan = []
            for role, stride in (("signs", sign_stride), ("strengths", strength_stride)):
                length = height * stride
                stream = streams.get(role)
                if (type(stream) is not _Stream or stream.pool is not pool or type(stream.length) is not int
                        or stream.length != length or type(stream.pages) is not tuple or len(stream.pages) != 1):
                    return None
                page = stream.pages[0]
                if (type(page) is not _Page or type(page.batch) is not _Batch or page.batch.removed is not False
                        or type(page.size) is not int or page.size != length or type(page.digest) is not str):
                    return None
                entry = cache.get(page.digest)
                if (type(entry) is not _CacheEntry or type(entry.data) is not bytes or len(entry.data) != length
                        or type(entry.borrows) is not int or entry.borrows < 0):
                    return None
                data = entry.data
                if _COLD_DIGEST(data).hexdigest() != page.digest:
                    return None
                plan.append((page.digest, entry, data))
            sign, strength = plan[0][2], plan[1][2]
            if ((sign[row_start * sign_stride] & 3) - 1) * ((strength[row_start * strength_stride] & 31) + 1) != first:
                return None
            result = []
            for row in range(row_start, row_start + row_count):
                signs = int.from_bytes(sign[row * sign_stride:(row + 1) * sign_stride], "little")
                strengths = int.from_bytes(strength[row * strength_stride:(row + 1) * strength_stride], "little")
                result.append(tuple((((signs >> (2 * col)) & 3) - 1) * (((strengths >> (5 * col)) & 31) + 1)
                    for col in range(columns)))
            result = tuple(result)
            if (matrix.pool is not pool or pool._lock is not lock or pool._cache is not cache or pool._closed
                    or matrix._closed or matrix.rows != height or matrix.columns != columns
                    or matrix._streams is not streams or matrix._pin_owner is not pin or pin.closed
                    or not _quiet_recurrent_weight_reader() or not codec(matrix, _quiet=True)
                    or any(cache.get(key) is not entry or entry.data is not data for key, entry, data in plan)):
                return None
        except MemoryError:
            return None
        for key, _entry, _data in plan:
            cache.move_to_end(key)
        return result


_RECURRENT_WEIGHT_RECEIVER = _maybe_warm_recurrent_weights, id(_maybe_warm_recurrent_weights.__code__)


_REPEAT_FORWARD_LAYOUT = _PagedParallel, _ENDPOINT, _ROLES
_REPEAT_FORWARD_EMPTY = object()
_REPEAT_FORWARD_BUILTINS = all, any, enumerate, float, len, next, type, vars, zip
_REPEAT_FORWARD_FIELDS = tuple((name, UltraContact.__dict__.get(name))
    for name in ("__init__", "__del__", "weight"))
_REPEAT_FORWARD_WEIGHT = UltraContact.weight.fget, id(UltraContact.weight.fget.__code__)
_REPEAT_FORWARD_PARALLEL_FIELDS = tuple((name, _PagedParallel.__dict__.get(name))
    for name in ("__getattribute__", "__getattr__", "__dict__", "matrix", "slots", "active"))
_REPEAT_FORWARD_READERS = tuple((name, fn, id(fn.__code__), fn.__kwdefaults__,
        None if fn.__kwdefaults__ is None else id(fn.__kwdefaults__))
    for cls, name in ((_PagedParallel, "iter_contacts"), (_PagedParallel, "iter_contact_slots"),
        (_PagedParallel, "_slot"), (_PagedParallel, "_contact"))
    for fn in (cls.__dict__[name],))


def _repeat_forward_builtins_are_stock():
    return (all, any, enumerate, float, len, next, type, vars, zip) == _REPEAT_FORWARD_BUILTINS


def _stock_repeat_forward(matrix, parallel):
    codec, address = _RECURRENT_COUNT_CODEC
    weight, weight_address = _REPEAT_FORWARD_WEIGHT
    return (_quiet_recurrent_weight_reader() and _repeat_forward_builtins_are_stock()
        and (_PagedParallel, _ENDPOINT, _ROLES) == _REPEAT_FORWARD_LAYOUT
        and all(_PagedParallel.__dict__.get(name) is value for name, value in _REPEAT_FORWARD_PARALLEL_FIELDS)
        and type(parallel) is _PagedParallel and matrix.parallel is parallel and parallel.matrix is matrix
        and UltraContact is _RECURRENT_COUNT_CONTACT
        and all(UltraContact.__dict__.get(name) is value for name, value in
            (*_RECURRENT_COUNT_FIELDS, *_REPEAT_FORWARD_FIELDS))
        and _slice_runtime.matches(weight, weight_address)
        and all(name not in vars(parallel) and _PagedParallel.__dict__.get(name) is fn
            and _slice_runtime.matches(fn, proof) and _slice_runtime.matches_defaults(fn, None)
            and _slice_runtime.matches_kwdefaults(fn, keywords_id)
            and (keywords is None or len(keywords) == 1 and keywords.get("_projection", False) is None)
            for name, fn, proof, keywords, keywords_id in _REPEAT_FORWARD_READERS)
        and hashlib.sha256 is _COLD_DIGEST and _canonical_packed_slice_source is codec
        and _slice_runtime.matches(codec, address) and codec(matrix, _quiet=True))


def _projection_warm_gap(parallel, start, bounds):
    """Find the next selected contact without materializing unselected warm slots."""
    matrix = parallel.matrix
    readers, readers_code = _PROJECTION_REPEAT_READER
    if (not acceleration_enabled() or type(matrix) is not UltraPagedConnectionMatrix or matrix.shape != (128, 1024)
            or type(parallel.slots) is not int or parallel.slots != 1024
            or type(parallel.active) is not int or not 768 <= parallel.active <= 1024
            or _stock_repeat_forward is not readers or not _slice_runtime.matches(readers, readers_code)
            or not readers(matrix, parallel)):
        return None
    pool, active = matrix.pool, parallel.active
    with pool._lock:
        pin, streams, cache = matrix._pin_owner, matrix._streams, pool._cache
        if (pool._closed or pool._busy or pool._in_callback or matrix._closed
                or type(pin) is not _Pin or pin.pool is not pool or pin.closed
                or type(streams) is not MappingProxyType or pool.page_bytes != 65536):
            return None
        plan = []
        try:
            for role, length in zip(_ROLES[3:], (24576, 1024, 256, 640, 512)):
                stream = streams.get(role)
                if (type(stream) is not _Stream or stream.pool is not pool
                        or type(stream.length) is not int or stream.length != length
                        or type(stream.pages) is not tuple or len(stream.pages) != 1 or "read" in vars(stream)):
                    return None
                page = stream.pages[0]
                if (type(page) is not _Page or type(page.batch) is not _Batch or page.batch.removed is not False
                        or type(page.size) is not int or page.size != length or type(page.digest) is not str):
                    return None
                entry = cache.get(page.digest)
                if (type(entry) is not _CacheEntry or type(entry.data) is not bytes or len(entry.data) != length
                        or type(entry.borrows) is not int or entry.borrows < 0):
                    return None
                data = entry.data
                if _COLD_DIGEST(data).hexdigest() != page.digest:
                    return None
                plan.append((page.digest, entry, data))
            edges, flags = plan[0][2], plan[1][2]
            if flags.count(1) != active or flags.count(0) + active != 1024:
                return None
            lo, hi, left, right = bounds
            selected = flags.find(b"\x01", start)
            while selected >= 0:
                _identity, row, column = _ENDPOINT.unpack_from(edges, selected * 24)
                if lo <= row < hi and left <= column < right:
                    break
                selected = flags.find(b"\x01", selected + 1)
            if selected < 0:
                selected = 1024
            # Nothing in the packed gap scan invokes a reader, allocates a
            # lease, or calls a user hook. Keep the full reader proof above
            # each actual selected contact, and a fresh quiet/custody proof
            # here before publishing only the original last-use LRU order.
            if (matrix.pool is not pool or pool._cache is not cache or pool._closed or matrix._closed
                    or matrix._pin_owner is not pin or pin.closed or matrix._streams is not streams
                    or matrix.parallel is not parallel or parallel.slots != 1024 or parallel.active != active
                    or not _quiet_recurrent_weight_reader()
                    or _stock_repeat_forward is not readers or not _slice_runtime.matches(readers, readers_code)
                    or any(cache.get(key) is not entry or entry.data is not data for key, entry, data in plan)):
                return None
            if selected > start:
                last_active = flags.rfind(b"\x01", start, selected)
                order = ((0, 1) if last_active < 0 else
                         (0, 1, 2, 3, 4) if last_active == selected - 1 else (2, 3, 4, 0, 1))
                for role in order:
                    cache.move_to_end(plan[role][0])
            return selected
        except (MemoryError, KeyError):
            return None


_PROJECTION_WARM_GAP = _projection_warm_gap, id(_projection_warm_gap.__code__)
_PROJECTION_REPEAT_READER = _stock_repeat_forward, id(_stock_repeat_forward.__code__)


def _maybe_warm_repeated_forward(matrix, parallel, first, vector, output):
    """Consume a verified warm suffix without disturbing order or adding a lease."""
    if type(first) is not UltraContact or not _stock_repeat_forward(matrix, parallel):
        return False
    pool, lock = matrix.pool, matrix.pool._lock
    with lock:
        pin, streams, cache = matrix._pin_owner, matrix._streams, pool._cache
        if (pool._closed or pool._busy or pool._in_callback or matrix._closed
                or type(pin) is not _Pin or pin.pool is not pool or pin.closed
                or type(streams) is not MappingProxyType or type(pool.page_bytes) is not int or pool.page_bytes != 65536):
            return False
        slots, active = parallel.slots, parallel.active
        if (type(slots) is not int or slots != 1024 or type(active) is not int or not 768 <= active <= slots
                or len(vector) != matrix.columns or len(output) != matrix.rows):
            return False
        lengths = (24 * slots, slots, (2 * slots + 7) // 8, (5 * slots + 7) // 8, (4 * slots + 7) // 8)
        try:
            plan = []
            for role, length in zip(_ROLES[3:], lengths):
                stream = streams.get(role)
                if (type(stream) is not _Stream or stream.pool is not pool or type(stream.length) is not int
                        or stream.length != length or type(stream.pages) is not tuple or len(stream.pages) != 1
                        or "read" in vars(stream)):
                    return False
                page = stream.pages[0]
                if (type(page) is not _Page or type(page.batch) is not _Batch or page.batch.removed is not False
                        or type(page.size) is not int or page.size != length or type(page.digest) is not str):
                    return False
                entry = cache.get(page.digest)
                if (type(entry) is not _CacheEntry or type(entry.data) is not bytes or len(entry.data) != length
                        or type(entry.borrows) is not int or entry.borrows < 0):
                    return False
                data = entry.data
                if _COLD_DIGEST(data).hexdigest() != page.digest:
                    return False
                plan.append((page.digest, entry, data))
            endpoints, flags = plan[0][2], plan[1][2]
            if flags.count(1) != active or flags.count(0) + active != slots:
                return False
            signs = int.from_bytes(plan[2][2], "little")
            strength = int.from_bytes(plan[3][2], "little")
            resistance = int.from_bytes(plan[4][2], "little")
            start = flags.find(b"\x01")
            # The packed head must agree with the sole literal head the
            # caller already applied. Never replay that addition.
            if (_ENDPOINT.unpack_from(endpoints, start * 24) != (first.contact_id, first.row, first.column)
                    or (((signs >> (start * 2)) & 3) - 1) != first.sign
                    or (((strength >> (start * 5)) & 31) + 1) != first.strength
                    or ((resistance >> (start * 4)) & 15) != first.resistance):
                return False
            result = output.copy()
            for index, (_identity, row, column) in enumerate(_ENDPOINT.iter_unpack(endpoints)):
                if index > start and flags[index]:
                    if row >= len(result) or column >= len(vector):
                        return False
                    weight = (((signs >> (index * 2)) & 3) - 1) * (((strength >> (index * 5)) & 31) + 1)
                    result[row] += vector[column] * weight
            if (matrix.pool is not pool or pool._lock is not lock or pool._cache is not cache or pool._closed
                    or matrix._pin_owner is not pin or pin.closed or matrix._closed or matrix._streams is not streams
                    or parallel.slots != slots or parallel.active != active or not _stock_repeat_forward(matrix, parallel)
                    or any(cache.get(key) is not entry or entry.data is not data for key, entry, data in plan)):
                return False
        except MemoryError:
            return False
        order = (0, 1, 2, 3, 4) if flags[-1] else (2, 3, 4, 0, 1)
        # These are exact floats in the already-owned (at most 64 item)
        # list. Replace cells in place without allocating a slice-recycle
        # buffer after the private allocation/fallback boundary.
        row = 0
        while row < len(result):
            output[row] = result[row]
            row += 1
        for role in order:
            cache.move_to_end(plan[role][0])
        return True


_REPEAT_FORWARD_RECEIVER = _maybe_warm_repeated_forward, id(_maybe_warm_repeated_forward.__code__)


def maybe_warm_recurrent_active_count(matrix, first):
    """Optional warm suffix after the caller has read its first real contact."""
    quiet, quiet_address = _QUIET_RECURRENT_COUNT
    codec, codec_address = _RECURRENT_COUNT_CODEC
    shapes, shapes_address = _RECURRENT_COUNT_SHAPES
    endpoint, endpoint_address = _RECURRENT_COUNT_ENDPOINT
    if (not acceleration_enabled() or quiet_recurrent_count_boundary is not quiet
            or not _slice_runtime.matches(quiet, quiet_address) or not quiet()
            or _canonical_packed_slice_source is not codec or not _slice_runtime.matches(codec, codec_address)
            or _packed_slice_shapes is not shapes or not _slice_runtime.matches(shapes, shapes_address)
            or UltraContact is not _RECURRENT_COUNT_CONTACT or hashlib.sha256 is not _COLD_DIGEST
            or not shapes(matrix) or type(matrix.rows) is not int or not 1 <= matrix.rows <= 64
            or type(matrix.columns) is not int or not 1 <= matrix.columns <= 64
            or matrix.rows * matrix.columns < _RECURRENT_COUNT_MIN_CELLS
            or any(UltraContact.__dict__.get(name) is not value for name, value in _RECURRENT_COUNT_FIELDS)
            or "_endpoint" in UltraPagedConnectionMatrix.__dict__
            or UltraConnectionMatrix.__dict__.get("_endpoint") is not endpoint or not _slice_runtime.matches(endpoint, endpoint_address)
            or "_endpoint" in vars(matrix) or "_check_open" in vars(matrix)):
        return None

    rows, columns = matrix.rows, matrix.columns
    pool, lock = matrix.pool, matrix.pool._lock
    with lock:
        cache, streams, pin = pool._cache, matrix._streams, matrix._pin_owner
        if (matrix.pool is not pool or pool._lock is not lock or pool._closed or pool._busy or pool._in_callback
                or matrix._closed or type(pin) is not _Pin or pin.pool is not pool or pin.closed
                or type(streams) is not MappingProxyType or pool.page_bytes != 65536
                or not codec(matrix, _quiet=True)):
            return None
        try:
            planned = []
            for role, bits in _RECURRENT_COUNT_ROLE_BITS:
                size = rows * ((columns * bits + 7) // 8)
                stream = streams.get(role)
                if (type(stream) is not _Stream or stream.pool is not pool or type(stream.length) is not int
                        or stream.length != size or type(stream.pages) is not tuple or len(stream.pages) != 1):
                    return None
                page = stream.pages[0]
                if (type(page) is not _Page or type(page.batch) is not _Batch or page.batch.removed is not False
                        or type(page.size) is not int or page.size != size or type(page.digest) is not str):
                    return None
                entry = cache.get(page.digest)
                if (type(entry) is not _CacheEntry or type(entry.data) is not bytes or len(entry.data) != size
                        or type(entry.borrows) is not int or entry.borrows < 0):
                    return None
                data = entry.data
                if _COLD_DIGEST(data).hexdigest() != page.digest:
                    return None
                planned.append((page.digest, entry, data))
            signs = planned[0][2]
            if ((signs[0] & 3) != 1) != first:
                return None  # The original first contact is always authoritative.
            count = 0
            if rows == columns == 64:
                mask = _RECURRENT_COUNT_MASK
                for start in range(0, 1024, 32):
                    different = int.from_bytes(signs[start:start + 32], "little") ^ mask
                    count += ((different | (different >> 1)) & mask).bit_count()
            else:
                stride = (columns * 2 + 7) // 8
                # Each row starts on a byte boundary. Ignore that row's
                # padding lanes regardless of the bits stored there.
                mask = _RECURRENT_COUNT_MASK & ((1 << (2 * columns)) - 1)
                for start in range(0, len(signs), stride):
                    different = int.from_bytes(signs[start:start + stride], "little") ^ mask
                    count += ((different | (different >> 1)) & mask).bit_count()
            if (matrix.pool is not pool or pool._lock is not lock or pool._cache is not cache or pool._closed
                    or matrix._closed or matrix._pin_owner is not pin or pin.closed or matrix._streams is not streams
                    or matrix.rows != rows or matrix.columns != columns
                    or not quiet() or not codec(matrix, _quiet=True)
                    or "_endpoint" in UltraPagedConnectionMatrix.__dict__ or "_endpoint" in vars(matrix)
                    or UltraConnectionMatrix.__dict__.get("_endpoint") is not endpoint
                    or not _slice_runtime.matches(endpoint, endpoint_address)
                    or any(cache.get(key) is not entry or entry.data is not data for key, entry, data in planned)):
                return None
        except MemoryError:
            return None  # The original generator owns the not-yet-read suffix.
        # Each original contact would touch these exact already-warm keys;
        # only their last touch affects LRU, in role order even for aliases.
        for key, _entry, _data in planned:
            cache.move_to_end(key)
        return count
