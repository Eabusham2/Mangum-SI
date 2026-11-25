"""Opt-in fixed-width activity vectors on the same owned Ultra page pool.

This is integer eligibility/control state, not another learned weight model.
The immutable authority is explicit little-endian int16 or uint8 pages. An
owner may narrow the legal range (credits -32767..32767; stability 0..15).
Ranges are persisted and restore requires an exact expected dtype/range.

Candidates retain a private read pin and sparse page overrides. Only a bounded
number of dirty byte pages remain resident; evictions write immutable batches
through UltraPagePool, under the same separate RAM/native spill hooks. No
implicit iterable/bytes conversion can silently materialize a complete vector.
The host still owns neural transaction publication and its remaining scratch.
Stable contact-ID/slot binding is also the host's responsibility; this indexed
storage does not reinterpret active-contact ordinals as persistent identities.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import struct
import threading
import weakref

from .ultra_paged_connections import (UltraPagePool, _Stream, _StreamWriter,
    _SnapshotToken, _SnapshotStoreView, _finalize_pin, _NoopContext, _int, _fields,
    _table_allowance)
from .ultra_connections import MAX_TILE_CONTACTS
from .ultra_state_store import ByteSource, VerifiedBlob
from .ultra_temporal import UltraTemporalPause, UltraTemporalCleanupError


FORMAT = "omni-ultra-paged-activity"
VERSION = 1
_DTYPES = {"int16": (2, -32768, 32767), "uint8": (1, 0, 255)}


class UltraActivityError(ValueError): pass


def _layout(dtype, length, value_range):
    if type(dtype) is not str or dtype not in _DTYPES: raise UltraActivityError("activity dtype must be int16 or uint8")
    _int(length, "activity vector length")
    width, lower, upper = _DTYPES[dtype]
    if value_range is None: value_range = (lower, upper)
    if type(value_range) not in (tuple, list) or len(value_range) != 2:
        raise UltraActivityError("activity value range must have two explicit endpoints")
    minimum = _int(value_range[0], "activity minimum", lower, upper)
    maximum = _int(value_range[1], "activity maximum", minimum, upper)
    size = _int(length * width, "activity packed bytes")
    return width, size, (minimum, maximum)


def _encode(dtype, value, value_range):
    _int(value, "activity value", *value_range)
    return struct.pack("<h", value) if dtype == "int16" else bytes((value,))


def _decode(dtype, raw): return struct.unpack("<h", raw)[0] if dtype == "int16" else raw[0]


class _PageReader:
    """A staged page's pin survives either adoption or unconfirmed cleanup."""
    def __init__(self, pool, page, allowance):
        self.pool, self.page = pool, page
        self.pin = pool._pin((page,), allowance)
        self.finalizer = weakref.finalize(self, _finalize_pin, self.pin)

    def close(self):
        try: self.pin.close()
        except Exception as cause:
            if self.pin not in self.pool._retired_pins: self.pool._retired_pins.append(self.pin)
            raise self.pool._cleanup_error(False) from cause
        self.finalizer.detach()


class UltraPagedVector:
    """Immutable bounded-read integer vector with independent reader lifetime."""
    def __init__(self, *args, **kwargs): raise TypeError("use explicit UltraPagedVector factories")
    def __setattr__(self, *_): raise AttributeError("paged activity generations are immutable")
    def __delattr__(self, *_): raise AttributeError("paged activity generations are immutable")
    def __repr__(self): return f"UltraPagedVector(dtype={self.dtype!r}, length={self.length}, range={self.value_range!r})"

    @classmethod
    def _construct(cls, pool, dtype, length, value_range, stream, *, validate=False):
        width, size, value_range = _layout(dtype, length, value_range)
        if type(stream) is not _Stream or stream.pool is not pool or stream.length != size:
            raise UltraActivityError("activity page stream geometry differs from its dtype/length")
        result = object.__new__(cls)
        for name, value in (("pool", pool), ("dtype", dtype), ("length", length), ("value_range", value_range),
                            ("width", width), ("nbytes", size), ("_stream", stream), ("_closed", False)):
            object.__setattr__(result, name, value)
        pin = pool._pin(stream.pages, _table_allowance((size,), pool.page_bytes))
        object.__setattr__(result, "_pin_owner", pin)
        object.__setattr__(result, "_finalizer", weakref.finalize(result, _finalize_pin, pin))
        try:
            if validate: result._validate_range()
        except BaseException:
            result.close(); raise
        return result

    @classmethod
    def from_values(cls, pool, *, dtype, length, values, value_range=None):
        _width, size, value_range = _layout(dtype, length, value_range)
        with pool._table_temporary((size,), "Ultra activity initial page table"), pool.transaction() as tx:
            writer, source = _StreamWriter(tx), iter(values)
            try:
                for _index in range(length): writer.write(_encode(dtype, next(source), value_range))
            except StopIteration as cause: raise UltraActivityError("activity values end before declared length") from cause
            sentinel = object()
            if next(source, sentinel) is not sentinel: raise UltraActivityError("activity has excess values")
            writer.finish(); tx.flush()
            result = cls._construct(pool, dtype, length, value_range, writer.resolved())
            try: tx.commit()
            except BaseException: result.close(); raise
            tx.result = result
            return result

    @classmethod
    def zeros(cls, pool, *, dtype, length, value_range=None):
        _width, size, value_range = _layout(dtype, length, value_range)
        if not value_range[0] <= 0 <= value_range[1]: raise UltraActivityError("zero is outside the declared activity range")
        with pool._table_temporary((size,), "Ultra activity zero page table"), pool.transaction() as tx:
            writer, remaining = _StreamWriter(tx), size
            while remaining:
                count = min(pool.page_bytes, remaining); writer.write(b"\x00" * count); remaining -= count
            writer.finish(); tx.flush()
            result = cls._construct(pool, dtype, length, value_range, writer.resolved())
            try: tx.commit()
            except BaseException: result.close(); raise
            tx.result = result
            return result

    def _check_open(self):
        if self._closed or self._pin_owner.closed: raise RuntimeError("paged activity reader is closed")

    def close(self):
        if self._closed: return
        try: self._pin_owner.close()
        except Exception as cause:
            if self._pin_owner not in self.pool._retired_pins: self.pool._retired_pins.append(self._pin_owner)
            raise self.pool._cleanup_error(False) from cause
        self._finalizer.detach(); object.__setattr__(self, "_closed", True)

    def __enter__(self): self._check_open(); return self
    def __exit__(self, *_): self.close()
    def __len__(self): return self.length
    def __iter__(self): raise TypeError("paged activity requires bounded values(start,count) or iter_chunks(), not full sequence conversion")

    def __getitem__(self, index):
        self._check_open(); _int(index, "activity index", 0, self.length - 1)
        return _decode(self.dtype, self._stream.read(index * self.width, self.width))

    def values(self, start, count):
        self._check_open(); _int(start, "activity range start", 0, self.length)
        _int(count, "activity range length", 0, min(MAX_TILE_CONTACTS, self.length - start))
        with self.pool._temporary(4096 + count * 40, "Ultra bounded activity values"):
            return tuple(self[index] for index in range(start, start + count))

    def pin(self):
        self._check_open()
        return self._construct(self.pool, self.dtype, self.length, self.value_range, self._stream)

    def candidate(self, *, dirty_page_limit=2):
        self._check_open()
        return UltraPagedVectorCandidate(self, dirty_page_limit=dirty_page_limit)

    def resized(self, length, *, fill=0):
        """Share complete old pages, changing only the new boundary/tail.

        This is typed storage resizing, not contact compaction: owners retain
        their own permanent ID/slot binding and must not rewind those IDs.
        """
        self._check_open()
        _width, size, value_range = _layout(self.dtype, length, self.value_range)
        encoded = _encode(self.dtype, fill, self.value_range)
        if length == self.length: return self.pin()
        with self.pool._table_temporary((size,), "Ultra activity resized page table"), self.pool.transaction() as tx:
            pages = []
            for index in range((size + self.pool.page_bytes - 1) // self.pool.page_bytes):
                start = index * self.pool.page_bytes
                count = min(self.pool.page_bytes, size - start)
                if index < len(self._stream.pages) and self._stream.pages[index].size == count:
                    pages.append(self._stream.pages[index]); continue
                phase = start % self.width
                pattern = encoded * ((count + phase + self.width - 1) // self.width)
                data = bytearray(pattern[phase:phase + count])
                if index < len(self._stream.pages):
                    with self.pool.borrow(self._stream.pages[index]) as original:
                        copied = min(len(original), count)
                        data[:copied] = original[:copied]
                pages.append(tx.page(bytes(data)))
            tx.flush()
            stream = _Stream(self.pool, size, tuple(tx.resolve(page) for page in pages))
            result = self._construct(self.pool, self.dtype, length, value_range, stream)
            try: tx.commit()
            except BaseException: result.close(); raise
            tx.result = result
            return result

    def iter_chunks(self, *, chunk_bytes=None):
        self._check_open()
        maximum = self.pool.page_bytes if chunk_bytes is None else _int(chunk_bytes, "activity byte-source chunk", 1, 16 * 1024 * 1024)
        for page in self._stream.chunks():
            for offset in range(0, len(page), maximum): yield page[offset:offset + maximum]

    def byte_source(self, *, chunk_bytes=None):
        if chunk_bytes is not None: _int(chunk_bytes, "activity byte-source chunk", 1, 16 * 1024 * 1024)
        reader = self.pin()
        # The bound method owns the read pin until the host drops this leaf.
        def chunks(): yield from reader.iter_chunks(chunk_bytes=chunk_bytes)
        return ByteSource(self.nbytes, chunks)

    def inventory(self):
        return {"dtype": self.dtype, "endianness": "little", "length": self.length,
            "valueRange": self.value_range, "packedBytes": self.nbytes, "residentAuthorityBytes": 0,
            "pageCount": len(self._stream.pages), "metadataAllowanceBytes": _table_allowance((self.nbytes,), self.pool.page_bytes)}

    def _validate_range(self):
        if self.value_range == _DTYPES[self.dtype][1:]: return
        carry = b""
        for chunk in self.iter_chunks():
            data = carry + chunk
            complete = len(data) - (len(data) % self.width)
            if self.dtype == "int16":
                for (value,) in struct.iter_unpack("<h", memoryview(data)[:complete]): _int(value, "stored activity value", *self.value_range)
            else:
                for value in data: _int(value, "stored activity value", *self.value_range)
            carry = data[complete:]
        if carry: raise UltraActivityError("activity has an incomplete integer boundary")

    def snapshot(self):
        self._check_open()
        pin = self.pool._pin(self._stream.pages, _table_allowance((self.nbytes,), self.pool.page_bytes))
        token = _SnapshotToken(pin)
        views = {}
        pages = []
        for page in self._stream.pages:
            source = page.blob
            view = views.setdefault(id(source.store), _SnapshotStoreView(source.store, token))
            leaf = VerifiedBlob(view, source.pointer, source.sha256, source.size, source.chunk_hashes)
            pages.append({"sha256": page.digest, "size": page.size, "blob": leaf})
        return {"format": FORMAT, "version": VERSION, "owner_scope": self.pool.owner_scope,
            "dtype": self.dtype, "endianness": "little", "value_range": self.value_range,
            "length": self.length, "page_bytes": self.pool.page_bytes, "pages": pages}

    @classmethod
    def from_snapshot(cls, pool, snapshot, *, dtype, value_range, _restore_source=None):
        _fields(snapshot, ("format", "version", "owner_scope", "dtype", "endianness", "value_range", "length", "page_bytes", "pages"))
        _width, size, expected = _layout(dtype, snapshot["length"], value_range)
        stored = snapshot["value_range"]
        if (snapshot["format"] != FORMAT or type(snapshot["version"]) is not int or snapshot["version"] != VERSION
                or snapshot["owner_scope"] != pool.owner_scope or snapshot["dtype"] != dtype
                or snapshot["endianness"] != "little" or type(stored) not in (tuple, list)
                or len(stored) != 2 or any(type(value) is not int for value in stored) or tuple(stored) != expected
                or type(snapshot["page_bytes"]) is not int or snapshot["page_bytes"] != pool.page_bytes):
            raise UltraActivityError("activity snapshot format/owner/dtype/range/endianness differs")
        pages = snapshot["pages"]
        if type(pages) not in (tuple, list) or len(pages) != (size + pool.page_bytes - 1) // pool.page_bytes:
            raise UltraActivityError("activity page closure is incomplete")
        with pool._table_temporary((size,), "Ultra activity restored page table"), pool.transaction() as tx:
            writer = _StreamWriter(tx)
            for index, record in enumerate(pages):
                _fields(record, ("sha256", "size", "blob"))
                expected_size = min(pool.page_bytes, size - index * pool.page_bytes)
                if type(record["size"]) is not int or record["size"] != expected_size:
                    raise UltraActivityError("activity page length differs")
                leaf = record["blob"]
                if type(leaf) is VerifiedBlob:
                    if leaf.size != expected_size:
                        raise UltraActivityError("activity byte leaf has a foreign/oversized owner")
                    if leaf.pointer.owner_scope != pool.owner_scope:
                        from .ultra_composite_restore_source import require_composite_blob
                        require_composite_blob(_restore_source, leaf, pool)
                    if _restore_source is not None:
                        from .ultra_composite_restore_source import read_composite_blob
                        data = read_composite_blob(_restore_source, leaf, pool)
                    else: data = leaf.materialize(reserve=lambda _size, _purpose: _NoopContext())
                elif type(leaf) is bytes: data = leaf
                else: raise UltraActivityError("activity leaf requires verified immutable bytes")
                if len(data) != expected_size or hashlib.sha256(data).hexdigest() != record["sha256"]:
                    raise UltraActivityError("activity page digest changed")
                writer.write(data)
            writer.finish(); tx.flush()
            result = cls._construct(pool, dtype, snapshot["length"], expected, writer.resolved(), validate=True)
            try: tx.commit()
            except BaseException: result.close(); raise
            tx.result = result
            return result


class UltraPagedVectorCandidate:
    """Private bounded dirty cache; publication remains the neural owner's job."""
    def __init__(self, source, *, dirty_page_limit):
        _int(dirty_page_limit, "activity dirty page limit", 2, 64)
        self.pool, self.dtype, self.width, self.length = source.pool, source.dtype, source.width, len(source)
        self.value_range, self.nbytes = source.value_range, source.nbytes
        self.dirty_page_limit = dirty_page_limit
        self._dirty, self._overrides, self._retired = OrderedDict(), {}, []
        self._closed, self._busy, self._lock, self._base, self._metadata = False, True, threading.RLock(), None, None
        self._metadata = self.pool.resources.acquire(4096, "Ultra activity candidate metadata")
        try: self._base = source.pin()
        except BaseException:
            lease, self._metadata = self._metadata, None
            self._closed = True
            try: lease.release()
            except Exception:
                self._retired.append((None, lease))
                error = self._cleanup_error(False); error.result_owner = self
                raise error
            raise
        finally: self._busy = False

    def __len__(self): return self.length
    def __iter__(self): raise TypeError("candidate activity requires indexed or bounded reads")

    def _cleanup_error(self, committed):
        error = UltraTemporalCleanupError(len(self._retired) + self.pool.pending_retirements, committed=committed)
        error.retirement_owner = self
        error.related_retirement_owners = (self.pool,)
        return error

    @contextmanager
    def _phase(self, *, closing=False):
        with self._lock:
            if self._busy or self.pool._in_callback: raise RuntimeError("activity candidate cannot recursively reenter callbacks")
            if self._closed and not closing: raise RuntimeError("activity candidate is closed")
            if not closing and (self._retired or self.pool.pending_retirements): raise self._cleanup_error(False)
            self._busy = True
            try: yield
            finally: self._busy = False

    @property
    def dirty_pages(self): return len(self._dirty)
    @property
    def staged_pages(self): return len(self._overrides)
    @property
    def pending_retirements(self): return len(self._retired) + self.pool.pending_retirements

    def _page(self, index):
        owner = self._overrides.get(index)
        return self._base._stream.pages[index] if owner is None else owner.page

    def _byte(self, absolute):
        index, offset = divmod(absolute, self.pool.page_bytes)
        if index in self._dirty: return self._dirty[index][0][offset]
        with self.pool.borrow(self._page(index)) as data: return data[offset]

    def __getitem__(self, index):
        with self._lock:
            if self._closed: raise RuntimeError("activity candidate is closed")
            _int(index, "activity index", 0, self.length - 1)
            start = index * self.width
            raw = bytes(self._byte(start + offset) for offset in range(self.width))
            return _decode(self.dtype, raw)

    def values(self, start, count):
        _int(start, "activity start", 0, self.length)
        _int(count, "activity count", 0, min(MAX_TILE_CONTACTS, self.length - start))
        with self.pool._temporary(4096 + count * 40, "Ultra bounded candidate values"):
            return tuple(self[index] for index in range(start, start + count))

    def _retire_buffer(self, entry):
        data, lease = entry
        try: lease.release()
        except Exception as cause:
            self._retired.append((data, lease))
            raise self._cleanup_error(False) from cause

    def _flush_page(self, index):
        data, _lease = self._dirty[index]
        if index not in self._overrides and 4096 + (len(self._overrides) + 1) * 512 > self.pool.max_metadata_bytes:
            raise UltraTemporalPause("activity sparse page index needs more metadata allocation or an owner-partitioned step")
        old = self._overrides.get(index)
        try:
            with self.pool.transaction() as tx:
                marker = tx.page(bytes(data)); tx.flush()
                owner = _PageReader(self.pool, tx.resolve(marker), 512)
                try: tx.commit()
                except BaseException: owner.close(); raise
                self._overrides[index] = owner
                tx.result = self
        except UltraTemporalCleanupError as error:
            # A page batch can be coherent while this indexed write or vector
            # commit has not happened. Never treat it as neural publication.
            error.phase = "activity-candidate-page-storage"
            error.activity_generation_committed = False
            raise
        entry = self._dirty.pop(index)
        try: self._retire_buffer(entry)
        finally:
            if old is not None: old.close()

    def _load_page(self, index, protected):
        if index in self._dirty:
            self._dirty.move_to_end(index); return
        while len(self._dirty) >= self.dirty_page_limit:
            victim = next((key for key in self._dirty if key not in protected), None)
            if victim is None: raise UltraTemporalPause("activity integer boundary needs a larger dirty cache")
            self._flush_page(victim)
        page = self._page(index)
        lease = self.pool.resources.acquire(page.size * 2 + 1024, "Ultra activity bounded dirty page")
        try:
            with self.pool.borrow(page) as original: data = bytearray(original)
            self._dirty[index] = (data, lease)
        except BaseException:
            try: lease.release()
            except Exception:
                self._retired.append((None, lease)); raise self._cleanup_error(False)
            raise

    def __setitem__(self, index, value):
        with self._phase():
            _int(index, "activity index", 0, self.length - 1)
            raw = _encode(self.dtype, value, self.value_range)
            if self[index] == value: return
            start = index * self.width
            targets = {((start + offset) // self.pool.page_bytes) for offset in range(self.width)}
            # Load/admit all affected pages before either byte of an int16 changes.
            for page in sorted(targets): self._load_page(page, targets)
            for offset, byte in enumerate(raw):
                page, within = divmod(start + offset, self.pool.page_bytes)
                self._dirty[page][0][within] = byte

    def _close_storage(self, *, committed, result=None):
        failure = None
        for index in tuple(self._dirty):
            entry = self._dirty.pop(index)
            try: self._retire_buffer(entry)
            except Exception as error: failure = failure or error
        for index in tuple(self._overrides):
            owner = self._overrides.pop(index)
            try: owner.close()
            except Exception as error: failure = failure or error
        if self._base is not None:
            try: self._base.close()
            except Exception as error: failure = failure or error
        if self._metadata is not None:
            lease, self._metadata = self._metadata, None
            try: self._retire_buffer((None, lease))
            except Exception as error: failure = failure or error
        self._closed = True
        if failure is not None:
            error = self._cleanup_error(committed)
            error.phase = "activity-candidate-retirement"
            error.activity_generation_committed = committed
            if result is not None: error.result_owner = result
            raise error from failure

    def commit(self):
        with self._phase():
            for index in tuple(self._dirty): self._flush_page(index)
            with self.pool._table_temporary((self.nbytes,), "Ultra activity committed page table"):
                stream = _Stream(self.pool, self.nbytes, tuple(self._page(index) for index in range(len(self._base._stream.pages))))
                result = UltraPagedVector._construct(self.pool, self.dtype, self.length, self.value_range, stream)
            self._close_storage(committed=True, result=result)
            return result

    def discard(self):
        with self._phase(closing=True):
            if not self._closed: self._close_storage(committed=False)
        self.retry_cleanup()

    close = discard

    def retry_cleanup(self):
        with self._phase(closing=True):
            self.pool.retry_cleanup()
            self._retry_local_cleanup()

    def _retry_local_cleanup(self):
        while self._retired:
            _data, lease = self._retired[0]
            try: lease.release()
            except Exception as cause: raise self._cleanup_error(False) from cause
            self._retired.pop(0)
        if self._closed and self._base is not None: self._base.close()

    def __del__(self):
        try:
            if not getattr(self, "_closed", True): self._close_storage(committed=False)
            if getattr(self, "_retired", None): self.pool.retain_cleanup_owner(self)
        except Exception:
            # Resurrection here is only an owned cleanup receipt, never an
            # active vector. Opaque failed-release charges remain reachable.
            try: self.pool.retain_cleanup_owner(self)
            except Exception: pass

    def __enter__(self): return self
    def __exit__(self, *_): self.discard()
