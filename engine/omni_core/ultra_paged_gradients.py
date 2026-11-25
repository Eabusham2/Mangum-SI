"""Transient sparse float64 derivative activity on owned immutable disk pages.

These finite CPU derivatives are not learned model weights, not a floating
master, and never part of a brain checkpoint. An entire incoming tile stream is
staged privately before its accumulated result is published. Implicit zero
pages make initialization constant-sized; dirty page buffers and CPU transfers
are bounded. RAM and disk accounting use the existing explicit UltraPagePool.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import math
from numbers import Real
import struct
import threading
from types import MappingProxyType
import weakref

from .ultra_paged_connections import UltraPagePool, _int, _finalize_pin
from .ultra_temporal import UltraTemporalPause, UltraTemporalCleanupError


MAX_TILE_VALUES = 32 * 256
_DOUBLE = struct.Struct("<d")


class UltraGradientError(ValueError): pass


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real): raise UltraGradientError("derivative must be a finite real value")
    try: result = float(value)
    except (OverflowError, ValueError) as cause: raise UltraGradientError("derivative cannot be represented as float64") from cause
    if not math.isfinite(result): raise UltraGradientError("derivative is nonfinite/overflows float64")
    return result


def _allowance(page_count): return 4096 + page_count * 512


@dataclass(frozen=True)
class GradientTile:
    """Declared bounded geometry for iterable (not tensor) tile input."""
    row: int
    column: int
    rows: int
    columns: int
    values: object


class _OwnedPage:
    def __init__(self, pool, page):
        self.pool, self.page = pool, page
        self.pin = pool._pin(() if page is None else (page,), 512)
        self.finalizer = weakref.finalize(self, _finalize_pin, self.pin)
    def close(self):
        try: self.pin.close()
        except Exception as cause:
            if self.pin not in self.pool._retired_pins: self.pool._retired_pins.append(self.pin)
            raise self.pool._cleanup_error(False) from cause
        self.finalizer.detach()


class _Reader:
    def __init__(self, pool, rows, columns, pages):
        if _allowance(len(pages)) > pool.max_metadata_bytes: raise UltraTemporalPause("derivative sparse index exceeds metadata allocation")
        self.pool, self.rows, self.columns = pool, rows, columns
        self.pages = MappingProxyType(dict(pages))
        self.nbytes = rows * columns * 8
        self.pin = pool._pin(self.pages.values(), _allowance(len(pages)))
        self.finalizer = weakref.finalize(self, _finalize_pin, self.pin)
    def close(self):
        try: self.pin.close()
        except Exception as cause:
            if self.pin not in self.pool._retired_pins: self.pool._retired_pins.append(self.pin)
            raise self.pool._cleanup_error(False) from cause
        self.finalizer.detach()
    def get(self, row, column):
        if self.pin.closed: raise RuntimeError("derivative read generation is closed")
        index, offset = divmod((row * self.columns + column) * 8, self.pool.page_bytes)
        page = self.pages.get(index)
        if page is None: return 0.0
        with self.pool.borrow(page) as data: return _DOUBLE.unpack_from(data, offset)[0]


class _Candidate:
    def __init__(self, grid):
        self.grid, self.pool = grid, grid.pool
        self.base = grid._pin_reader()
        self.dirty, self.overrides, self.retired = OrderedDict(), {}, []
        self.closed, self.metadata = False, None
        try: self.metadata = self.pool.resources.acquire(4096, "Ultra derivative candidate metadata")
        except BaseException:
            self.closed = True
            self.base.close(); raise
    def _error(self, committed=False):
        error = UltraTemporalCleanupError(len(self.retired) + self.pool.pending_retirements, committed=committed)
        error.retirement_owner, error.related_retirement_owners = self, (self.pool,)
        error.derivative_generation_committed = committed
        return error
    def _page(self, index):
        override = self.overrides.get(index)
        return self.base.pages.get(index) if override is None else override.page
    def get(self, row, column):
        index, offset = divmod((row * self.grid.columns + column) * 8, self.pool.page_bytes)
        if index in self.dirty: return _DOUBLE.unpack_from(self.dirty[index][0], offset)[0]
        page = self._page(index)
        if page is None: return 0.0
        with self.pool.borrow(page) as data: return _DOUBLE.unpack_from(data, offset)[0]
    def _release(self, payload, lease):
        try: lease.release()
        except Exception as cause:
            self.retired.append((payload, lease)); raise self._error() from cause
    def _flush(self, index):
        data, _lease = self.dirty[index]
        if index not in self.overrides and _allowance(len(self.overrides) + 1) > self.pool.max_metadata_bytes:
            raise UltraTemporalPause("derivative staged page index needs more metadata allocation")
        old = self.overrides.get(index)
        try:
            with self.pool.transaction() as tx:
                page = None
                if any(data):
                    marker = tx.page(bytes(data)); tx.flush(); page = tx.resolve(marker)
                owner = _OwnedPage(self.pool, page)
                try: tx.commit()
                except BaseException: owner.close(); raise
                self.overrides[index] = owner
                tx.result = self
        except UltraTemporalCleanupError as error:
            error.phase, error.derivative_generation_committed = "derivative-private-page-storage", False
            raise
        entry = self.dirty.pop(index)
        try: self._release(*entry)
        finally:
            if old is not None: old.close()
    def set(self, row, column, value):
        index, offset = divmod((row * self.grid.columns + column) * 8, self.pool.page_bytes)
        if index not in self.dirty:
            while len(self.dirty) >= self.grid.dirty_page_limit: self._flush(next(iter(self.dirty)))
            size = min(self.pool.page_bytes, self.base.nbytes - index * self.pool.page_bytes)
            lease = self.pool.resources.acquire(size * 2 + 1024, "Ultra bounded derivative dirty page")
            try:
                page = self._page(index)
                if page is None: data = bytearray(size)
                else:
                    with self.pool.borrow(page) as raw: data = bytearray(raw)
                self.dirty[index] = (data, lease)
            except BaseException:
                self._release(None, lease); raise
        self.dirty.move_to_end(index)
        _DOUBLE.pack_into(self.dirty[index][0], offset, value)
    def finish(self):
        for index in tuple(self.dirty): self._flush(index)
        count = len(self.base.pages) + sum(index not in self.base.pages for index in self.overrides)
        if _allowance(count) > self.pool.max_metadata_bytes: raise UltraTemporalPause("derivative final sparse index exceeds metadata allocation")
        with self.pool._temporary(_allowance(count), "Ultra derivative final sparse index"):
            pages = dict(self.base.pages)
            for index, owner in self.overrides.items():
                if owner.page is None: pages.pop(index, None)
                else: pages[index] = owner.page
            return _Reader(self.pool, self.grid.rows, self.grid.columns, pages)
    def close(self):
        if self.closed: return
        failure = None
        for index in tuple(self.dirty):
            entry = self.dirty.pop(index)
            try: self._release(*entry)
            except Exception as error: failure = failure or error
        for index in tuple(self.overrides):
            owner = self.overrides.pop(index)
            try: owner.close()
            except Exception as error: failure = failure or error
        try: self.base.close()
        except Exception as error: failure = failure or error
        if self.metadata is not None:
            lease, self.metadata = self.metadata, None
            try: self._release(None, lease)
            except Exception as error: failure = failure or error
        self.closed = True
        if failure is not None or self.retired: raise self._error() from failure
    def _retry_local_cleanup(self):
        while self.retired:
            _payload, lease = self.retired[0]
            lease.release(); self.retired.pop(0)
        if self.closed: self.base.close()
    def retry_cleanup(self):
        self.pool.retry_cleanup(); self._retry_local_cleanup()
    def __del__(self):
        try:
            self.close()
            if self.retired: self.pool.retain_cleanup_owner(self)
        except Exception:
            try: self.pool.retain_cleanup_owner(self)
            except Exception: pass


class UltraPagedGradientGrid:
    """Mutable accumulated transient derivatives with immutable pinned readers."""
    def __init__(self, pool, rows, columns, *, dirty_page_limit=2):
        if not isinstance(pool, UltraPagePool): raise TypeError("derivative grid requires the explicit shared Ultra page pool")
        _int(rows, "derivative rows"); _int(columns, "derivative columns")
        _int(rows * columns * 8, "derivative logical bytes")
        _int(dirty_page_limit, "derivative dirty page limit", 1, 64)
        if pool.page_bytes % 8: raise UltraGradientError("float64 derivative pages require an eight-byte-aligned page size")
        self.pool, self.rows, self.columns = pool, rows, columns
        self.shape, self.dirty_page_limit = (rows, columns), dirty_page_limit
        self._closed, self._busy, self._lock = False, False, threading.RLock()
        self._reader = _Reader(pool, rows, columns, {})
    @classmethod
    def _from_reader(cls, source, reader):
        result = object.__new__(cls)
        for name in ("pool", "rows", "columns", "shape", "dirty_page_limit"): setattr(result, name, getattr(source, name))
        result._closed, result._busy, result._lock, result._reader = False, False, threading.RLock(), reader
        return result
    def _check_open(self):
        if self._closed or self._reader.pin.closed: raise RuntimeError("transient derivative grid is closed")
    @contextmanager
    def _phase(self):
        with self._lock:
            self._check_open()
            if self._busy or self.pool._in_callback: raise RuntimeError("derivative mutation cannot reenter callbacks")
            self._busy = True
            try: yield
            finally: self._busy = False
    def _pin_reader(self):
        self._check_open()
        with self.pool._temporary(_allowance(len(self._reader.pages)), "Ultra derivative read-pin index"):
            return _Reader(self.pool, self.rows, self.columns, self._reader.pages)
    def pin(self):
        with self._lock: return self._from_reader(self, self._pin_reader())
    @property
    def stored_pages(self): return len(self._reader.pages)
    @property
    def logical_bytes(self): return self.rows * self.columns * 8
    def inventory(self):
        return {"transientDerivative": True, "dtype": "float64", "endianness": "little", "shape": self.shape,
            "logicalBytes": self.logical_bytes, "storedPages": self.stored_pages,
            "packedBytes": sum(page.size for page in self._reader.pages.values()),
            "metadataAllowanceBytes": _allowance(self.stored_pages), "floatMasterWeights": False}
    def _tile_geometry(self, row, rows, column, columns):
        _int(row, "derivative tile row", 0, self.rows); _int(column, "derivative tile column", 0, self.columns)
        _int(rows, "derivative tile rows", 1, self.rows - row); _int(columns, "derivative tile columns", 1, self.columns - column)
        if rows * columns > MAX_TILE_VALUES: raise UltraGradientError("derivative tile exceeds bounded transfer")
    @staticmethod
    def _cancel(cancelled):
        if cancelled is not None and cancelled(): raise InterruptedError("transient derivative accumulation cancelled before publication")
    def _tile(self, record):
        if type(record) is GradientTile:
            return record.row, record.column, record.rows, record.columns, record.values
        if type(record) not in (tuple, list) or len(record) != 3: raise UltraGradientError("derivative stream requires row/column/value tiles")
        row, column, values = record
        if type(values).__module__.startswith("torch"):
            import torch
            if (not isinstance(values, torch.Tensor) or values.layout != torch.strided or values.ndim != 2
                    or values.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
                raise UltraGradientError("derivative tensor dtype/layout/geometry is invalid")
            rows, columns = values.shape
        elif type(values) in (list, tuple) and values and type(values[0]) in (list, tuple):
            rows, columns = len(values), len(values[0])
        else: raise UltraGradientError("iterable derivative tiles require a declared GradientTile geometry")
        return row, column, rows, columns, values
    def _values(self, values, rows, columns):
        if type(values).__module__.startswith("torch"):
            import torch
            if (not isinstance(values, torch.Tensor) or values.layout != torch.strided or values.ndim != 2
                    or tuple(values.shape) != (rows, columns)
                    or values.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
                raise UltraGradientError("declared derivative tensor geometry/dtype differs")
            converted = values.detach().to(device="cpu", dtype=torch.float64)
            if not bool(torch.isfinite(converted).all().item()): raise UltraGradientError("derivative tensor is nonfinite")
            return tuple(tuple(float(converted[row, column].item()) for column in range(columns)) for row in range(rows))
        source, result, sentinel = iter(values), [], object()
        for _row in range(rows):
            record = next(source, sentinel)
            if record is sentinel: raise UltraGradientError("derivative tile has too few rows")
            cells, output = iter(record), []
            for _column in range(columns):
                value = next(cells, sentinel)
                if value is sentinel: raise UltraGradientError("derivative tile has too few columns")
                output.append(_finite(value))
            if next(cells, sentinel) is not sentinel: raise UltraGradientError("derivative tile has too many columns")
            result.append(tuple(output))
        if next(source, sentinel) is not sentinel: raise UltraGradientError("derivative tile has too many rows")
        return tuple(result)
    def _publish(self, reader):
        previous, self._reader = self._reader, reader
        try: previous.close()
        except UltraTemporalCleanupError as error:
            error.committed, error.derivative_generation_committed, error.result_owner = True, True, self
            error.phase = "derivative-grid-publication"
            raise
    def add_tiles(self, tiles, *, cancelled=None):
        with self._phase():
            candidate, committed, result, source, source_closed = _Candidate(self), False, None, None, False
            try:
                source = iter(tiles)
                for record in source:
                    self._cancel(cancelled)
                    row, column, rows, columns, values = self._tile(record)
                    self._tile_geometry(row, rows, column, columns)
                    with self.pool._temporary(8192 + rows * columns * 80, "Ultra bounded derivative incoming tile"):
                        values = self._values(values, rows, columns)
                        for local_row in range(rows):
                            self._cancel(cancelled)
                            for local_column in range(columns):
                                value = candidate.get(row + local_row, column + local_column) + values[local_row][local_column]
                                if not math.isfinite(value): raise UltraGradientError("accumulated derivative overflows float64")
                                if value != candidate.get(row + local_row, column + local_column):
                                    candidate.set(row + local_row, column + local_column, value)
                source_closed = True
                close_source = getattr(source, "close", None)
                if callable(close_source): close_source()
                self._cancel(cancelled)
                result = candidate.finish()
                self._cancel(cancelled)
                committed = True
                self._publish(result)
            finally:
                failure = None
                if source is not None and not source_closed:
                    close_source = getattr(source, "close", None)
                    if callable(close_source):
                        try: close_source()
                        except BaseException as error: failure = error
                if not committed and result is not None:
                    try: result.close()
                    except BaseException as error:
                        if failure is None or isinstance(error, UltraTemporalCleanupError): failure = error
                try: candidate.close()
                except BaseException as error:
                    if failure is None or isinstance(error, UltraTemporalCleanupError): failure = error
                if not committed and not candidate.retired and not self.pool.pending_retirements:
                    try: self.pool.collect()
                    except BaseException as error:
                        if failure is None or isinstance(error, UltraTemporalCleanupError): failure = error
                if failure is not None:
                    if isinstance(failure, UltraTemporalCleanupError):
                        failure.derivative_generation_committed = committed
                        if committed: failure.committed, failure.result_owner = True, self
                    raise failure
        return self
    def add_tile(self, row, column, values, *, rows=None, columns=None, cancelled=None):
        if (rows is None) != (columns is None): raise UltraGradientError("both iterable tile dimensions are required")
        record = (row, column, values) if rows is None else GradientTile(row, column, rows, columns, values)
        return self.add_tiles((record,), cancelled=cancelled)
    def add_grid(self, other, *, cancelled=None):
        if not isinstance(other, UltraPagedGradientGrid) or other.shape != self.shape:
            raise UltraGradientError("combined derivative grids have different geometry")
        with other.pin() as reader:
            if not reader.stored_pages:
                self._cancel(cancelled); return self
            return self.add_tiles(reader.iter_tiles(cancelled=cancelled), cancelled=cancelled)
    def read_values(self, row, rows, column, columns):
        with self._lock:
            self._check_open(); self._tile_geometry(row, rows, column, columns)
            with self.pool._temporary(8192 + rows * columns * 48, "Ultra bounded derivative read values"):
                return tuple(tuple(self._reader.get(r, c) for c in range(column, column + columns)) for r in range(row, row + rows))
    def read_tile(self, row, rows, column, columns):
        import torch
        self._tile_geometry(row, rows, column, columns)
        with self.pool._temporary(8192 + rows * columns * 64, "Ultra bounded CPU derivative tensor"):
            return torch.tensor(self.read_values(row, rows, column, columns), device="cpu", dtype=torch.float64)
    def iter_tiles(self, *, tile_rows=32, tile_columns=256, cancelled=None):
        _int(tile_rows, "derivative tile rows", 1, MAX_TILE_VALUES); _int(tile_columns, "derivative tile columns", 1, MAX_TILE_VALUES)
        if tile_rows * tile_columns > MAX_TILE_VALUES: raise UltraGradientError("derivative tile traversal exceeds bounded transfer")
        with self.pin() as reader:
            for row in range(0, self.rows, tile_rows):
                for column in range(0, self.columns, tile_columns):
                    self._cancel(cancelled)
                    yield row, column, reader.read_tile(row, min(tile_rows, self.rows - row), column, min(tile_columns, self.columns - column))
    def clear(self):
        with self._phase():
            if not self.stored_pages: return self
            self._publish(_Reader(self.pool, self.rows, self.columns, {}))
        return self
    reset = clear
    def close(self):
        with self._lock:
            if self._closed: return
            if self._busy or self.pool._in_callback: raise RuntimeError("cannot close a derivative grid during mutation/callback")
            self._reader.close()
            self.pool.collect()
            self._closed = True
    def retry_cleanup(self): self.pool.retry_cleanup()
    def __enter__(self): self._check_open(); return self
    def __exit__(self, *_): self.close()
