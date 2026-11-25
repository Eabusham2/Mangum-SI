"""Typed compact STDP controls; float activity is not learned weight storage.

Resident controls are int16 or IEEE754 float32 arrays. Optional cold controls
use the same UltraPagePool as recurrence: int16 credits, or explicitly tagged
float32 little-endian bits on uint8 pages. The latter never impersonates the
separate uint8[0,15] metaplasticity codec. All reads and dirty writes are bounded.
"""
from __future__ import annotations

from array import array
import math
import struct
import sys

from .ultra_paged_activity import UltraPagedVector
from .ultra_paged_connections import UltraPagePool


FORMAT = "omni-ultra-recurrent-control"
VERSION = 1
_MAX_READ = 4096


def _layout(dtype, length, bounds, pool):
    if type(dtype) is not str or dtype not in ("int16", "float32") or type(length) is not int or length < 0:
        raise ValueError("recurrent control dtype or length is invalid")
    if (type(bounds) is not tuple or len(bounds) != 2 or type(bounds[0]) not in (int, float)
            or not math.isfinite(bounds[0]) or (bounds[1] is not None and
            (type(bounds[1]) not in (int, float) or not math.isfinite(bounds[1]) or bounds[1] < bounds[0]))):
        raise ValueError("recurrent controls need explicit finite validation bounds")
    if pool is not None and type(pool) is not UltraPagePool:
        raise TypeError("recurrent controls need an explicitly authorized UltraPagePool")


def _value(dtype, value, bounds):
    if dtype == "int16":
        if (type(value) is not int or not -32767 <= value <= 32767
                or value < bounds[0] or (bounds[1] is not None and value > bounds[1])):
            raise ValueError("recurrent eligibility needs a representable signed int16 value")
        return value
    if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("recurrent float32 activity control must be finite")
    try: result = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, struct.error) as error: raise ValueError("recurrent float32 control overflow") from error
    if not math.isfinite(result) or result < bounds[0] or (bounds[1] is not None and result > bounds[1]):
        raise ValueError("recurrent float32 control is outside its declared range")
    return result


class RecurrentControl:
    def __init__(self, dtype, length, bounds, data, pool=None):
        _layout(dtype, length, bounds, pool)
        self.dtype, self.length, self.bounds, self.pool, self._data = dtype, length, bounds, pool, data
        self.width = 2 if dtype == "int16" else 4
        self._closed = False

    @classmethod
    def from_values(cls, dtype, length, values, *, bounds, pool=None):
        _layout(dtype, length, bounds, pool)
        def normalized():
            count = 0
            for value in values:
                if count >= length: raise ValueError("recurrent control has excess values")
                count += 1
                yield _value(dtype, value, bounds)
            if count != length: raise ValueError("recurrent control ends before declared length")
        if pool is None:
            data = array("h" if dtype == "int16" else "f", normalized())
        elif dtype == "int16":
            data = UltraPagedVector.from_values(pool, dtype="int16", length=length,
                values=normalized(), value_range=(-32767, 32767))
        else:
            def raw():
                for value in normalized(): yield from struct.pack("<f", value)
            data = UltraPagedVector.from_values(pool, dtype="uint8", length=length * 4,
                values=raw(), value_range=(0, 255))
        return cls(dtype, length, bounds, data, pool)

    @classmethod
    def zeros(cls, dtype, length, *, bounds, pool=None):
        _layout(dtype, length, bounds, pool)
        _value(dtype, 0, bounds)
        if pool is None:
            return cls.from_values(dtype, length, (0 for _ in range(length)), bounds=bounds)
        data = UltraPagedVector.zeros(pool, dtype="int16" if dtype == "int16" else "uint8",
            length=length if dtype == "int16" else length * 4,
            value_range=(-32767, 32767) if dtype == "int16" else (0, 255))
        return cls(dtype, length, bounds, data, pool)

    def __len__(self): return self.length
    @property
    def nbytes(self): return self.length * self.width

    def __getitem__(self, index):
        if self._closed or type(index) is not int or not 0 <= index < self.length:
            raise ValueError("recurrent control read is closed or outside its geometry")
        if self.pool is None or self.dtype == "int16": return _value(self.dtype, self._data[index], self.bounds)
        raw = bytes(self._data.values(index * 4, 4))
        return _value(self.dtype, struct.unpack("<f", raw)[0], self.bounds)

    def values(self, start, count):
        if (type(start) is not int or type(count) is not int or start < 0 or count < 0
                or count > _MAX_READ or start + count > self.length):
            raise ValueError("recurrent control read must be a bounded declared range")
        return tuple(self[index] for index in range(start, start + count))

    def candidate(self, *, dirty_page_limit=2):
        if self._closed: raise RuntimeError("recurrent control is closed")
        data = (array(self._data.typecode, self._data) if self.pool is None else
                self._data.candidate(dirty_page_limit=dirty_page_limit))
        return RecurrentControlCandidate(self, data)

    def snapshot(self):
        if self._closed: raise RuntimeError("recurrent control is closed")
        if self.pool is None:
            data = self._data
            if sys.byteorder != "little":
                data = array(data.typecode, data); data.byteswap()
            state, mode = data.tobytes(), "resident"
        else: state, mode = self._data.snapshot(), "paged"
        return {"format": FORMAT, "version": VERSION, "dtype": self.dtype, "length": self.length,
            "endianness": "little", "bounds": self.bounds, "mode": mode, "state": state}

    @classmethod
    def from_snapshot(cls, value, *, dtype, length, bounds, pool=None, _restore_source=None):
        _layout(dtype, length, bounds, pool)
        if (type(value) is not dict or set(value) != {"format", "version", "dtype", "length", "endianness", "bounds", "mode", "state"}
                or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != VERSION
                or value["dtype"] != dtype or type(value["length"]) is not int or value["length"] != length
                or value["endianness"] != "little" or type(value["bounds"]) not in (tuple, list)
                or tuple(value["bounds"]) != bounds):
            raise ValueError("recurrent control snapshot owner, range, dtype or geometry differs")
        if value["mode"] == "resident" and pool is None:
            raw = value["state"]
            width = 2 if dtype == "int16" else 4
            if type(raw) is not bytes or len(raw) != width * length:
                raise ValueError("recurrent resident control byte inventory is incomplete")
            code = "<h" if dtype == "int16" else "<f"
            return cls.from_values(dtype, length, (item[0] for item in struct.iter_unpack(code, raw)), bounds=bounds)
        if value["mode"] != "paged" or type(pool) is not UltraPagePool:
            raise ValueError("recurrent control storage mode cannot change implicitly")
        data = UltraPagedVector.from_snapshot(pool, value["state"],
            dtype="int16" if dtype == "int16" else "uint8",
            value_range=(-32767, 32767) if dtype == "int16" else (0, 255), _restore_source=_restore_source)
        result = cls(dtype, length, bounds, data, pool)
        try:
            if len(data) != length * (1 if dtype == "int16" else 4):
                raise ValueError("recurrent control backing has another logical length")
            for start in range(0, length, _MAX_READ): result.values(start, min(_MAX_READ, length - start))
        except BaseException:
            result.close(); raise
        return result

    def close(self):
        if self._closed: return
        if self.pool is not None: self._data.close()
        self._closed = True


class RecurrentControlCandidate:
    def __init__(self, source, data):
        self.source, self.data, self._closed = source, data, False
        self._retired = []

    def __getitem__(self, index):
        if self._closed or type(index) is not int or not 0 <= index < len(self.source):
            raise ValueError("recurrent control candidate read is invalid")
        if self.source.pool is None or self.source.dtype == "int16": return self.data[index]
        return struct.unpack("<f", bytes(self.data.values(index * 4, 4)))[0]

    def __setitem__(self, index, value):
        if self._closed or type(index) is not int or not 0 <= index < len(self.source):
            raise ValueError("recurrent control candidate write is invalid")
        value = _value(self.source.dtype, value, self.source.bounds)
        if self.source.pool is None or self.source.dtype == "int16": self.data[index] = value
        else:
            for offset, byte in enumerate(struct.pack("<f", value)):
                self.data[index * 4 + offset] = byte

    def commit(self):
        if self._closed: raise RuntimeError("recurrent control candidate is closed")
        try: data = self.data if self.source.pool is None else self.data.commit()
        except BaseException as error:
            result = getattr(error, "result_owner", None)
            if type(result) is UltraPagedVector:
                # Storage can commit before its private candidate retires. It
                # is not yet neural publication; retain that reader for retry.
                self._retired.append(result)
            raise
        result = RecurrentControl(self.source.dtype, len(self.source), self.source.bounds, data, self.source.pool)
        self._closed = True
        return result

    def close(self):
        if self.source.pool is not None: self.data.discard()
        while self._retired:
            self._retired[0].close()
            self._retired.pop(0)
        self._closed = True
