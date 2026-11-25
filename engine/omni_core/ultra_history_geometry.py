"""On-read native geometry over unchanged authoritative SQLite rows.

This is an issued runtime adapter on the exact DurableReplayBuffer and
PagedWorkingMemory objects, not a replacement sequence or rewritten archive.
Each historical width must be explained by one complete injective chronology.
Raw row checksums and source addresses are verified before mapping; current
width is identity. Admission follows the returned native Tensor storage.
"""
from __future__ import annotations

from contextlib import contextmanager
import json

import torch

from .ultra_geometry_journal import canonical_axis_embedding, validate_width


ATTRIBUTE = "_ultra_history_geometry"
_KEY = object()


class UltraHistoryGeometryError(ValueError): pass


def _compose(left, right):
    result = []
    for old, middle, count in left:
        for source, target, length in right:
            start, end = max(middle, source), min(middle + count, source + length)
            if start < end: result.append((old + start - middle, target + start - source, end - start))
    return tuple(sorted(result))


class UltraHistoryGeometry:
    def __init__(self, key, owner, records, resources):
        from .offload import DurableReplayBuffer, PagedWorkingMemory
        if key is not _KEY or type(owner) not in (DurableReplayBuffer, PagedWorkingMemory):
            raise UltraHistoryGeometryError("native historical geometry requires an issued exact SQLite owner")
        records = tuple(records)
        if not records:
            raise UltraHistoryGeometryError("native historical geometry needs its actual width chronology")
        for record in records: validate_width(record)
        if any(left.after[0] != right.before[0] for left, right in zip(records, records[1:])):
            raise UltraHistoryGeometryError("historical native coordinate chronology has a gap")
        self.owner, self.resources, self.records = owner, resources, records
        from .ultra_native_construction import _Resources
        # Metadata still belongs to the actual constructor/domain lifetime.
        # Returned SQL tensors instead outlive its callback stack. Use the
        # exact same original host hooks for their storage promises: a later
        # host status tick may reap them while admitting another allocation,
        # and must not recursively enter the constructor callback wrapper.
        self._read_resources = resources.hooks if type(resources) is _Resources else resources
        self._key, self._lease = key, None
        self.required_bytes = 65536 + len(records) * 4096 + len(records) * sum(
            (len(record.segments) + sum(len(mapping) for mapping in record.parent_segments)) * 256 for record in records)
        self._lease = resources.acquire(self.required_bytes, "Ultra retained typed historical-coordinate journal")
        self.width, self.maps = records[-1].after[0], {}
        for offset, record in enumerate(records):
            before, mapping = record.before[0], record.segments
            for later in records[offset + 1:]: mapping = _compose(mapping, later.segments)
            mapping = canonical_axis_embedding(before, self.width, mapping)
            prior = self.maps.setdefault(before, mapping)
            if prior != mapping:
                raise UltraHistoryGeometryError("one historical width has ambiguous original coordinate provenance")
        # Equal-width repartitions can only retain coordinate identity. A
        # current-width record never receives another lossy/prefix projection.
        identity = ((0, 0, self.width),)
        if self.width in self.maps and self.maps[self.width] != identity:
            raise UltraHistoryGeometryError("current native width has nonidentity historical coordinates")
        self.maps[self.width] = identity

    def _require(self, owner):
        if self._key is not _KEY or self._lease is None or owner is not self.owner or owner.__dict__.get(ATTRIBUTE) is not self:
            raise UltraHistoryGeometryError("historical native mapping belongs to another exact row owner")
        from .ultra_native_construction import _Resources
        if type(self.resources) is _Resources and self.resources.hooks is not self._read_resources:
            raise UltraHistoryGeometryError("historical tensor promises lost their original host resource hooks")

    def release(self):
        if self._lease is not None:
            self._lease.release()
            self._lease = None
            if self.owner.__dict__.get(ATTRIBUTE) is self: self.owner.__dict__.pop(ATTRIBUTE)

    close = release

    @contextmanager
    def read(self, owner, shape_json, byte_count):
        self._require(owner)
        if type(shape_json) is not str or len(shape_json) > 128:
            raise UltraHistoryGeometryError("historical native row lost its bounded exact vector shape")
        try: shape = json.loads(shape_json)
        except (ValueError, TypeError) as error:
            raise UltraHistoryGeometryError("historical native row lost its exact vector shape") from error
        if (type(shape) is not list or len(shape) != 1 or type(shape[0]) is not int
                or shape[0] not in self.maps or type(byte_count) is not int or byte_count < 0):
            raise UltraHistoryGeometryError("historical native row width has no authenticated coordinate provenance")
        # Both the verified original decode and mapped result remain alive
        # here. A real promise owns all returned views until native storage dies.
        from .generation_history import _HistoryPromise
        lease = self._read_resources.acquire(65536 + byte_count * 4 + self.width * 32,
            "Ultra unchanged historical row decode and exact coordinate mapping")
        promise = _HistoryPromise(lease)
        try:
            def mapped(value):
                self._require(owner)
                if type(value) is not torch.Tensor or value.ndim != 1 or value.shape[0] != shape[0] or value.device.type != "cpu":
                    raise UltraHistoryGeometryError("verified native history row differs from its admitted geometry")
                if shape[0] == self.width: result = value
                else:
                    result = torch.zeros(self.width, dtype=value.dtype, device=value.device)
                    for old, new, count in self.maps[shape[0]]: result[new:new + count].copy_(value[old:old + count])
                promise.bind(result)
                return result
            yield mapped
        finally: promise.close()


def issue_history_geometry(owner, records, resources):
    """Internal stage; only the topology transaction publishes the attribute."""
    result = UltraHistoryGeometry.__new__(UltraHistoryGeometry)
    try:
        result.__init__(_KEY, owner, records, resources)
        return result
    except BaseException:
        if getattr(result, "_lease", None) is not None:
            try: result.release()
            except BaseException as error: error.retirement_owner = result; raise
        raise


__all__ = ["UltraHistoryGeometry", "UltraHistoryGeometryError", "ATTRIBUTE", "issue_history_geometry"]
