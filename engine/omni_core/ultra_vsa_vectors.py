"""Explicit Ultra VSA rows; the existing native16 mapping stays unchanged.

Each live ID owns one actual packed UltraConnectionMatrix and one resumable
integer adaptation counter. Assembly views address these same rows. Decoded
float activity is temporary, never a second learned weight authority. Exports
are bounded shards with a distinct format; native16 state is not migrated or
silently interpreted as Ultra.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
import hashlib
import json
import struct
import threading

import torch

from .packed_vsa_vectors import (PackedTernaryVectors, MAX_DECODE_ROWS, _MAX_UPDATES,
    _valid_dimension, _valid_seed, _valid_deadband, _valid_identifier,
    _pack_exact_row, _decode_exact_row, quantize_vsa_vector)
from .ultra_connections import UltraConnectionMatrix
from .ultra_temporal import ResourceHooks
from . import ultra_vsa_row as codec


FORMAT = "omni-ultra-packed-vsa-vectors"
FORMAT_VERSION = 1
MAX_EXPORT_ROWS = 4096
_TENSORS = ("payload_offsets_le", "payload_bytes", "update_counters_le")


class UltraVectorCleanupError(RuntimeError):
    def __init__(self, owner, *, committed):
        self.retirement_owner, self.committed = owner, committed
        self.pending_retirements = len(owner._retired)
        super().__init__(f"Ultra vector cleanup retains {self.pending_retirements} reservations; committed={committed}")


class UltraPackedTernaryVectors(PackedTernaryVectors):
    """Actual Ultra row authority with admitted, failure-atomic replacements."""
    strength_levels = 26
    payload_format = codec.FORMAT
    iter_weighted_levels = staticmethod(codec.iter_weighted_levels)

    def __init__(self, dimensions, *, seed=0, zero_deadband=0.25, initial=None, resources=None):
        self.dimensions, self.seed = _valid_dimension(dimensions), _valid_seed(seed)
        self.zero_deadband = _valid_deadband(zero_deadband)
        self.row_bytes = (self.dimensions + 3) // 4
        self.resources = resources or ResourceHooks()
        self._entries, self._retired = {}, deque()
        self._lock, self._busy, self._closed = threading.RLock(), False, False
        self._revision, self.source_format_version = 0, FORMAT_VERSION
        if initial is not None:
            try: self.update(initial)
            except BaseException:
                self.close()
                raise

    @contextmanager
    def _phase(self):
        with self._lock:
            if self._closed or self._busy or self._retired:
                raise RuntimeError("Ultra vectors are closed, reentered, or awaiting cleanup")
            self._busy = True
            try: yield
            finally: self._busy = False

    @contextmanager
    def _temporary(self, size, purpose):
        lease = self.resources.acquire(size, purpose)
        revision = self._revision
        try: yield
        finally:
            self._retired.append(lease)
            self._cleanup(committed=self._revision != revision)

    def _cleanup(self, *, committed):
        while self._retired:
            try: self._retired[0].release()
            except BaseException as cause: raise UltraVectorCleanupError(self, committed=committed) from cause
            self._retired.popleft()

    def retry_cleanup(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot retry an active Ultra vector mutation")
            self._busy = True
            try: self._cleanup(committed=True)
            finally: self._busy = False

    def _replace(self, identifier, matrix, updates):
        if type(matrix) is not UltraConnectionMatrix or matrix.shape != (1, self.dimensions):
            raise ValueError("Ultra vector needs one exact resident Ultra row")
        lease = self.resources.acquire(matrix.packed_authoritative_bytes + 8 + 512 + 4 * len(identifier),
            "Ultra VSA authoritative row and identity")
        try:
            replacement = (matrix, updates, lease)
            prior = self._entries.get(identifier)
            self._entries[identifier] = replacement
            self._revision += 1
        except BaseException:
            self._retired.append(lease)
            self._cleanup(committed=False)
            raise
        if prior is not None: self._retired.append(prior[2])
        self._cleanup(committed=True)

    def __len__(self): return len(self._entries)
    def __iter__(self): return iter(self._entries)
    def __contains__(self, key): return key in self._entries
    @property
    def revision(self): return self._revision
    def current_snapshot(self): return "resident-ultra-vsa:%x:%d:%d" % (id(self), self._revision, len(self))
    def matrix(self, key): return self._entries[key][0]
    def row_payload(self, key): return codec.matrix_payload(self.matrix(key))
    def packed_row(self, key): return self.matrix(key).signs
    def levels(self, key): return _decode_exact_row(self.packed_row(key), self.dimensions)
    def weighted_levels(self, key): return codec.weighted_levels(self.row_payload(key), self.dimensions)
    def __getitem__(self, key): return codec.activity(self.row_payload(key), self.dimensions)
    def update_count(self, key): return self._entries[key][1]
    def connection_state(self, key):
        raise ValueError("Ultra strength5/resistance4 are separate streams; use matrix() or row_payload()")
    def parallel_records(self, key):
        raise ValueError("Ultra parallel contacts retain uint64 identities; use matrix().parallel")
    def set_connection_state(self, *args, **kwargs):
        raise ValueError("native16 connection-state bytes cannot update an Ultra vector")

    @property
    def storage_bytes(self): return self.parameter_accounting()["allocatedStateBytes"]
    def parameter_accounting(self):
        totals = dict(rows=len(self), baseContacts=len(self) * self.dimensions, repeatedContacts=0,
            logicalParameters=0, learnedBytes=0, structuralBytes=len(self) * 8,
            connectionStateBytes=0, rowEnvelopeBytes=len(self) * codec.HEADER_BYTES,
            allocatedStateBytes=len(self) * 8, packedSignBytes=0, packedStrengthBytes=0, packedResistanceBytes=0,
            strengthLevels=26, strengthBits=5, resistanceBits=4)
        for matrix, _updates, _lease in self._entries.values():
            part = matrix.accounting()
            for key in ("packedSignBytes", "packedStrengthBytes", "packedResistanceBytes"):
                totals[key] += part[key]
            totals["repeatedContacts"] += len(matrix.parallel)
            totals["structuralBytes"] += part["parallelEndpointBytes"] + codec.HEADER_BYTES
            totals["allocatedStateBytes"] += matrix.packed_authoritative_bytes + codec.HEADER_BYTES
        totals["logicalParameters"] = totals["baseContacts"] + totals["repeatedContacts"]
        totals["learnedBytes"] = sum(totals[key] for key in ("packedSignBytes", "packedStrengthBytes", "packedResistanceBytes"))
        totals["connectionStateBytes"] = totals["packedStrengthBytes"] + totals["packedResistanceBytes"]
        return totals

    def __setitem__(self, key, value):
        identifier = _valid_identifier(key)
        with self._phase(), self._temporary(8192 + self.dimensions * 128, "Ultra VSA quantization scratch"):
            signs = _pack_exact_row(quantize_vsa_vector(value, self.dimensions, zero_deadband=self.zero_deadband), self.dimensions)
            matrix = codec.row_matrix(codec.initial_payload(signs, self.dimensions), self.dimensions)
            self._replace(identifier, matrix, 0)

    def set_matrix(self, key, matrix, *, updates=0):
        identifier = _valid_identifier(key)
        if type(updates) is not int or not 0 <= updates <= _MAX_UPDATES: raise ValueError("Ultra vector counter is invalid")
        with self._phase(): self._replace(identifier, matrix, updates)

    def append_row_payload(self, key, payload, updates=0):
        identifier = _valid_identifier(key)
        if identifier in self._entries or type(updates) is not int or not 0 <= updates <= _MAX_UPDATES:
            raise ValueError("Ultra vector append identity/counter is invalid")
        if type(payload) is not bytes: raise ValueError("Ultra row payload must be bytes")
        with self._phase(), self._temporary(8192 + len(payload) * 8, "Ultra VSA row decode scratch"):
            self._replace(identifier, codec.row_matrix(payload, self.dimensions), updates)

    def __delitem__(self, key):
        with self._phase():
            prior = self._entries.pop(key)
            self._revision += 1
            self._retired.append(prior[2]); self._cleanup(committed=True)

    def clear(self):
        with self._phase():
            prior, self._entries = self._entries, {}
            if prior: self._revision += 1
            self._retired.extend(value[2] for value in prior.values())
            self._cleanup(committed=True)

    def close(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot close an active Ultra vector mutation")
            self._busy = True
            try:
                self._closed = True
                prior, self._entries = self._entries, {}
                self._retired.extend(value[2] for value in prior.values())
                self._cleanup(committed=True)
            finally: self._busy = False

    def adapt(self, key, target, rate):
        with self._phase():
            payload, counter = self.row_payload(key), self.update_count(key)
            if counter >= _MAX_UPDATES: raise OverflowError("Ultra vector counter is exhausted")
            with self._temporary(8192 + len(payload) * 128 + self.dimensions * 512, "Ultra VSA adaptation scratch"):
                result, attempted = codec.adapt_payload(payload, target, rate, self.dimensions,
                    seed=self.seed, identifier=key, updates=counter, zero_deadband=self.zero_deadband)
                if attempted: self._replace(key, codec.row_matrix(result, self.dimensions), counter + 1)
                return self[key]

    def update_packed(self, other):
        if type(other) is not type(self) or (other.dimensions, other.seed, other.zero_deadband) != (self.dimensions, self.seed, self.zero_deadband):
            raise ValueError("Ultra vector stores have incompatible profiles")
        if any(identifier in self for identifier in other): raise ValueError("Ultra vector shards duplicate an ID")
        # Shard publication is owned by its enclosing restore transaction.
        for identifier in other: self.append_row_payload(identifier, other.row_payload(identifier), other.update_count(identifier))

    @staticmethod
    def tensor_names(metadata, *, prefix=""):
        if not isinstance(metadata, Mapping) or metadata.get("format") != FORMAT or type(metadata.get("formatVersion")) is not int or metadata["formatVersion"] != FORMAT_VERSION:
            raise ValueError("Ultra vector format is incompatible")
        return {prefix + key for key in _TENSORS}

    def export_state(self, *, prefix="", keys=None):
        if not isinstance(prefix, str): raise ValueError("Ultra tensor prefix is invalid")
        if keys is not None and (isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence)):
            raise ValueError("Ultra export keys must be an explicit bounded sequence")
        ids = list(self) if keys is None else list(keys)
        if len(ids) > MAX_EXPORT_ROWS or len(set(ids)) != len(ids) or any(identifier not in self for identifier in ids):
            raise ValueError("Ultra vector export exceeds its bounded shard or has invalid IDs")
        payload, offsets, counters = bytearray(), bytearray(struct.pack("<Q", 0)), bytearray()
        for identifier in ids:
            payload.extend(self.row_payload(identifier)); offsets.extend(struct.pack("<Q", len(payload)))
            counters.extend(struct.pack("<Q", self.update_count(identifier)))
        raw = {"payload_offsets_le": offsets, "payload_bytes": payload, "update_counters_le": counters}
        metadata = dict(format=FORMAT, formatVersion=FORMAT_VERSION, dimensions=self.dimensions,
            seed=self.seed, zeroDeadband=self.zero_deadband, rowCount=len(ids), ids=ids,
            idsSha256=hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
            checksums={name: hashlib.sha256(value).hexdigest() for name, value in raw.items()})
        tensors = {prefix + name: torch.frombuffer(value, dtype=torch.uint8) if value else torch.empty(0, dtype=torch.uint8)
            for name, value in raw.items()}
        return metadata, tensors

    @classmethod
    def from_state(cls, metadata, tensors, *, prefix="", resources=None):
        names = cls.tensor_names(metadata, prefix=prefix)
        fields = {"format", "formatVersion", "dimensions", "seed", "zeroDeadband", "rowCount", "ids", "idsSha256", "checksums"}
        if set(metadata) != fields or not isinstance(tensors, Mapping) or set(tensors) != names:
            raise ValueError("Ultra vector state closure differs")
        ids = metadata["ids"]
        if (type(ids) is not list or type(metadata["rowCount"]) is not int or metadata["rowCount"] != len(ids)
                or len(ids) > MAX_EXPORT_ROWS or any(type(value) is not str or not value for value in ids) or len(set(ids)) != len(ids)):
            raise ValueError("Ultra vector shard identities are invalid/unbounded")
        if metadata["idsSha256"] != hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest():
            raise ValueError("Ultra vector ID checksum differs")
        if type(metadata["checksums"]) is not dict or set(metadata["checksums"]) != set(_TENSORS):
            raise ValueError("Ultra vector checksums are incomplete")
        raw = {}
        for name in _TENSORS:
            tensor = tensors[prefix + name]
            if type(tensor) is not torch.Tensor or tensor.dtype != torch.uint8 or tensor.layout != torch.strided or tensor.ndim != 1:
                raise ValueError("Ultra vector tensor must be a flat uint8 stream")
            raw[name] = tensor.detach().cpu().contiguous().numpy().tobytes()
            if hashlib.sha256(raw[name]).hexdigest() != metadata["checksums"][name]: raise ValueError("Ultra vector tensor checksum differs")
        offsets, payload, counters = raw["payload_offsets_le"], raw["payload_bytes"], raw["update_counters_le"]
        if len(offsets) != (len(ids) + 1) * 8 or len(counters) != len(ids) * 8:
            raise ValueError("Ultra vector offsets/counters have invalid lengths")
        boundaries = [value[0] for value in struct.iter_unpack("<Q", offsets)]
        if boundaries[0] != 0 or boundaries[-1] != len(payload) or any(a >= b for a, b in zip(boundaries, boundaries[1:])):
            raise ValueError("Ultra vector payload closure differs")
        result = cls(metadata["dimensions"], seed=metadata["seed"], zero_deadband=metadata["zeroDeadband"], resources=resources)
        try:
            for index, identifier in enumerate(ids):
                result.append_row_payload(identifier, payload[boundaries[index]:boundaries[index + 1]], struct.unpack_from("<Q", counters, index * 8)[0])
            return result
        except BaseException:
            result.close(); raise
