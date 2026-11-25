"""Explicit Ultra26 SQLite working rows, never native16 auto-migration.

This is the same substrate vector owner API and transaction machinery, not a
second memory. One canonical Ultra row per ID and the deterministic adaptation
counter are stored together. Committed Ultra substrate generations remain the
recovery authority; SQLite is a checked/rebuildable working cache.
"""
from __future__ import annotations

from . import ultra_vsa_row as codec
from .ultra_vsa_vectors import UltraPackedTernaryVectors
from .paged_packed_vectors import PagedPackedVectors


FORMAT = "omni-ultra-paged-vsa-vectors"
_KEYS = ("ultra_vector_payload_bytes", "ultra_vector_rows", "ultra_vector_repeated_contacts",
    "ultra_vector_sign_bytes", "ultra_vector_strength_bytes", "ultra_vector_resistance_bytes", "ultra_vector_endpoint_bytes")


def _stats(payload, dimensions):
    matrix = codec.row_matrix(payload, dimensions)
    inventory = matrix.accounting()
    return (len(payload), 1, len(matrix.parallel), inventory["packedSignBytes"],
        inventory["packedStrengthBytes"], inventory["packedResistanceBytes"], inventory["parallelEndpointBytes"])


def _counts(connection):
    values = dict(connection.execute("SELECT key,value FROM paged_vector_meta WHERE key IN (%s)" % ",".join("?" for _ in _KEYS), _KEYS))
    if set(values) != set(_KEYS) or any(type(value) is not str or not value.isdecimal() or str(int(value)) != value for value in values.values()):
        raise ValueError("Ultra vector transaction counters are incomplete/invalid")
    return tuple(int(values[name]) for name in _KEYS)


def _ensure_counts(connection, dimensions, reserve=None):
    expected = {}
    for event in ("INSERT", "DELETE", "UPDATE"):
        statements = []
        for index, key in enumerate(_KEYS):
            delta = ("+ultra_vector_stat(NEW.packed,%d)" % index if event in ("INSERT", "UPDATE") else "")
            delta += ("-ultra_vector_stat(OLD.packed,%d)" % index if event in ("DELETE", "UPDATE") else "")
            statements.append("UPDATE paged_vector_meta SET value=CAST(value AS INTEGER)%s WHERE key='%s';" % (delta, key))
        name = "ultra_vector_count_" + event.lower()
        expected[name] = "CREATE TRIGGER %s AFTER %s%s ON paged_vector_rows BEGIN %s END" % (
            name, event, " OF packed" if event == "UPDATE" else "", " ".join(statements))
    present = dict(connection.execute("SELECT key,value FROM paged_vector_meta WHERE key IN (%s)" % ",".join("?" for _ in _KEYS), _KEYS))
    if not present:
        # Only a genuinely fresh empty Ultra schema can initialize counters.
        # Reconstructing missing counters on an existing store could conceal
        # corruption or cross-profile metadata, so it is deliberately refused.
        if connection.execute("SELECT 1 FROM paged_vector_rows LIMIT 1").fetchone() is not None:
            raise ValueError("Ultra vector counters missing from a nonempty store")
        if reserve is not None: reserve(65536, "Ultra vector exact counter schema")
        connection.executemany("INSERT INTO paged_vector_meta VALUES(?,?)", ((name, "0") for name in _KEYS))
        for statement in expected.values(): connection.execute(statement)
    elif set(present) != set(_KEYS): raise ValueError("Ultra vector counters are incomplete")
    for name, statement in expected.items():
        actual = connection.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?", (name,)).fetchone()
        if actual is None or actual[0] != statement: raise ValueError("Ultra vector exact counter trigger missing/altered")
    _counts(connection)


class UltraPagedVsaVectors(PagedPackedVectors):
    strength_levels = 26
    payload_format = codec.FORMAT
    _format, _format_version = FORMAT, 1
    _resident_type = UltraPackedTernaryVectors
    _ensure_counts = staticmethod(_ensure_counts)
    _counts = staticmethod(lambda connection: _counts(connection)[:3])
    _validate_payload = staticmethod(codec.row_matrix)
    _weighted_levels = staticmethod(codec.weighted_levels)
    _weighted_activity = staticmethod(codec.activity)
    _adapt_payload = staticmethod(codec.adapt_payload)
    _initial_payload = staticmethod(codec.initial_payload)
    _accepts_legacy_signs = False
    iter_weighted_levels = staticmethod(codec.iter_weighted_levels)

    @staticmethod
    def _canonical_payload(packed, dimensions):
        codec.row_matrix(packed, dimensions)
        return packed

    @staticmethod
    def _payload_signs(packed, dimensions): return codec.row_matrix(packed, dimensions).signs

    def _connect(self):
        connection = super()._connect()
        def stat(payload, index):
            if type(index) is not int or not 0 <= index < len(_KEYS): raise ValueError("Ultra counter field invalid")
            return _stats(payload, self.dimensions)[index]
        connection.create_function("ultra_vector_stat", 2, stat, deterministic=True)
        return connection

    def connection_state(self, key):
        raise ValueError("Ultra strength5/resistance4 streams are not native16 state bytes")
    def parallel_records(self, key):
        raise ValueError("Ultra independent uint64 contacts require matrix() or row_payload()")
    def matrix(self, key): return codec.row_matrix(self.row_payload(key), self.dimensions)

    def parameter_accounting(self):
        with self._transaction() as connection: payload, rows, repeated, signs, strengths, resistance, endpoints = _counts(connection)
        learned = signs + strengths + resistance
        structural = rows * (8 + codec.HEADER_BYTES) + endpoints
        if learned + structural != payload + rows * 8:
            raise ValueError("Ultra vector exact-byte counters do not close")
        return dict(rows=rows, baseContacts=rows * self.dimensions, repeatedContacts=repeated,
            logicalParameters=rows * self.dimensions + repeated, learnedBytes=learned, structuralBytes=structural,
            connectionStateBytes=strengths + resistance, rowEnvelopeBytes=rows * codec.HEADER_BYTES,
            allocatedStateBytes=payload + rows * 8, packedSignBytes=signs, packedStrengthBytes=strengths,
            packedResistanceBytes=resistance, strengthLevels=26, strengthBits=5, resistanceBits=4)

    def status(self):
        # Preserve the operational fields in the existing UI/API, replacing
        # only values that depend on this explicit encoding profile.
        result = super().status()
        inventory = self.parameter_accounting()
        result.update(strengthLevels=26, strengthBits=5, resistanceBits=4,
            logicalPackedBytes=inventory["allocatedStateBytes"], connectionStateBytes=inventory["connectionStateBytes"],
            packedSignBytes=inventory["packedSignBytes"], packedStrengthBytes=inventory["packedStrengthBytes"],
            packedResistanceBytes=inventory["packedResistanceBytes"])
        return result
