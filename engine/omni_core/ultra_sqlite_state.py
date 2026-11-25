"""Bounded exact replay/working-page streams in an Ultra global checkpoint.

These are the actual existing host stores, not a new memory model. Ordered row
IDs, payloads, sqlite_sequence high-water marks and the working activity clock
are preserved. A typed scoped reader prevents public callback writes while the
snapshot is live. Nothing uses fetchall, decodes a corpus of tensors, or clears
missing working pages as a substitute for recovery.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import sqlite3
import struct
import threading

from .offload import DurableReplayBuffer, PagedWorkingMemory, _DTYPES
from .ultra_state_store import ByteSource, VerifiedBlob


FORMAT = "omni-ultra-host-sqlite-rows"
VERSION = 1
_FENCE = "_ultra_complete_sqlite_boundary"
_U64, _F64 = struct.Struct("<Q"), struct.Struct("<d")
_MAX = (1 << 53) - 1
_TABLES = {
    "replay": (DurableReplayBuffer, "replay",
        ("sequence", "created_at", "sha256", "dtype", "shape_json", "payload"), "idsssb"),
    "working": (PagedWorkingMemory, "working_pages",
        ("sequence", "page_id", "assembly_id", "metadata_json", "sha256", "dtype", "shape_json", "payload", "updated_at"), "issssssbd")}


class UltraSqliteStateError(ValueError): pass


class UltraSqliteCohortCleanupError(RuntimeError):
    def __init__(self, owner, error):
        self.retirement_owner, self.operation_error = owner, error
        super().__init__("Ultra SQL source cohort retains exact retryable cleanup custody")


def _readonly(path):
    if path.is_symlink() or not path.is_file():
        raise UltraSqliteStateError("Ultra host SQLite source must be its exact existing regular file")
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True,
        timeout=0.0, isolation_level=None)
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA cache_size=-256")
    connection.execute("PRAGMA mmap_size=0")
    return connection


def readonly_checkpoint_connection(owner):
    boundary = owner.__dict__.get(_FENCE)
    if type(boundary) is not SqliteSourceBoundary or not boundary.active or boundary.owner is not owner:
        raise UltraSqliteStateError("host SQLite read protection requires its actual live Ultra source owner")
    return _readonly(owner.path)


def _row_parts(row, types):
    if type(row) not in (tuple, list) or len(row) != len(types):
        raise UltraSqliteStateError("Ultra host SQL row differs from its explicit schema")
    for value, kind in zip(row, types):
        if kind == "i":
            if type(value) is not int or not 1 <= value <= _MAX:
                raise UltraSqliteStateError("Ultra SQL identity must be a positive exact sequence")
            yield _U64.pack(value)
        elif kind == "d":
            if type(value) not in (int, float) or not math.isfinite(value):
                raise UltraSqliteStateError("Ultra SQL timestamp is nonfinite")
            yield _F64.pack(value)
        else:
            if (kind == "s" and type(value) is not str) or (kind == "b" and type(value) is not bytes):
                raise UltraSqliteStateError("Ultra SQL value has a different type")
            data = value.encode("utf-8") if kind == "s" else value
            yield _U64.pack(len(data)); yield data


def _verify_tensor_payload(dtype, shape_json, payload, expected):
    if dtype not in _DTYPES or type(shape_json) is not str or type(payload) is not bytes:
        raise UltraSqliteStateError("Ultra stored latent tensor type is invalid")
    try: shape = json.loads(shape_json)
    except (ValueError, TypeError) as error: raise UltraSqliteStateError("Ultra latent tensor shape is invalid") from error
    if type(shape) is not list or len(shape) > 8 or any(type(value) is not int or not 0 <= value <= _MAX for value in shape):
        raise UltraSqliteStateError("Ultra latent tensor geometry is invalid")
    itemsize = {"torch.bool": 1, "torch.uint8": 1, "torch.int8": 1, "torch.int16": 2,
        "torch.int32": 4, "torch.int64": 8, "torch.float16": 2, "torch.bfloat16": 2,
        "torch.float32": 4, "torch.float64": 8}[dtype]
    if math.prod(shape) * itemsize != len(payload):
        raise UltraSqliteStateError("Ultra latent payload length disagrees with its shape")
    digest = hashlib.sha256()
    digest.update(dtype.encode("ascii") + b"\0" + json.dumps(shape).encode("ascii") + b"\0")
    digest.update(payload)
    if digest.hexdigest() != expected: raise UltraSqliteStateError("Ultra latent payload checksum mismatch")


def _verify_row(kind, row):
    if kind == "replay":
        _verify_tensor_payload(row[3], row[4], row[5], row[2])
    else:
        _verify_tensor_payload(row[5], row[6], row[7], row[4])
        try: metadata = json.loads(row[3])
        except (ValueError, TypeError) as error: raise UltraSqliteStateError("Ultra working provenance JSON is invalid") from error
        if type(metadata) is not dict or metadata.get("assemblyId", row[2]) != row[2]:
            raise UltraSqliteStateError("Ultra working provenance differs from its exact assembly identity")


class SqliteSourceBoundary:
    def __init__(self, owner, kind, *, resources, chunk_bytes):
        expected, table, columns, types = _TABLES[kind]
        if type(owner) is not expected:
            raise UltraSqliteStateError("Ultra SQL snapshot requires an exact real host store")
        self.owner, self.kind, self.table, self.columns, self.types = owner, kind, table, columns, types
        self.resources, self.chunk_bytes = resources, chunk_bytes
        self.active, self.thread, self.connection, self.lease = False, threading.get_ident(), None, None
        self.before, self.row_bytes, self.count, self.high_water = None, 0, 0, 0

    def _scan(self, connection, *, emit=False):
        # A primary-key walk does not create a hidden unbounded TEMP sorter.
        columns = ",".join(self.columns)
        cursor = connection.execute("SELECT " + columns + " FROM " + self.table + " ORDER BY sequence")
        previous, count, size, digest = 0, 0, 0, hashlib.sha256()
        for row in cursor:
            if row[0] <= previous: raise UltraSqliteStateError("Ultra SQL sequence order is not strict")
            previous, count = row[0], count + 1
            parts = tuple(_row_parts(row, self.types))
            row_size = sum(map(len, parts))
            if row_size > self.max_row_bytes:
                raise UltraSqliteStateError("Ultra SQL row grew beyond its admitted snapshot window")
            _verify_row(self.kind, row)
            for part in parts:
                size += len(part); digest.update(part)
                if emit:
                    for start in range(0, len(part), self.chunk_bytes): yield part[start:start + self.chunk_bytes]
        result = size, count, previous, digest.hexdigest()
        if emit:
            if result != self.before: raise UltraSqliteStateError("Ultra held SQL snapshot changed while streaming")
        else:
            yield result

    def _signature(self, connection):
        info = tuple((row[1], row[2], row[3], row[5]) for row in connection.execute("PRAGMA table_info(" + self.table + ")"))
        if tuple(row[0] for row in info) != self.columns:
            raise UltraSqliteStateError("Ultra host SQL table has unmapped columns")
        # A late external writer can grow one payload after source capture.
        # Check scalar lengths before SQLite returns any actual BLOB row.
        if self._maximum_row(connection) > self.max_row_bytes:
            raise UltraSqliteStateError("Ultra SQL row grew beyond its admitted snapshot window")
        scan = next(self._scan(connection))
        seq = connection.execute("SELECT seq FROM sqlite_sequence WHERE name=?", (self.table,)).fetchone()
        sequence = 0 if seq is None else seq[0]
        if type(sequence) is not int or not scan[2] <= sequence <= _MAX:
            raise UltraSqliteStateError("Ultra SQL allocation high-water mark is invalid")
        baseline = None
        if self.kind == "working":
            from .working_activity import read_activity_baseline
            baseline = read_activity_baseline(connection)
        return scan, sequence, baseline, info

    def _maximum_row(self, connection):
        lengths = ["COALESCE(length(CAST(" + name + " AS BLOB)),0)" for name, code in zip(self.columns, self.types) if code in "sb"]
        row = connection.execute("SELECT COALESCE(MAX(" + "+".join(lengths) + "),0) FROM " + self.table).fetchone()
        return int(row[0]) + len(self.types) * 16 + 1024

    def _file_source(self):
        result = []
        for index, path in enumerate((self.owner.path, self.owner.path.with_name(self.owner.path.name + "-wal"))):
            if path.is_symlink(): raise UltraSqliteStateError("Ultra host SQL source cannot change to a symlink")
            try: value = path.stat()
            except FileNotFoundError: result.append(None); continue
            # SQLite may create a zero-byte WAL when opening a read-only
            # connection. It contains no committed row/header bytes and is
            # equivalent to absence, not an external source mutation.
            if index == 1 and value.st_size == 0: result.append(None); continue
            result.append((value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns))
        return tuple(result)

    def mark(self):
        """Callback-free read protection before collective RCC admission."""
        if _FENCE in self.owner.__dict__ or self.active or self.thread != threading.get_ident():
            raise RuntimeError("Ultra host SQL snapshot cannot reenter or cross source threads")
        self.owner.__dict__[_FENCE] = self
        self.active = True
        self._initial_files = self._file_source()
        return self

    def admit(self):
        if (not self.active or self.owner.__dict__.get(_FENCE) is not self or self.connection is not None
                or self.lease is not None or self.thread != threading.get_ident()):
            raise UltraSqliteStateError("Ultra SQL admission needs its exact fresh already-marked source boundary")
        # Admit connection/cache before opening SQLite; initial MAX reads
        # return only scalar sizes, not a materialized latent payload.
        self.lease = self.resources.acquire(384 * 1024, "Ultra host SQLite held source and bounded query cache")
        if self._file_source() != self._initial_files:
            raise UltraSqliteStateError("Ultra SQL source changed during its first admission callback")
        self.connection = _readonly(self.owner.path)
        self.connection.execute("BEGIN")
        self.max_row_bytes = self._maximum_row(self.connection)
        self.row_lease = self.resources.acquire(self.max_row_bytes * 4 + self.chunk_bytes * 4,
            "Ultra host SQLite exact maximum row and encoding scratch")
        if self._file_source() != self._initial_files:
            raise UltraSqliteStateError("Ultra SQL source changed during row admission")
        self.before, self.sequence, self.baseline, self.schema = self._signature(self.connection)
        self.row_bytes, self.count, self.high_water = self.before[:3]
        return self

    def enter(self):
        try:
            self.mark()
            return self.admit()
        except BaseException:
            self.close(); raise

    def validate(self):
        if (not self.active or self.thread != threading.get_ident()
                or self.owner.__dict__.get(_FENCE) is not self):
            raise UltraSqliteStateError("Ultra SQL final validation requires its exact live source boundary")
        # A fresh read sees external writers rather than comparing the saved
        # read transaction with itself. No reserve/release callback occurs.
        current = _readonly(self.owner.path)
        try:
            current.execute("BEGIN")
            signature = self._signature(current)
        finally:
            current.close()
        if signature != (self.before, self.sequence, self.baseline, self.schema):
            raise UltraSqliteStateError("Ultra host SQL source changed before global publication")
        return True

    def capture(self):
        self.validate()
        return {"format": FORMAT, "version": VERSION, "kind": self.kind,
            "count": self.count, "highWaterId": self.high_water, "allocationSequence": self.sequence,
            "rowSha256": self.before[3], "maxRowBytes": self.max_row_bytes,
            "activityBaseline": self.baseline,
            "rows": ByteSource(self.row_bytes, lambda: self._scan(self.connection, emit=True))}

    def close(self):
        if self.connection is not None:
            self.connection.close(); self.connection = None
        self.active = False
        try:
            if getattr(self, "row_lease", None) is not None: self.row_lease.release(); self.row_lease = None
            if self.lease is not None: self.lease.release(); self.lease = None
        except BaseException as error:
            error.retirement_owner = self
            raise
        finally:
            if self.owner.__dict__.get(_FENCE) is self: self.owner.__dict__.pop(_FENCE, None)


@contextmanager
def sqlite_source_boundary(owner, kind, *, resources, chunk_bytes=65536):
    boundary = SqliteSourceBoundary(owner, kind, resources=resources, chunk_bytes=chunk_bytes)
    try: yield boundary.enter()
    finally: boundary.close()


class SqliteSourceCohort:
    """All exact stores are marked before any source admission callback."""
    def __init__(self, sources, *, resources, chunk_bytes=65536):
        sources = tuple(sources)
        if len({id(owner) for owner, _kind in sources}) != len(sources):
            raise UltraSqliteStateError("Ultra SQL source cohort repeats a canonical store")
        self.boundaries = tuple(SqliteSourceBoundary(owner, kind, resources=resources, chunk_bytes=chunk_bytes)
            for owner, kind in sources)
        self.started = False

    def enter(self):
        if self.started: raise UltraSqliteStateError("Ultra SQL source cohort cannot reenter")
        self.started = True
        for boundary in self.boundaries: boundary.mark()
        for boundary in self.boundaries: boundary.admit()
        return self.boundaries

    def close(self):
        failure = None
        for boundary in reversed(self.boundaries):
            try: boundary.close()
            except BaseException as error:
                if failure is None: failure = error
        if failure is not None: raise UltraSqliteCohortCleanupError(self, failure) from failure

    release = close


class _Reader:
    def __init__(self, data):
        if type(data) is VerifiedBlob: self.chunks = iter(data.iter_chunks()); self.remaining = data.size
        elif type(data) is bytes: self.chunks = iter((data,)); self.remaining = len(data)
        else: raise UltraSqliteStateError("Ultra SQL rows require a verified immutable byte leaf")
        self.buffer, self.offset = b"", 0

    def read(self, size):
        if type(size) is not int or not 0 <= size <= self.remaining:
            raise UltraSqliteStateError("Ultra SQL row frame is truncated")
        output = bytearray()
        while len(output) < size:
            if self.offset == len(self.buffer):
                try: self.buffer = next(self.chunks)
                except StopIteration: raise UltraSqliteStateError("Ultra SQL row stream ended early")
                self.offset = 0
            count = min(size - len(output), len(self.buffer) - self.offset)
            output.extend(self.buffer[self.offset:self.offset + count]); self.offset += count
        self.remaining -= size
        return bytes(output)


def restored_rows(record):
    expected = {"format", "version", "kind", "count", "highWaterId", "allocationSequence",
        "rowSha256", "maxRowBytes", "activityBaseline", "rows"}
    if (type(record) is not dict or set(record) != expected or record["format"] != FORMAT
            or type(record["version"]) is not int or record["version"] != VERSION
            or record["kind"] not in _TABLES or any(type(record[key]) is not int or not 0 <= record[key] <= _MAX
                for key in ("count", "highWaterId", "allocationSequence", "maxRowBytes"))):
        raise UltraSqliteStateError("Ultra host SQL snapshot has an invalid schema")
    reader, digest, previous = _Reader(record["rows"]), hashlib.sha256(), 0
    for _index in range(record["count"]):
        row, size = [], 0
        for kind in _TABLES[record["kind"]][3]:
            data = reader.read(8); digest.update(data); size += 8
            if kind == "i": value = _U64.unpack(data)[0]
            elif kind == "d": value = _F64.unpack(data)[0]
            else:
                length = _U64.unpack(data)[0]
                if length > record["maxRowBytes"] - size:
                    raise UltraSqliteStateError("Ultra SQL field exceeds its admitted exact row bound")
                data = reader.read(length); digest.update(data); size += length
                value = data.decode("utf-8") if kind == "s" else data
            row.append(value)
        tuple(_row_parts(row, _TABLES[record["kind"]][3]))
        if row[0] <= previous: raise UltraSqliteStateError("Ultra SQL restore sequence order differs")
        previous = row[0]
        _verify_row(record["kind"], row)
        yield tuple(row)
    if (reader.remaining or previous != record["highWaterId"] or record["allocationSequence"] < previous
            or digest.hexdigest() != record["rowSha256"]):
        raise UltraSqliteStateError("Ultra host SQL stream checksum or allocation frontier differs")


def restore_rows(owner, record, *, resources, reserve_spill):
    """Restore actual private host rows only after a full verified first pass.

    The caller owns an unpublished complete-brain load. An immutable global
    generation remains the recovery authority if any destination write fails.
    The SQLite transaction never exposes a partly replaced individual table.
    """
    expected, table, columns, _types = _TABLES.get(record.get("kind"), (None, None, None, None))
    if type(owner) is not expected or _FENCE in owner.__dict__:
        raise UltraSqliteStateError("Ultra SQL restore requires its exact inactive private host store")
    ram = resources.acquire(384 * 1024 + 4 * record["maxRowBytes"], "Ultra host SQLite bounded exact restore row")
    leases = []
    try:
        for _row in restored_rows(record): pass
        size = record["rows"].size if type(record["rows"]) is VerifiedBlob else len(record["rows"])
        for suffix, estimate in (("", size * 2 + 262144), ("-wal", size * 2 + 262144), ("-shm", 65536)):
            lease = reserve_spill(estimate, "Ultra exact host SQL restored backing" + suffix)
            path = owner.path.with_name(owner.path.name + suffix)
            leases.append((lease, path)); lease.bind_path(path)
        with owner._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute("DELETE FROM " + table)
                statement = "INSERT INTO " + table + "(" + ",".join(columns) + ") VALUES(" + ",".join("?" for _ in columns) + ")"
                for row in restored_rows(record): connection.execute(statement, row)
                connection.execute("DELETE FROM sqlite_sequence WHERE name=?", (table,))
                if record["allocationSequence"]:
                    connection.execute("INSERT INTO sqlite_sequence(name,seq) VALUES(?,?)", (table, record["allocationSequence"]))
                if record["kind"] == "working":
                    from .working_activity import BASELINE_FORMAT
                    connection.execute("DROP TABLE IF EXISTS working_activity_clock")
                    baseline = record["activityBaseline"]
                    if baseline is not None:
                        from .working_activity import checked_activity_baseline
                        if baseline != checked_activity_baseline(baseline["activityAt"], baseline["wallAt"]):
                            raise UltraSqliteStateError("Ultra stored working activity baseline is invalid")
                        connection.execute("CREATE TABLE working_activity_clock(singleton INTEGER PRIMARY KEY CHECK(singleton=1),format TEXT NOT NULL,version INTEGER NOT NULL,activity_at REAL NOT NULL,wall_at REAL)")
                        connection.execute("INSERT INTO working_activity_clock VALUES(1,?,1,?,?)",
                            (BASELINE_FORMAT, baseline["activityAt"], baseline["wallAt"]))
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction: connection.execute("ROLLBACK")
                raise
            connection.execute("PRAGMA wal_checkpoint(FULL)")
        for lease, path in leases:
            if path.exists(): lease.commit(path=path)
        for lease, _path in leases: lease.release()
        leases.clear()
        return {"restoredRows": record["count"], "allocationSequence": record["allocationSequence"], "exact": True}
    except BaseException as error:
        # Native file leases remain associated with their backing; release is
        # accounting reconciliation, not permission to erase any DB file.
        error.ultra_sqlite_retirements = tuple(lease for lease, _path in leases)
        raise
    finally:
        ram.release()
