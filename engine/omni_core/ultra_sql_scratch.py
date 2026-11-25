"""Owned Ultra-only SQLite execution files and reader/resource lifetimes.

Scratch is never recovery or learned authority. Native callers opt in through
the existing memory cache's typed factory. Named files receive real native
spill leases; no global SQLite setting/environment variable is changed.
Query owners must avoid unbounded SQLite TEMP operations before advertising
complete RCC coverage. The default native16 constructors remain independent.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from pathlib import Path
import os
import sqlite3
import stat
import threading
import uuid


_NAMES = ("scratch.sqlite3", "scratch.sqlite3-journal", "scratch.sqlite3-wal", "scratch.sqlite3-shm")


def _identity(path, *, directory=False):
    info = Path(path).lstat()
    if (not stat.S_ISDIR(info.st_mode) if directory else not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
        raise ValueError("Ultra scratch backing is not its exact regular owned file/directory")
    return info.st_dev, info.st_ino


class UltraScratchCleanupError(RuntimeError):
    def __init__(self, owner, *, committed=False, cause=None):
        self.retirement_owner, self.committed = owner, committed
        self.pending_retirements = len(owner._retired) + len(owner._pending)
        self.operation_error = cause
        super().__init__("Ultra execution scratch retains owned accounting/cleanup")


class _Action:
    def __init__(self, value, method="release"): self.value, self.method = value, method
    def release(self): getattr(self.value, self.method)()


class _SourceCancellation:
    """One live source fence shared by scorer, SQLite and reserve checks."""
    def __init__(self, source, callback):
        if not callable(callback): raise TypeError("Ultra cancellation must be callable")
        self.source, self.callback = source, callback
    def __call__(self):
        with self.source._lock:
            if self.source._admitting: raise RuntimeError("Ultra cancellation cannot reenter source admission")
            self.source._admitting = True
            try: return bool(self.callback())
            finally: self.source._admitting = False


def _sql_error(owner, cause):
    if owner is not None and owner._progress_error is not None:
        error, owner._progress_error = owner._progress_error, None
        raise error from cause
    if owner is not None and owner._constructing:
        owner._retiring = True
        raise UltraScratchCleanupError(owner, cause=cause) from cause
    raise cause


class _Cursor(sqlite3.Cursor):
    def _run(self, function, *args):
        owner = getattr(self.connection, "_ultra_owner", None)
        if owner is not None: owner._assert_quiet()
        try: return function(*args)
        except StopIteration: raise
        except BaseException as cause: _sql_error(owner, cause)
    def execute(self, statement, parameters=()): return self._run(super().execute, statement, parameters)
    def executemany(self, statement, parameters): return self._run(super().executemany, statement, parameters)
    def executescript(self, script): return self._run(super().executescript, script)
    def fetchone(self): return self._run(super().fetchone)
    def fetchmany(self, size=None):
        return self._run(super().fetchmany) if size is None else self._run(super().fetchmany, size)
    def fetchall(self): return self._run(super().fetchall)
    def __next__(self): return self._run(super().__next__)


class _Connection(sqlite3.Connection):
    def cursor(self, factory=_Cursor): return super().cursor(factory)
    def commit(self):
        owner = getattr(self, "_ultra_owner", None)
        return super().commit() if owner is None else owner.commit()
    def execute(self, statement, parameters=()): return self.cursor().execute(statement, parameters)
    def executemany(self, statement, parameters): return self.cursor().executemany(statement, parameters)
    def executescript(self, script): return self.cursor().executescript(script)


class UltraScratchPin:
    def __init__(self, owner, lease): self.owner, self.lease, self.closed = owner, lease, False
    def release(self):
        with self.owner._lock:
            if self.closed: return
            self.owner._assert_quiet()
            self.owner._closing_pins[id(self)] = self
            try: self._release_identity()
            except BaseException as cause: raise UltraScratchCleanupError(self.owner, cause=cause) from cause
        if self.owner._retiring: self.owner.close()
    def _release_identity(self):
        if not self.closed:
            self.owner._call(self.lease.release)
            self.closed = True; self.owner._pins -= 1
        self.owner._closing_pins.pop(id(self), None)
    close = release


class UltraSqlScratch:
    """An exact private file set, finite pending admissions, and independent pins."""
    def __init__(self, cache, kind, *, cancelled=None):
        if kind not in ("recall-graph", "recurrent-frontier", "idle-query"):
            raise ValueError("Ultra scratch kind is not an approved execution owner")
        self.cache, self.kind, self.resources = cache, kind, cache.resources
        self.reserve_spill, self.cancelled = cache.reserve_spill, cancelled
        self._lock, self._busy, self._callback_active = threading.RLock(), False, False
        self._closed, self._retiring, self._constructing = False, False, True
        self._pins, self._writes, self._accounting_failed = 0, 0, False
        self._retired, self._pending, self._roots, self._files = deque(), deque(), {}, {}
        self._dependencies, self._metadata, self.connection = deque(), None, None
        self._closing_pins = {}
        self.identifier = uuid.uuid4().hex
        cache._assert_scratch_allowed()
        self.directory = cache.recall_directory / ("ultra-scratch-" + self.identifier)
        self.directory.mkdir(mode=0o700, exist_ok=False)
        self._directory_identity = _identity(self.directory, directory=True)
        self.path = self.directory / _NAMES[0]
        self._directory_removed = False
        self._progress_error = None
        cache._register_scratch(self)
        try:
            self._metadata = self._call(self.resources.acquire, 384 * 1024, "Ultra " + kind + " SQLite execution owner")
            self.admit_write(256 * 1024, "Ultra scratch initial file creation")
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600); os.close(descriptor)
            self._files[_NAMES[0]] = _identity(self.path)
            self.connection = sqlite3.connect(self.path, factory=_Connection, uri=True)
            self.connection._ultra_owner = self
            self.connection.execute("PRAGMA journal_mode=OFF")
            self.connection.execute("PRAGMA synchronous=OFF")
            self.connection.execute("PRAGMA cache_size=-256")
            self.connection.execute("PRAGMA mmap_size=0")
            # Only opt-in query owners whose explicit tables/indexes avoid
            # unbounded TEMP sorting use this connection. Remaining query
            # coverage is stated separately by those concrete owners.
            self.connection.execute("PRAGMA temp_store=MEMORY")
            self.set_cancelled(cancelled)
        except BaseException as cause:
            self._retiring = True
            try: self.close()
            except BaseException as cleanup: raise UltraScratchCleanupError(self, cause=cleanup) from cause
            raise

    def _call(self, function, *args, **kwargs):
        if self._callback_active: raise RuntimeError("Ultra scratch admission cannot recursively reenter")
        self._callback_active = True
        try: return function(*args, **kwargs)
        finally: self._callback_active = False

    def _source(self): return getattr(getattr(self.cache, "attention", None), "source", None)

    def _assert_quiet(self):
        source = self._source()
        if (self._closed or self._busy or self._callback_active or self.cache._admitting
                or source is not None and source._admitting):
            raise RuntimeError("Ultra scratch cannot reenter source/owned admission")

    def _open(self, *, reader_pin=None):
        reading = type(reader_pin) is UltraScratchPin and reader_pin.owner is self and not reader_pin.closed
        self._assert_quiet()
        if self._retiring and not reading or self._accounting_failed:
            raise RuntimeError("Ultra scratch is closed/reentered or awaits accounting")
        if not reading and self._cancelled(): raise InterruptedError("Ultra execution scratch cancelled")

    def _cancelled(self):
        if self.cancelled is None: return False
        source = self._source()
        if type(self.cancelled) is _SourceCancellation:
            if self.cancelled.source is not source: raise ValueError("Ultra cancellation belongs to a foreign source")
            return bool(self._call(self.cancelled))
        if source is not None and source._admitting: raise RuntimeError("Ultra cancellation cannot reenter source admission")
        if source is not None: source._admitting = True
        try: return bool(self._call(self.cancelled))
        finally:
            if source is not None: source._admitting = False

    def _progress(self):
        try:
            if self._cancelled():
                self._progress_error = InterruptedError("Ultra execution scratch cancelled during SQL")
                return 1
        except BaseException as error:
            self._progress_error = error; return 1
        return 0

    def set_cancelled(self, cancelled):
        if cancelled is not None and not callable(cancelled): raise TypeError("Ultra scratch cancellation must be callable")
        with self._lock:
            self._assert_quiet()
            self.cancelled = cancelled
            self._progress_error = None
            if self.connection is not None:
                self.connection.set_progress_handler(self._progress if cancelled is not None else None, 4096)

    def _record_files(self):
        if _identity(self.directory, directory=True) != self._directory_identity:
            raise ValueError("Ultra scratch owned directory was replaced")
        for path in self.directory.iterdir():
            if path.name not in _NAMES: raise ValueError("unknown entry in the exact Ultra scratch directory")
            identity = _identity(path)
            if path.name in self._files and identity != self._files[path.name]: raise ValueError("Ultra scratch backing file was replaced")
            self._files[path.name] = identity

    def admit_write(self, estimated_bytes, purpose):
        if type(estimated_bytes) is not int or estimated_bytes < 0: raise ValueError("Ultra scratch write estimate invalid")
        with self._lock:
            self._open()
            # Private execution tables may commit bounded build windows;
            # failed/rebuilt derived indexes are never recovery authority.
            if self._writes >= 64 and self.connection is not None: self.commit()
            if self.reserve_spill is not None:
                for name in _NAMES:
                    size = max(65536, estimated_bytes * (2 if name.endswith("-journal") else 1))
                    lease = self._call(self.reserve_spill, size, purpose + ":" + name)
                    try: self._call(lease.bind_path, self.directory / name)
                    except BaseException:
                        self._retired.append(_Action(lease)); raise
                    self._pending.append((name, lease))
            self._writes += 1

    def _commit_files(self):
        self._record_files()
        while self._pending:
            name, lease = self._pending[0]
            path = self.directory / name
            if path.exists():
                keep = name not in self._roots
                self._call(lease.commit, path=path, retain_open_backing=keep)
                if keep: self._roots[name] = lease
            else: self._call(lease.release)
            self._pending.popleft()
        self._writes, self._accounting_failed = 0, False

    def commit(self):
        with self._lock:
            self._open()
            if self._busy: raise RuntimeError("Ultra scratch commit cannot recursively reenter")
            self._busy = True
            try:
                try: sqlite3.Connection.commit(self.connection)
                except BaseException as cause: _sql_error(self, cause)
                try: self._commit_files()
                except BaseException as cause:
                    self._accounting_failed = True
                    raise UltraScratchCleanupError(self, cause=cause) from cause
            finally: self._busy = False

    def finish_initialization(self):
        self.commit(); self._constructing = False

    @contextmanager
    def temporary(self, byte_count, purpose, *, reader_pin=None):
        with self._lock:
            self._open(reader_pin=reader_pin)
            lease = self._call(self.resources.acquire, byte_count, purpose)
        try: yield
        finally:
            try: self._call(lease.release)
            except BaseException as cause:
                self._retired.append(_Action(lease)); raise UltraScratchCleanupError(self, cause=cause) from cause

    def pin(self):
        with self._lock:
            self._open()
            lease = self._call(self.resources.acquire, 512, "Ultra execution scratch reader pin")
            try: pin = UltraScratchPin(self, lease); self._pins += 1; return pin
            except BaseException:
                self._retired.append(_Action(lease)); raise

    def hold_dependency(self, pin):
        if type(pin) is not UltraScratchPin: raise TypeError("Ultra scratch dependencies must be exact reader pins")
        with self._lock:
            self._open()
            self._dependencies.append(_Action(pin))

    def _cleanup(self):
        while self._closing_pins:
            pin = next(iter(self._closing_pins.values()))
            try: pin._release_identity()
            except BaseException as cause: raise UltraScratchCleanupError(self, cause=cause) from cause
        while self._retired:
            try: self._retired[0].release()
            except BaseException as cause: raise UltraScratchCleanupError(self, cause=cause) from cause
            self._retired.popleft()

    def retry_cleanup(self):
        with self._lock:
            if self._closed: return
            self._assert_quiet()
            if self._retiring: return self.close()
            if self._accounting_failed: self._commit_files()
            self._cleanup()

    def close(self):
        with self._lock:
            if self._closed: return True
            self._assert_quiet()
            self._retiring = True
            self._busy = True
            try:
                self._cleanup()
                if self._pins: return False
                if not self._directory_removed: self._record_files()
                if self.connection is not None:
                    sqlite3.Connection.close(self.connection); self.connection = None
                while self._dependencies:
                    try: self._dependencies[0].release()
                    except BaseException as cause: raise UltraScratchCleanupError(self, cause=cause) from cause
                    self._dependencies.popleft()
                if not self._directory_removed:
                    entries = list(self.directory.iterdir())
                    for path in entries:
                        if path.name not in self._files or _identity(path) != self._files[path.name]:
                            raise ValueError("Ultra scratch cleanup found an unowned/replaced file")
                    for path in entries: path.unlink()
                for name, lease in tuple(self._roots.items()):
                    self._retired.append(_Action(lease, "backing_closed")); del self._roots[name]
                while self._pending:
                    _name, lease = self._pending.popleft(); self._retired.append(_Action(lease))
                if self._metadata is not None: self._retired.append(_Action(self._metadata)); self._metadata = None
                self._cleanup()
                if not self._directory_removed: self.directory.rmdir(); self._directory_removed = True
                self._closed = True
            finally: self._busy = False
        self.cache._scratch_closed(self)
        return True
    cleanup = close

    def inventory(self):
        return dict(kind=self.kind, ownerId=self.cache.owner_id, readerPins=self._pins,
            pendingAdmissions=len(self._pending), pendingRetirements=len(self._retired),
            nativeDiskHooksProvided=callable(self.reserve_spill), recoveryAuthority=False,
            namedFileAccounting=True, processRssMeasured=False)

