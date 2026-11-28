"""Actual selected brain.json FILE publication, never neural/effect authority.

The real atomic publishers prepare this custody before replacement. Consumers
may observe it only lexically at that publisher's known-commit callback. JSON,
save return values, a parent dictionary, or a stale receipt cannot issue it.
This module is stdlib-only; it does not import or construct a Brain/model.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import threading
import weakref


_KEY, _ISSUED = object(), weakref.WeakSet()
_ACTIVE = ContextVar("omni_actual_root_metadata_publication", default=None)
_OBSERVERS = ContextVar("omni_actual_root_metadata_observers", default=())
_OBSERVED = ContextVar("omni_observed_old_root_metadata_fact", default=False)
_SAVE_ATTEMPT = ContextVar("omni_actual_root_metadata_save_attempt", default=None)
_PENDING = "_root_metadata_publication_custodies"
_CHUNK = 65536
_ORIGINALS, _CANDIDATES = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_SELECTED, _CLOSED, _OBSERVATIONS = weakref.WeakSet(), weakref.WeakSet(), weakref.WeakSet()
_ATTEMPTS = weakref.WeakSet()
_FATES, _WRITE_ATTEMPTS = weakref.WeakKeyDictionary(), weakref.WeakSet()
_ADMISSIONS = weakref.WeakKeyDictionary()
_SNAPSHOTS = weakref.WeakKeyDictionary()


class RootMetadataPublicationUncertain(RuntimeError):
    def __init__(self, publication, cause=None):
        self.retirement_owner, self.publication, self.operation_error = publication, publication, cause
        self.recoverable = True
        super().__init__("actual Root metadata selection remains unknown; retain the original file/callback custody")


class RootMetadataObserverPending(RuntimeError):
    def __init__(self, publication):
        self.retirement_owner, self.publication = publication, publication
        super().__init__("known selected Root metadata still owns an unacknowledged original observer")


class RootMetadataAdmissionUncertain(RuntimeError):
    def __init__(self, publication):
        self.retirement_owner, self.operation_error = publication, publication.admission_error
        super().__init__("metadata witness retains unresolved pre-return actual RAM admission")


class RootMetadataOldRollbackPending(RuntimeError):
    def __init__(self, publication):
        self.retirement_owner, self.publication = publication, publication
        super().__init__("known-OLD metadata still owns its original unacknowledged convenience-pointer rollback")


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _unsafe(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _engine(path):
    value = Path(path).absolute()
    if ".." in value.parts or value == Path(value.anchor):
        raise ValueError("metadata publication needs an exact engine directory")
    for parent in (*reversed(value.parents), value):
        info = parent.lstat()
        if _unsafe(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("metadata publication cannot follow an engine directory link")
    return value


def _bound(value, parents=None):
    """Pre-admit original candidate encoding; no file JSON is reparsed."""
    if parents is None: parents = set()
    kind = type(value)
    if kind is str: return 128 + len(value) * 8
    if value is None or kind is bool or kind is int: return 128
    if kind is float:
        if not math.isfinite(value): raise ValueError("metadata contains a nonfinite number")
        return 128
    if kind not in (dict, list, tuple) or id(value) in parents:
        raise ValueError("metadata publication requires explicit noncyclic JSON data")
    parents.add(id(value))
    try:
        if kind is dict:
            if any(type(key) is not str for key in value): raise ValueError("metadata keys must be literal strings")
            return 256 + sum(128 + _bound(key, parents) + _bound(item, parents) for key, item in value.items())
        return 128 + sum(64 + _bound(item, parents) for item in value)
    finally: parents.remove(id(value))


def _canonical_digest(value):
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest, count = hashlib.sha256(), 0
    for text in encoder.iterencode(value):
        for offset in range(0, len(text), 16384):
            raw = text[offset:offset + 16384].encode("utf-8")
            count += len(raw); digest.update(raw)
    return count, digest.hexdigest()


def _json_snapshot(value):
    """De-alias JSON CONTAINERS only, never a model/tensor/neural copy.

    Literal dict/list types preserve existing closed-data readers. The held
    private canonical SHA seals this read-only snapshot before every exposure.
    No live Root container is shared with it, and no file JSON is reparsed.
    """
    kind = type(value)
    if kind is dict: return {key: _json_snapshot(item) for key, item in value.items()}
    if kind in (list, tuple): return [_json_snapshot(item) for item in value]
    if value is None or kind in (str, bool, int, float): return value
    raise ValueError("metadata snapshot cannot copy non-JSON/neural objects")


def _file_digest(descriptor):
    os.lseek(descriptor, 0, os.SEEK_SET)
    digest, count = hashlib.sha256(), 0
    while True:
        raw = os.read(descriptor, _CHUNK)
        if not raw: break
        count += len(raw); digest.update(raw)
    os.lseek(descriptor, 0, os.SEEK_SET)
    return count, digest.hexdigest()


def _nt_open(path, *, directory):
    """Lazy NT handles share DELETE before the actual rename (not CRT dup).

    CreateFileW FILE_FLAG_BACKUP_SEMANTICS opens directories. Each proof
    candidate uses FILE_SHARE_READ|WRITE|DELETE after the writer has closed.
    This source path is not Windows-runtime-qualified by macOS-only checks.
    """
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    api.CreateFileW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    api.CloseHandle.restype = wintypes.BOOL
    flags = 0x00200000 | (0x02000000 if directory else 0x80)  # OPEN_REPARSE_POINT; BACKUP_SEMANTICS / NORMAL
    handle = api.CreateFileW(str(path), 0 if directory else 0x80000000, 1 | 2 | 4, None, 3, flags, None)
    if handle == ctypes.c_void_p(-1).value: raise ctypes.WinError(ctypes.get_last_error())
    return api, handle


def _nt_directory_identity(api, handle):
    import ctypes
    from ctypes import wintypes
    class FileInfo(ctypes.Structure):
        _fields_ = [("attributes", wintypes.DWORD), ("created", wintypes.FILETIME), ("accessed", wintypes.FILETIME),
            ("written", wintypes.FILETIME), ("volume", wintypes.DWORD), ("sizeHigh", wintypes.DWORD),
            ("sizeLow", wintypes.DWORD), ("links", wintypes.DWORD), ("indexHigh", wintypes.DWORD), ("indexLow", wintypes.DWORD)]
    api.GetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.POINTER(FileInfo))
    api.GetFileInformationByHandle.restype = wintypes.BOOL
    info = FileInfo()
    if not api.GetFileInformationByHandle(handle, ctypes.byref(info)): raise ctypes.WinError(ctypes.get_last_error())
    if not info.attributes & 0x10 or info.attributes & 0x400: raise ValueError("metadata directory handle is linked or not a directory")
    return info.volume, info.indexHigh, info.indexLow


def _nt_close(api, handle):
    import ctypes
    if not api.CloseHandle(handle): raise ctypes.WinError(ctypes.get_last_error())


class RootMetadataPublication:
    """Privately issued lexical FILE proof; not a Source/compute permission."""
    def __init__(self, key, engine, metadata, acquire, committed, root=None, publisher_owner=None, policy=None):
        if key is not _KEY or type(metadata) is not dict or not callable(acquire):
            raise TypeError("metadata publication has no actual publisher issuer")
        self.engine, self._metadata = Path(engine).absolute(), metadata
        self._acquire, self._committed = acquire, committed
        self.thread, self.closed, self.selected = threading.get_ident(), False, False
        self.directory = self.directory_identity = self.nt_directory = None
        self.file = self.file_before = self.lease = self.expected = None
        self.bound = self.candidate_name = self.before_selected = None
        self.attempted, self._fate, self.rollback = False, "not-attempted", None
        self._rollback_record = {"callback": None, "busy": False}
        self.root = root
        self._original_parent = metadata.get("ultra_state")
        self.publisher_owner = publisher_owner
        self.policy, self.admission_ledger, self.admission_reserve = policy, None, None
        self.admission_pending, self.admission_error, self.known_admission_lease = False, None, None
        self.admission_bytes = None
        self.admission_purpose = "actual Root metadata candidate and bounded selected-file publication witness"
        self.observers = tuple(value for value in _OBSERVERS.get() if value._root is root) if root is not None else ()
        _ISSUED.add(self)
        _ADMISSIONS[self] = {"pending": False, "error": None, "ledger": None, "reserve": None, "bytes": None,
            "purpose": self.admission_purpose, "lower": None}
        _FATES[self] = "not-attempted"
        _ORIGINALS[self] = self.engine, metadata, acquire, committed, self.thread, root, self.observers, publisher_owner, policy, self._original_parent
        attempt = _SAVE_ATTEMPT.get()
        if attempt is not None: attempt._bind(self)
        for observer in self.observers: observer._bind(self)

    def prepare(self):
        self._require_open()
        self.engine = _engine(self.engine)
        self.bound = _bound(self._metadata)
        from .offload import ResourcePolicy
        if type(self.policy) is not ResourcePolicy: raise ValueError("metadata witness needs its actual existing ResourcePolicy")
        self.admission_reserve, self.admission_ledger = ResourcePolicy.reserve_ram, self.policy.shared_ledger
        self.admission_bytes = self.bound * 3 + 4 * _CHUNK
        admission = _ADMISSIONS[self]
        admission.update(ledger=self.admission_ledger, reserve=self.admission_reserve, bytes=self.admission_bytes, pending=True)
        self.admission_pending = True  # BEFORE a lower grant/return callback can exist.
        try:
            self.lease = self._acquire(self.admission_bytes, self.admission_purpose)
            lower = self._lower_admission(self.lease)
            if lower is None: raise ValueError("metadata scratch returned no original same-policy lower RAM lease")
            self.admission_pending = admission["pending"] = False
        except BaseException as operation:
            self.admission_error = admission["error"] = operation
            self._admission_fate(operation)
            raise
        if _bound(self._metadata) > self.bound: raise ValueError("metadata candidate grew across publication admission")
        snapshot = _json_snapshot(self._metadata)
        _SNAPSHOTS[self] = snapshot
        self.expected = _canonical_digest(snapshot)
        if os.name == "nt":
            api, handle = _nt_open(self.engine, directory=True)
            self.nt_directory = api, handle
            self.directory_identity = _nt_directory_identity(api, handle)
        else:
            self.directory = os.open(self.engine, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
            info = os.fstat(self.directory)
            if not stat.S_ISDIR(info.st_mode): raise ValueError("metadata directory descriptor is not a directory")
            self.directory_identity = info.st_dev, info.st_ino
        self._require_directory()
        self.before_selected = self._read_selected()
        self._fate = "old"
        _FATES[self] = "old"

    def _require_open(self):
        original = _ORIGINALS.get(self)
        if (type(self) is not RootMetadataPublication or self not in _ISSUED or self in _CLOSED
                or original is None or (self.engine, self._acquire, self._committed, self.thread, self.root, self.observers, self.publisher_owner, self.policy) !=
                    (original[0], original[2], original[3], original[4], original[5], original[6], original[7], original[8])
                or self._metadata is not original[1] or self._original_parent is not original[9]
                or threading.get_ident() != original[4]):
            raise ValueError("metadata publication witness lost its actual publisher lifetime")

    def _lower_admission(self, value):
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        from .ultra_temporal import _Lease
        if type(value) is _Lease: value = value.token
        if type(value) is _PolicyResourceLease: value = value._lease
        return value if (type(value) is SharedAllocationLease and value.kind == "ram"
            and value.ledger is _ADMISSIONS[self]["ledger"]) else None

    def _admission_fate(self, operation):
        from .offload import NeuralStateResourcePause
        from .ultra_temporal import ResourceHooks
        admission = _ADMISSIONS[self]
        held = self._lower_admission(self.lease)
        if held is not None:
            self.admission_pending = admission["pending"] = False
            return
        trace = operation.__traceback__
        while trace is not None:
            frame = trace.tb_frame
            if (admission["reserve"] is not None and frame.f_code is admission["reserve"].__code__
                    and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("operation") == admission["purpose"]
                    and frame.f_locals.get("estimated_bytes") == admission["bytes"]):
                lower = self._lower_admission(frame.f_locals.get("lease"))
                if lower is not None:
                    self.known_admission_lease, admission["lower"] = lower, lower
                    self.admission_pending = admission["pending"] = False
                    return
                status = frame.f_locals.get("status")
                if (type(operation) is NeuralStateResourcePause and "lease" not in frame.f_locals
                        and type(status) is dict and type(operation.status) is dict
                        and operation.status == status and status.get("memoryPressure") is True):
                    self.admission_pending = admission["pending"] = False
                    return
            elif (frame.f_code is ResourceHooks.acquire.__code__ and frame.f_locals.get("self") is getattr(self._acquire, "__self__", None)
                    and getattr(self._acquire, "__func__", None) is ResourceHooks.acquire
                    and frame.f_locals.get("purpose") == admission["purpose"] and frame.f_locals.get("byte_count") == admission["bytes"]):
                lower = self._lower_admission(frame.f_locals.get("token"))
                if lower is not None:
                    self.known_admission_lease, admission["lower"] = lower, lower
                    self.admission_pending = admission["pending"] = False
                    return
            trace = trace.tb_next

    def _require_directory(self):
        if _engine(self.engine) != self.engine: raise ValueError("metadata engine changed")
        if self.nt_directory is not None:
            api, handle = self.nt_directory
            if _nt_directory_identity(api, handle) != self.directory_identity: raise ValueError("metadata directory handle changed")
            check_api, check = _nt_open(self.engine, directory=True)
            try:
                if _nt_directory_identity(check_api, check) != self.directory_identity: raise ValueError("metadata directory name was replaced")
            finally: _nt_close(check_api, check)
        else:
            info, named = os.fstat(self.directory), self.engine.lstat()
            if (info.st_dev, info.st_ino) != self.directory_identity or (named.st_dev, named.st_ino) != self.directory_identity:
                raise ValueError("metadata directory descriptor/name was replaced")

    def bind_candidate(self, name):
        """Actual completed writer is closed; pin its inode BEFORE replace."""
        self._require_open(); self._require_directory()
        if (self.file is not None or type(name) is not str or not name or name in (".", "..")
                or any(char in name for char in ("/", "\\", "\0", ":"))):
            raise ValueError("metadata candidate has another exact temporary filename")
        if os.name == "nt":
            import msvcrt
            api, handle = _nt_open(self.engine / name, directory=False)
            try: self.file = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | getattr(os, "O_BINARY", 0))
            except BaseException:
                _nt_close(api, handle); raise
        else: self.file = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=self.directory)
        before = os.fstat(self.file)
        named = self._stat(name)
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or _unsafe(named)
                or _identity(before) != _identity(named) or _file_digest(self.file) != self.expected
                or _canonical_digest(self._metadata) != self.expected):
            raise ValueError("actual written metadata is not its original admitted canonical candidate")
        self.file_before = _identity(before)
        self.candidate_name = name
        _CANDIDATES[self] = (self.file, self.directory, self.nt_directory, self.directory_identity,
            self.file_before, self.expected, self.bound, name, self.before_selected)
        self._require_directory()

    def _require_candidate(self):
        actual = _CANDIDATES.get(self)
        if actual is None or (self.file, self.directory, self.nt_directory, self.directory_identity,
                self.file_before, self.expected, self.bound, self.candidate_name, self.before_selected) != actual:
            raise ValueError("metadata proof replaced its privately issued original candidate FD/binding")

    def _read_selected(self):
        try:
            if self.directory is not None:
                descriptor = os.open("brain.json", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=self.directory)
            elif os.name == "nt":
                import msvcrt
                api, handle = _nt_open(self.engine / "brain.json", directory=False)
                try: descriptor = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | getattr(os, "O_BINARY", 0))
                except BaseException: _nt_close(api, handle); raise
            else: descriptor = os.open(self.engine / "brain.json", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError: return None
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or _unsafe(self._stat("brain.json")):
                raise ValueError("selected metadata is not an isolated actual regular file")
            digest = _file_digest(descriptor)
            if _identity(before) != _identity(os.fstat(descriptor)) or _identity(before) != _identity(self._stat("brain.json")):
                raise ValueError("selected metadata changed during bounded fate read")
            return _identity(before), digest
        finally: os.close(descriptor)

    def attempting(self):
        self._require_open(); self._require_candidate(); self._require_directory()
        self.attempted, self._fate = True, "unknown"
        _WRITE_ATTEMPTS.add(self); _FATES[self] = "unknown"

    def resolve_fate(self):
        """Callback-free actual file selection, not a source or durability ACK."""
        self._require_open()
        if self in _SELECTED: return "selected"  # Later publication cannot erase an observed old commit.
        if self not in _WRITE_ATTEMPTS: return _FATES[self]
        try:
            self._require_candidate(); self._require_directory()
            try: named = self._stat("brain.json")
            except FileNotFoundError: named = None
            if named is not None and not _unsafe(named) and (named.st_dev, named.st_ino) == self.file_before[:2]:
                # The written candidate was pinned and hashed before replace.
                # Recognize physical selection BEFORE any fallible callback.
                _SELECTED.add(self); self.selected, self._fate = True, "selected"
            else:
                selected = self._read_selected()
                temporary = self._stat(self.candidate_name)
                self._fate = "old" if _identity(temporary) == self.file_before and selected == self.before_selected else "unknown"
        except BaseException: self._fate = "unknown"
        _FATES[self] = self._fate
        return self._fate

    def fate(self):
        if self in _CLOSED: return "selected" if self in _SELECTED else "old"
        self._require_open()
        return "selected" if self in _SELECTED else _FATES[self]

    def _stat(self, name):
        return (self.engine / name).lstat() if self.directory is None else os.stat(name, dir_fd=self.directory, follow_symlinks=False)

    def replaced(self):
        # Called ONLY immediately after the real publisher replace returns.
        # No reads/hashes/quota callbacks precede its existing commit latch.
        _SELECTED.add(self); self.selected, self._fate = True, "selected"
        _FATES[self] = "selected"
        if self._committed is not None: self._committed()
        if self.root is not None: notify_root_metadata_publication(self.root)

    def require(self, engine, metadata=None):
        self._require_open()
        if (self not in _SELECTED or self.file is None or self.file_before is None
                or Path(engine).absolute() != self.engine or metadata is not None and metadata is not self._metadata):
            raise ValueError("metadata publication is not this actual lexical/observed selected candidate")
        self._require_candidate()
        self._require_directory()
        before = os.fstat(self.file)
        snapshot = _SNAPSHOTS[self]
        # Lexical consumers require the selected name NOW. A privately retained
        # observer may reconcile the originally known file fact after a later
        # real Root publication; that never grants current compute authority.
        named = self._stat("brain.json") if _ACTIVE.get() is self and not _OBSERVED.get() else None
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink not in (0, 1) or named is not None and _unsafe(named)
                or (before.st_dev, before.st_ino, before.st_size) != self.file_before[:3]
                or named is not None and _identity(before) != _identity(named) or _file_digest(self.file) != self.expected
                or _bound(snapshot) > self.bound or _canonical_digest(snapshot) != self.expected):
            raise ValueError("selected Root metadata lost its original file/object/canonical identity")
        after, final = os.fstat(self.file), self._stat("brain.json") if named is not None else None
        if _identity(before) != _identity(after) or final is not None and _identity(before) != _identity(final):
            raise ValueError("selected Root metadata changed during bounded publication verification")
        self._require_directory()
        return self

    @property
    def metadata(self):
        self.require(self.engine)
        return _SNAPSHOTS[self]

    def require_original_parent(self, parent):
        self.require(self.engine)
        if parent is not self._original_parent:
            raise ValueError("Complete selector is not the original publisher's actual parent object")
        return self

    @property
    def canonical_sha256(self):
        self.require(self.engine)
        return self.expected[1]

    def release(self):
        if self in _CLOSED: return
        self._require_open()
        admission = _ADMISSIONS[self]
        if admission["pending"]:
            self._admission_fate(admission["error"])
            if admission["pending"]: raise RootMetadataAdmissionUncertain(self)
        if self.fate() == "unknown": raise RootMetadataPublicationUncertain(self)
        if self not in _SELECTED and self._rollback_record["callback"] is not None:
            raise RootMetadataOldRollbackPending(self)
        if self in _SELECTED and any(not observer.acknowledged for observer in self.observers): raise RootMetadataObserverPending(self)
        try:
            if self not in _SELECTED and self.candidate_name is not None and self.file_before is not None:
                try: named = self._stat(self.candidate_name)
                except FileNotFoundError: named = None
                if named is not None:
                    if _unsafe(named) or _identity(named) != self.file_before:
                        raise ValueError("metadata cleanup cannot unlink a different candidate inode")
                    if self.directory is not None: os.unlink(self.candidate_name, dir_fd=self.directory)
                    else: os.unlink(self.engine / self.candidate_name)
            if self.file is not None: os.close(self.file); self.file = None
            if self.directory is not None: os.close(self.directory); self.directory = None
            if self.nt_directory is not None:
                _nt_close(*self.nt_directory); self.nt_directory = None
            if self.lease is not None: self.lease.release(); self.lease = None
            elif admission["lower"] is not None:
                admission["lower"].release()
                self.known_admission_lease = admission["lower"] = None
        except BaseException as error:
            error.retirement_owner = self
            raise
        self.closed = True; _CLOSED.add(self)
        _CANDIDATES.pop(self, None); _ORIGINALS.pop(self, None)
        _ADMISSIONS.pop(self, None)
        _SNAPSHOTS.pop(self, None)
        self._metadata = self._acquire = self._committed = None
        self.observers = ()
        self.root = self.publisher_owner = self.policy = self.rollback = None
        self._rollback_record["callback"] = None
        self._original_parent = None
        self.admission_error = self.known_admission_lease = self.admission_ledger = self.admission_reserve = None

    def _retire_old_pointers(self):
        self._require_open()
        if self.resolve_fate() != "old": raise ValueError("only actual OLD metadata may retire its convenience-pointer rollback")
        record = self._rollback_record
        if record["busy"]: raise RuntimeError("original convenience-pointer rollback cannot recursively stack")
        callback = record["callback"]
        if callback is None: return
        if self.rollback is not callback: raise ValueError("metadata rollback replaced its original actual Save closure")
        record["busy"] = True
        try:
            callback()  # The actual Save's metadata assignments, never neural work.
            record["callback"], self.rollback = None, None  # AFTER return ACK only.
        finally: record["busy"] = False


@contextmanager
def prepared_root_metadata_publication(engine, metadata, *, acquire, retain, committed=None, root=None, publisher_owner=None, policy=None):
    if _ACTIVE.get() is not None: raise RuntimeError("metadata publication cannot recursively replace another active publisher")
    value = RootMetadataPublication(_KEY, engine, metadata, acquire, committed, root, publisher_owner, policy)
    retain(value)  # Strong actual owner custody BEFORE first admission callback.
    token = _ACTIVE.set(value)
    failure = None
    try:
        value.prepare()
        yield value
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            if value.fate() != "unknown" and not (value in _SELECTED and any(not observer.acknowledged for observer in value.observers)):
                value.release()
            elif failure is None:
                raise RootMetadataPublicationUncertain(value) if value.fate() == "unknown" else RootMetadataObserverPending(value)
        finally: _ACTIVE.reset(token)


def pending_root_metadata_writer(path, metadata):
    """Only the exact real atomic writer's original candidate can bind."""
    value = _ACTIVE.get()
    if value is None or Path(path).absolute() != value.engine / "brain.json": return None
    if metadata is not value._metadata or value in _SELECTED:
        raise ValueError("atomic metadata writer changed or repeated its prepared original candidate")
    return value


def require_root_metadata_publication(engine, metadata=None):
    value = _ACTIVE.get()
    if type(value) is not RootMetadataPublication: raise ValueError("no actual lexical Root metadata publisher selected this parent")
    return value.require(engine, metadata)


def require_complete_publication(engine, parent):
    value = require_root_metadata_publication(engine)
    return value.require_original_parent(parent)


def root_metadata_publication_candidate(engine, parent=None):
    """Private routing handle ONLY; callers must still require file proof."""
    value = _ACTIVE.get()
    if (type(value) is not RootMetadataPublication or value not in _ISSUED
            or Path(engine).absolute() != value.engine
            or parent is not None and value._metadata.get("ultra_state") is not parent):
        raise ValueError("no exact current publisher owns this candidate routing handle")
    return value


class RootMetadataPublicationObservation:
    """Exact original observer/fate DATA custody, not a save/Source wrapper."""
    def __init__(self, key, root, callback, publisher_owner=None, parent=None):
        if key is not _KEY or not callable(callback): raise TypeError("metadata observer needs its original lexical registration")
        self._root = root
        _OBSERVATIONS.add(self)
        self._record = {"root": root, "callback": callback, "thread": threading.get_ident(),
            "proof": None, "ack": False, "busy": False, "publisher_owner": publisher_owner, "parent": parent}

    def _state(self):
        state = self._record
        if (type(self) is not RootMetadataPublicationObservation or self not in _OBSERVATIONS or state is None
                or state["root"] is not self._root or state["thread"] != threading.get_ident()):
            raise ValueError("metadata observer lost its actual root/thread registration")
        return state

    def _bind(self, proof):
        state = self._state()
        if (proof.root is not state["root"] or state["publisher_owner"] is not None and proof.publisher_owner is not state["publisher_owner"]
                or state["parent"] is not None and proof._metadata.get("ultra_state") is not state["parent"]):
            raise ValueError("metadata observer selected another original publisher/parent candidate")
        if state["proof"] is not None and state["proof"] is not proof:
            raise ValueError("one metadata observer cannot replace its original publication with another Save")
        state["proof"] = proof

    def proof(self): return self._state()["proof"]
    def fate(self):
        proof = self.proof()
        return "not-attempted" if proof is None else proof.fate()
    def resolve_fate(self):
        proof = self.proof()
        return "not-attempted" if proof is None else proof.fate() if proof in _CLOSED else proof.resolve_fate()
    @property
    def acknowledged(self): return self._state()["ack"]

    def retry_notification(self):
        state, proof = self._state(), self.proof()
        if state["ack"]: return
        if state["busy"]: raise RuntimeError("the same original metadata observer cannot stack callbacks")
        if proof is None: raise ValueError("no real metadata publisher attempted this observer")
        if proof.resolve_fate() != "selected": raise RootMetadataPublicationUncertain(proof)
        observed = _ACTIVE.get() is not proof
        token, observed_token = _ACTIVE.set(proof), _OBSERVED.set(observed)
        state["busy"] = True
        try:
            proof.require(state["root"].engine_path)
            if _SNAPSHOTS[proof].get("brain_id") != state["root"].brain_id:
                raise ValueError("metadata observer selected another actual Root")
            # A failed return ACK is not completion. The backend's preallocated
            # callback must reconcile its own already-issued receipt on retry.
            state["callback"](proof)
            proof.require(state["root"].engine_path)  # A consumer cannot silently ACK mutated committed DATA.
            state["ack"] = True
        finally:
            state["busy"] = False
            _OBSERVED.reset(observed_token); _ACTIVE.reset(token)

    def retire_old(self):
        """Settle ONLY this observation's actual OLD file/data cleanup."""
        state, proof = self._state(), self.proof()
        if state["busy"]: raise RuntimeError("metadata observer cannot stack settlement callbacks")
        if proof is None: raise ValueError("no real metadata publisher belongs to this OLD settlement")
        if proof in _CLOSED:
            if proof.fate() != "old": raise ValueError("a selected publication is not an OLD cleanup receipt")
            return proof
        if proof.root is not state["root"]: raise ValueError("OLD metadata settlement has another actual Root")
        if proof.fate() == "unknown": raise RootMetadataPublicationUncertain(proof)
        fate = proof.resolve_fate()
        if fate == "unknown": raise RootMetadataPublicationUncertain(proof)
        if fate != "old": raise ValueError("selected metadata cannot be retired as an OLD publication")
        state["busy"] = True
        try:
            proof._retire_old_pointers()
            proof.release()
            pending = state["root"].__dict__.get(_PENDING, [])
            if proof in _CLOSED and proof in pending: pending.remove(proof)
            return proof
        finally: state["busy"] = False


class RootMetadataSaveAttempt:
    """One actual Save invocation; previous engine-path receipts cannot bind."""
    def __init__(self, key, root):
        if key is not _KEY: raise TypeError("metadata Save attempts have no serialized issuer")
        self.root, self.engine, self.thread = root, Path(root.engine_path).absolute(), threading.get_ident()
        _ATTEMPTS.add(self)
        self._record = {"root": root, "engine": self.engine, "thread": self.thread,
            "proof": None, "token": None, "active": True}

    def _state(self):
        value = self._record
        if (type(self) is not RootMetadataSaveAttempt or self not in _ATTEMPTS or value is None
                or self.root is not value["root"] or self.engine != value["engine"] or self.thread != value["thread"]
                or threading.get_ident() != value["thread"]): raise ValueError("foreign metadata Save attempt")
        return value

    def _bind(self, proof):
        state = self._state()
        if (not state["active"]
                or _SAVE_ATTEMPT.get() is not self): raise ValueError("metadata Save attempt lost its actual lexical invocation")
        if proof.engine != state["engine"]: return  # A staged connected component is not this Root publication.
        if state["proof"] is not None and state["proof"] is not proof:
            raise ValueError("one actual Save attempt cannot substitute another metadata candidate")
        if proof._metadata.get("brain_id") != state["root"].brain_id: raise ValueError("Save candidate has another actual Root")
        state["proof"] = proof

    def proof(self):
        return self._state()["proof"]


def begin_root_metadata_save_attempt(root):
    attempt = RootMetadataSaveAttempt(_KEY, root)
    attempt._state()["token"] = _SAVE_ATTEMPT.set(attempt)
    return attempt


def end_root_metadata_save_attempt(attempt):
    if type(attempt) is not RootMetadataSaveAttempt or attempt not in _ATTEMPTS or _SAVE_ATTEMPT.get() is not attempt:
        raise ValueError("metadata Save attempt cannot end another lexical invocation")
    state = attempt._state()
    _SAVE_ATTEMPT.reset(state["token"])
    state["token"], state["active"] = None, False


def root_metadata_publication_fate(attempt):
    """Callback-free proof for THIS actual invocation, never latest-by-path."""
    if type(attempt) is not RootMetadataSaveAttempt or attempt not in _ATTEMPTS:
        raise ValueError("metadata fate requires its privately issued actual Save attempt")
    return attempt.proof()


@contextmanager
def observe_root_metadata_publication(root, callback, *, publisher_owner=None, parent=None):
    observer = RootMetadataPublicationObservation(_KEY, root, callback, publisher_owner, parent)
    token = _OBSERVERS.set((*_OBSERVERS.get(), observer))
    try: yield observer
    finally: _OBSERVERS.reset(token)


def notify_root_metadata_publication(root):
    proof = _ACTIVE.get()
    if proof is None:
        if any(observer._root is root for observer in _OBSERVERS.get()):
            raise ValueError("Save/committed flags alone cannot notify a Root metadata observer")
        return
    for observer in proof.observers:
        if observer._root is root: observer.retry_notification()


def attach_root_metadata_rollback(attempt, callback):
    proof = root_metadata_publication_fate(attempt)
    if (proof is None or proof in _CLOSED or proof.fate() != "unknown" or not callable(callback)):
        raise ValueError("metadata rollback retention needs this actual Save's unknown file owner")
    old = proof._rollback_record["callback"]
    if old is not None and old is not callback: raise ValueError("metadata fate cannot replace its original Save rollback")
    proof.rollback = proof._rollback_record["callback"] = callback  # Convenience pointers ONLY, never neural state.


def resolve_root_metadata_publications(root):
    pending = root.__dict__.get(_PENDING, [])
    for proof in tuple(pending):
        if type(proof) is not RootMetadataPublication:
            raise ValueError("ordinary metadata fate has another actual Root owner")
        if proof in _CLOSED:
            pending.remove(proof); continue
        if proof.root is not root: raise ValueError("ordinary metadata fate belongs to another actual Root")
        fate = proof.resolve_fate()
        if fate == "unknown": raise RootMetadataPublicationUncertain(proof)
        if fate == "selected":
            for observer in proof.observers: observer.retry_notification()
        else: proof._retire_old_pointers()
        proof.release()
        if proof in _CLOSED: pending.remove(proof)


@contextmanager
def ordinary_root_metadata_publication(root, metadata, *, committed=None, require_witness=False):
    # Existing ordinary saves without a live observer keep their original
    # writer path unless their native format explicitly requires a witness.
    if not require_witness and not any(observer._root is root for observer in _OBSERVERS.get()):
        yield None
        return
    pending = root.__dict__.setdefault(_PENDING, [])
    resolve_root_metadata_publications(root)
    with prepared_root_metadata_publication(root.engine_path, metadata, acquire=root.resource_policy.reserve_ram,
            retain=pending.append, committed=committed, root=root, policy=root.resource_policy) as value:
        yield value
        if value.fate() != "selected": raise ValueError("ordinary Save returned without actual metadata file selection")
    if value in _CLOSED and value in pending: pending.remove(value)


__all__ = ["RootMetadataPublication", "prepared_root_metadata_publication", "ordinary_root_metadata_publication",
    "pending_root_metadata_writer", "require_root_metadata_publication", "require_complete_publication",
    "observe_root_metadata_publication", "notify_root_metadata_publication", "RootMetadataPublicationObservation",
    "RootMetadataPublicationUncertain", "RootMetadataObserverPending", "root_metadata_publication_fate",
    "attach_root_metadata_rollback", "resolve_root_metadata_publications", "RootMetadataSaveAttempt",
    "begin_root_metadata_save_attempt", "end_root_metadata_save_attempt", "root_metadata_publication_candidate",
    "RootMetadataOldRollbackPending"]
