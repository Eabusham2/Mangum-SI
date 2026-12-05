"""Owner-scoped generational Ultra snapshots without executable serialization.

Compositional metadata is a closed, versioned tagged JSON tree. Byte leaves
stay checksum-addressed binary files; lazy restoration verifies whole blobs
using bounded reads and keeps per-chunk hashes for subsequent paged reads.
Only publishing CURRENT commits a save. Failed uncommitted generations remove
only files created by that attempt, never arbitrary directory contents.

This standalone foundation imports no neural runtime and changes no ordinary
tier checkpoint path. The host owns adoption of returned state and its durable
resource inventory. Reservation callbacks return context managers and may
raise their normal resource-pause exception before materialization.
"""

from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import threading
from typing import Callable
import uuid

from .acceleration import acceleration_enabled

try:
    import fcntl
except ImportError:  # Windows uses the standard-library byte-range lock.
    fcntl = None
    import msvcrt


FORMAT = "omni-ultra-state"
_VERIFIED_PAGE_HASH_BYTES = 192
VERSION = 1
_POINTER_FORMAT = "omni-ultra-state-pointer"
_OWNER_FORMAT = "omni-ultra-state-owner"
_GENERATION_FORMAT = "omni-ultra-state-generation"
_GENERATION = re.compile(r"gen-[0-9a-f]{32}\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_MAX_INTEGER_DIGITS = 1024
_POINTER_FIELDS = frozenset({"format", "version", "owner", "generation", "revision", "manifestSha256"})
_MANIFEST_FIELDS = frozenset({"format", "version", "owner", "generation", "revision", "payloadBytes", "nodeCount", "blobs", "tree"})
_MARKER_FIELDS = frozenset({"format", "version", "owner", "generation", "revision"})
_PACKED_READ_AHEAD = ((sys.platform == "darwin" and fcntl is not None)
                     or (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED")))


def _advise_packed_page(descriptor, size):
    if sys.platform == "darwin":
        # Darwin's F_RDADVISE (44), struct radvisory {off_t, int}.
        fcntl.fcntl(descriptor, 44, struct.pack("@qi4x", 0, size))
    else:
        os.posix_fadvise(descriptor, 0, size, os.POSIX_FADV_WILLNEED)


class UltraStateError(ValueError):
    """Malformed, foreign, unsafe or incomplete stored authority."""


class UltraStateBudgetError(UltraStateError):
    """Configured metadata or payload admission limit would be exceeded."""


class UltraStateCommitUncertain(UltraStateError):
    """The complete pointer was replaced, but its directory fsync failed."""

    def __init__(self, pointer):
        super().__init__("Ultra state pointer was published; durable commit acknowledgement is uncertain")
        self.pointer = pointer


def _int(value, name, minimum=0, maximum=(1 << 63) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise UltraStateError(f"{name} has invalid integer bounds")
    return value


def _scope(value):
    if type(value) is not str or not value or "\x00" in value or len(value.encode("utf-8")) > 1024:
        raise UltraStateError("owner scope must be a nonempty bounded identifier")
    return value


def _digest(value):
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        raise UltraStateError("blob or manifest digest is invalid")
    return value


def _regular(info):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or _unsafe_link(info):
        raise UltraStateError("state files must be closed regular files, not links or devices")


def _unsafe_link(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _safe_ancestors(path):
    absolute = Path(path).absolute()
    if ".." in absolute.parts or absolute == Path(absolute.anchor):
        raise UltraStateError("state store root must be a specific nontraversing directory")
    for ancestor in (*reversed(absolute.parents), absolute):
        try:
            info = ancestor.lstat()
        except FileNotFoundError:
            if ancestor != absolute:
                raise UltraStateError("state store parent directory must already exist")
            continue
        if _unsafe_link(info) or not stat.S_ISDIR(info.st_mode):
            raise UltraStateError("state store directories cannot traverse symlinks/reparse points")
    return absolute


def _name(value):
    if (type(value) is not str or not value or value in (".", "..")
            or any(character in value for character in ("/", "\\", "\x00", ":"))):
        raise UltraStateError("state filename must be one closed path component")
    return value


class _Directory:
    """Descriptor-anchored POSIX access; conservative reparse checks on Windows."""

    def __init__(self, path, fd):
        self.path, self.fd = Path(path), fd

    @classmethod
    def root(cls, path):
        _safe_ancestors(path)
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        return cls(path, os.open(path, flags) if os.name != "nt" else None)

    def stat(self, name=None):
        if name is None:
            return os.fstat(self.fd) if self.fd is not None else self.path.lstat()
        _name(name)
        return os.stat(name, dir_fd=self.fd, follow_symlinks=False) if self.fd is not None else (self.path / name).lstat()

    def names(self, limit):
        values = set()
        with os.scandir(self.fd if self.fd is not None else self.path) as entries:
            for entry in entries:
                if len(values) == limit:
                    raise UltraStateError("state directory has unexpected extra entries")
                values.add(entry.name)
        return values

    def child(self, name, *, create=False):
        _name(name)
        if create:
            if self.fd is not None:
                os.mkdir(name, mode=0o700, dir_fd=self.fd)
            else:
                (self.path / name).mkdir(mode=0o700)
        before = self.stat(name)
        if _unsafe_link(before) or not stat.S_ISDIR(before.st_mode):
            raise UltraStateError("state child must be a real directory")
        if self.fd is not None:
            descriptor = os.open(name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0), dir_fd=self.fd)
            after = os.fstat(descriptor)
            if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                os.close(descriptor)
                raise UltraStateError("state child changed during open")
        else:
            _safe_ancestors(self.path / name)
            descriptor = None
        return _Directory(self.path / name, descriptor)

    def open(self, name, *, create=False, writable=False):
        _name(name)
        flags = (os.O_RDWR if writable else os.O_RDONLY) | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        if create:
            flags |= os.O_CREAT | os.O_EXCL
        before = None
        try:
            before = self.stat(name)
            _regular(before)
        except FileNotFoundError:
            if not create:
                raise
        if self.fd is not None:
            descriptor = os.open(name, flags, 0o600, dir_fd=self.fd)
        else:
            _safe_ancestors(self.path)
            descriptor = os.open(self.path / name, flags, 0o600)
        try:
            after = os.fstat(descriptor)
            _regular(after)
            if before is not None and (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                raise UltraStateError("state file changed during open")
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    def replace(self, source, target):
        _name(source); _name(target)
        try:
            _regular(self.stat(target))
        except FileNotFoundError:
            pass
        if self.fd is not None:
            os.replace(source, target, src_dir_fd=self.fd, dst_dir_fd=self.fd)
        else:
            _safe_ancestors(self.path)
            os.replace(self.path / source, self.path / target)

    def unlink_owned(self, name, identity, *, _before_unlink=None):
        try:
            info = self.stat(name)
        except FileNotFoundError:
            return
        if _unsafe_link(info) or (info.st_dev, info.st_ino) != identity:
            return
        if _before_unlink is not None: _before_unlink()
        if self.fd is not None:
            os.unlink(name, dir_fd=self.fd)
        else:
            os.unlink(self.path / name)

    def rmdir_owned(self, name, identity, *, _before_unlink=None):
        try:
            info = self.stat(name)
        except FileNotFoundError:
            return
        if _unsafe_link(info) or not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != identity:
            return
        if _before_unlink is not None: _before_unlink()
        try:
            if self.fd is not None:
                os.rmdir(name, dir_fd=self.fd)
            else:
                os.rmdir(self.path / name)
        except OSError:
            pass  # An unexpected file is preserved, never recursively removed.

    def fsync(self):
        if self.fd is not None:
            os.fsync(self.fd)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


def _prepare_cache_directory(path):
    """Create derived-cache parents, never relax a saved-state reader's checks.

    Each POSIX component is opened relative to the held parent descriptor so a
    replaced path cannot redirect mkdir through a symlink. Windows retains the
    same conservative reparse and ancestor checks as the state-store adapter.
    This creates directories only; payload writes still need their normal RCC
    admission and exclusive ownership receipts.
    """
    absolute = Path(path).absolute()
    if ".." in absolute.parts or absolute == Path(absolute.anchor):
        raise UltraStateError("cache root must be a specific nontraversing directory")
    anchor = Path(absolute.anchor)
    info = anchor.lstat()
    if _unsafe_link(info) or not stat.S_ISDIR(info.st_mode):
        raise UltraStateError("cache directories cannot traverse symlinks/reparse points")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with ExitStack() as owned:
        current = owned.enter_context(_Directory(anchor, os.open(anchor, flags) if os.name != "nt" else None))
        for name in absolute.parts[1:]:
            try:
                child = current.child(name)
            except FileNotFoundError:
                try:
                    child = current.child(name, create=True)
                except FileExistsError:
                    child = current.child(name)  # A concurrent creator is not authority to follow a link.
            current = owned.enter_context(child)
        return _safe_ancestors(absolute)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _canonical_bounded(value, maximum):
    output = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    for part in encoder.iterencode(value):
        block = part.encode("utf-8")
        if len(output) + len(block) > maximum:
            raise UltraStateBudgetError("encoded snapshot metadata exceeds configured byte admission")
        output.extend(block)
    return bytes(output)


def _pairs(values):
    output = {}
    for key, value in values:
        if key in output:
            raise UltraStateError("duplicate metadata key")
        output[key] = value
    return output


def _json(raw, maximum_depth):
    depth, quoted, escaped = 0, False, False
    for byte in raw:
        if quoted:
            if escaped: escaped = False
            elif byte == 92: escaped = True
            elif byte == 34: quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            depth += 1
            if depth > maximum_depth * 3 + 16:
                raise UltraStateError("metadata nesting exceeds the configured depth")
        elif byte in (93, 125):
            depth -= 1
    def integer(value):
        if len(value) > 20:
            raise UltraStateError("metadata integer is oversized")
        return int(value)
    def constant(_value):
        raise UltraStateError("non-finite metadata number")
    def floating(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise UltraStateError("non-finite metadata number")
        return parsed
    try:
        output = json.loads(raw, object_pairs_hook=_pairs, parse_int=integer, parse_float=floating, parse_constant=constant)
        if _canonical(output) != raw:
            raise UltraStateError("metadata is not canonically encoded")
        return output
    except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError) as error:
        raise UltraStateError("metadata JSON is malformed") from error


@dataclass(frozen=True)
class StatePointer:
    owner_scope: str
    generation: str
    revision: int
    manifest_sha256: str

    def __post_init__(self):
        _scope(self.owner_scope)
        if type(self.generation) is not str or _GENERATION.fullmatch(self.generation) is None:
            raise UltraStateError("generation identity/path is invalid")
        _int(self.revision, "revision")
        _digest(self.manifest_sha256)

    def record(self):
        return {"format": _POINTER_FORMAT, "version": VERSION, "owner": self.owner_scope,
            "generation": self.generation, "revision": self.revision, "manifestSha256": self.manifest_sha256}

    @classmethod
    def from_record(cls, value):
        if (type(value) is not dict or set(value) != _POINTER_FIELDS or value["format"] != _POINTER_FORMAT
                or type(value["version"]) is not int or value["version"] != VERSION):
            raise UltraStateError("state pointer fields/version are invalid")
        return cls(value["owner"], value["generation"], value["revision"], value["manifestSha256"])


@dataclass(frozen=True)
class ByteSource:
    """Trusted host-only streaming byte leaf; never reconstructed from metadata.

    The host must keep the source stable for both passes (for example under its
    mutation fence). Each pass is bounded and checked independently. Only the
    resulting ordinary checksum-addressed blob reference is persisted.
    """

    size: int
    iter_chunks: Callable

    def __post_init__(self):
        _int(self.size, "streaming source size")
        if not callable(self.iter_chunks):
            raise UltraStateError("streaming source requires a trusted host iterator factory")

    def _chunks(self, chunk_bytes):
        source, total = iter(self.iter_chunks()), 0
        try:
            for chunk in source:
                if type(chunk) is not bytes or not chunk or len(chunk) > chunk_bytes:
                    raise UltraStateError("streaming source yielded an invalid/oversized byte chunk")
                total += len(chunk)
                if total > self.size:
                    raise UltraStateError("streaming source exceeds its declared byte length")
                yield chunk
            if total != self.size:
                raise UltraStateError("streaming source has an incomplete declared byte length")
        finally:
            close = getattr(source, "close", None)
            if callable(close): close()


@dataclass(frozen=True)
class VerifiedBlob:
    """A paged byte leaf, verified before restore and before each chunk yield."""

    store: "UltraStateStore"
    pointer: StatePointer
    sha256: str
    size: int
    chunk_hashes: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.store, UltraStateStore) or type(self.pointer) is not StatePointer:
            raise UltraStateError("verified byte reference has no valid store/pointer owner")
        if self.pointer.owner_scope != self.store.owner_scope:
            raise UltraStateError("verified byte reference belongs to a foreign owner")
        _digest(self.sha256)
        _int(self.size, "verified blob size")
        span, _budget = self.store._admitted_read_geometry()
        expected = (self.size + span - 1) // span
        if type(self.chunk_hashes) is not tuple or len(self.chunk_hashes) != expected:
            raise UltraStateError("verified byte reference has an incomplete page inventory")
        for digest in self.chunk_hashes:
            _digest(digest)

    def iter_chunks(self, *, _optional_prefix_ram_policy=None):
        # Own the possible retry link before native RAM admission. An
        # exhausted or explicitly closed generator cannot keep that custody.
        retirement = [None, None]
        geometry = self.store._admitted_read_geometry()
        span, _budget = geometry
        amount = 4 * min(self.size, span) + 4096
        lease = (self.store._reserve(amount, "Ultra verified blob page read")
            if _optional_prefix_ram_policy is None else self.store._reserve_optional_prefix_read(
                amount, "Ultra verified blob page read", _optional_prefix_ram_policy))
        active, entered = None, False
        try:
            with lease:
                entered = True
                try:
                    self.store._require_admitted_read_geometry(geometry)
                    yield from self.store._blob_chunks(self)
                except BaseException as operation:
                    active = operation
                    raise
        except BaseException as cleanup:
            if not entered or cleanup is active: raise
            primary = active if isinstance(active, InterruptedError) else cleanup
            try:
                if primary is active: active.cleanup_error = cleanup
                if self.store._hold_blob_ram_release(retirement, lease):
                    primary.cleanup_retirement_owner = self.store
            except BaseException:
                pass
            if primary is cleanup: raise
        else:
            return
        raise active

    def _materialize_admitted(self, *, _closed_manifest=None):
        span, _budget = self.store._admitted_read_geometry()
        reader = self.store._blob_chunks
        # The full 1 MiB read gained from skipping the copy; 64 KiB did not.
        single_page = acceleration_enabled() and 1024 * 1024 <= self.size <= span and len(self.chunk_hashes) == 1
        canonical = ((single_page or _closed_manifest is not None)
                     and getattr(reader, "__func__", None) is _ORIGINAL_BLOB_CHUNKS)
        chunks = (reader(self, _closed_manifest=_closed_manifest)
                  if _closed_manifest is not None and canonical else reader(self))
        if canonical and single_page:
            # Like TensorFold's checked rows_prefetch payload, return the
            # admitted immutable read rather than copying through staging.
            # Exhaust the source before use: its EOF and cleanup follow yield.
            with closing(chunks):
                chunk = next(chunks, None)
                if type(chunk) is not bytes or len(chunk) != self.size or next(chunks, None) is not None:
                    raise UltraStateError("verified single-page blob inventory changed")
            return chunk
        result = bytearray(self.size)
        offset = 0
        for chunk in chunks:
            result[offset:offset + len(chunk)] = chunk
            offset += len(chunk)
        return bytes(result)

    def materialize(self, *, reserve=None, _held_pages=None):
        if self.size > self.store.payload_budget_bytes:
            raise UltraStateBudgetError("blob materialization exceeds the configured payload budget")
        operation = "Ultra full blob materialization"
        # Allocate the possible retirement link before the RAM lease exists.
        retirement = [None, None]
        geometry = self.store._admitted_read_geometry()
        span, _budget = geometry
        lease = self.store._reserve(2 * self.size + 4 * min(self.size, span) + 4096, operation, override=reserve)
        interrupted = None
        try:
            with lease:
                try:
                    self.store._require_admitted_read_geometry(geometry)
                    if _held_pages is not None:
                        return _held_pages(self)
                    return self._materialize_admitted()
                except InterruptedError as stop:
                    interrupted = stop
                    raise
            return None  # Preserve the original custom context's suppression semantics.
        except BaseException as cleanup:
            if interrupted is None or cleanup is interrupted: raise
            try:
                interrupted.cleanup_error = cleanup
                if self.store._hold_blob_ram_release(retirement, lease):
                    interrupted.cleanup_retirement_owner = self.store
            except BaseException:
                pass  # A secondary error must not replace the original Stop.
        raise interrupted


class UltraStateStore:
    def __init__(self, root, owner_scope, *, metadata_budget_bytes=8 * 1024 * 1024,
                 payload_budget_bytes=1 << 40, chunk_bytes=1024 * 1024,
                 max_depth=64, max_nodes=100000, reserve: Callable | None = None,
                 reserve_spill: Callable | None = None):
        self.owner_scope = _scope(owner_scope)
        self.metadata_budget_bytes = _int(metadata_budget_bytes, "metadata budget", 256)
        self.payload_budget_bytes = _int(payload_budget_bytes, "payload budget")
        self.chunk_bytes = _int(chunk_bytes, "transfer chunk", 1, 16 * 1024 * 1024)
        self.max_depth = _int(max_depth, "metadata depth", 1, 128)
        self.max_nodes = _int(max_nodes, "metadata node count", 1, 1000000)
        if reserve is not None and not callable(reserve):
            raise UltraStateError("resource reservation hook must be callable")
        if reserve_spill is not None and not callable(reserve_spill):
            raise UltraStateError("disk reservation hook must be callable")
        self.reserve_spill = reserve_spill
        self._read_only = False
        self._spill_leases, self._pending_disk_commits = {}, {}
        self._blob_ram_head = self._blob_ram_tail = None
        self._blob_ram_releasing = False
        self.reserve, self._thread_lock, self._closed = reserve, threading.RLock(), False
        self._lock_depth = threading.local()
        self.root = _safe_ancestors(root)
        try:
            self.root.mkdir(mode=0o700)
        except FileExistsError:
            pass
        self._directory = _Directory.root(self.root)
        self._lock_fd = None
        try:
            marker = {"format": _OWNER_FORMAT, "version": VERSION, "owner": self.owner_scope}
            try:
                self._directory.stat("OWNER.json")
            except FileNotFoundError:
                if self._directory.names(0):
                    raise UltraStateError("unowned state directory is not empty")
                self._write_file(self._directory, "OWNER.json", _canonical(marker))
                self._directory.fsync()
            self._assert_owner()
            try:
                self._directory.stat("LOCK")
            except FileNotFoundError:
                try:
                    self._write_file(self._directory, "LOCK", b"\x00")
                except FileExistsError:
                    pass
            descriptor = self._directory.open("LOCK", writable=True)
            self._lock_fd = descriptor
            if os.fstat(descriptor).st_size != 1:
                raise UltraStateError("state lock file is malformed")
        except BaseException:
            self.close()
            raise

    @classmethod
    def open_immutable(cls, root, owner_scope, *, metadata_budget_bytes=8 * 1024 * 1024,
                       payload_budget_bytes=1 << 40, chunk_bytes=1024 * 1024,
                       max_depth=64, max_nodes=100000, reserve=None):
        """Read exact immutable generations without writing source conveniences.

        Imported archives intentionally omit CURRENT/LOCK. Immutable generation
        reads need neither a writer lock nor either file; checksums and the
        explicit parent pointer remain authoritative. This handle cannot save,
        recover a pointer or infer which generation should be adopted.
        """
        result = cls.__new__(cls)
        result.owner_scope = _scope(owner_scope)
        result.metadata_budget_bytes = _int(metadata_budget_bytes, "metadata budget", 256)
        result.payload_budget_bytes = _int(payload_budget_bytes, "payload budget")
        result.chunk_bytes = _int(chunk_bytes, "transfer chunk", 1, 16 * 1024 * 1024)
        result.max_depth, result.max_nodes = _int(max_depth, "metadata depth", 1, 128), _int(max_nodes, "metadata node count", 1, 1000000)
        if reserve is not None and not callable(reserve): raise UltraStateError("resource reservation hook must be callable")
        result.reserve, result.reserve_spill, result._read_only = reserve, None, True
        result._thread_lock, result._lock_depth, result._closed = threading.RLock(), threading.local(), False
        result._spill_leases, result._pending_disk_commits = {}, {}
        result._blob_ram_head = result._blob_ram_tail = None
        result._blob_ram_releasing = False
        result._lock_fd, result._directory = None, None
        result.root = _safe_ancestors(root)
        try:
            result._directory = _Directory.root(result.root)
            result._assert_owner()
            return result
        except BaseException:
            result.close()
            raise

    @classmethod
    def create_ephemeral(cls, root, owner_scope, **options):
        """Exclusively create a specific disposable batch; never adopt a root."""
        root = _safe_ancestors(root)
        root.mkdir(mode=0o700)  # exist_ok=False is the ownership boundary.
        info = root.lstat()
        result = cls.__new__(cls)
        result._ephemeral_identity = (info.st_dev, info.st_ino)
        result._ephemeral_root_files = {}
        result._ephemeral_generations = []
        result.root, result._thread_lock, result._lock_fd, result._directory = root, threading.RLock(), None, None
        result._spill_leases, result._pending_disk_commits = {}, {}
        result._blob_ram_head = result._blob_ram_tail = None
        result._blob_ram_releasing = False
        try:
            cls.__init__(result, root, owner_scope, **options)
            return result
        except BaseException as original:
            try:
                result.discard_ephemeral()
            except BaseException as cleanup:
                cleanup.retirement_owner = result
                raise cleanup from original
            raise

    def _journal_file(self, directory, name, identity):
        files = getattr(self, "_ephemeral_root_files", None)
        if files is not None and directory.path == self.root:
            files[name] = identity

    def _file_spill(self, directory, name, expected):
        if self.reserve_spill is None:
            return None
        lease = self.reserve_spill(max(4096, ((expected + 4095) // 4096) * 4096), "Ultra immutable state file " + name)
        if lease is None or any(not callable(getattr(lease, method, None)) for method in ("bind_path", "commit", "release")):
            raise UltraStateError("disk hook must return a native bind/commit/release lease")
        return lease

    def _track_spill(self, lease, directory, name, info):
        if lease is not None:
            identity = info.st_dev, info.st_ino
            self._spill_leases[identity] = lease
            path = directory.path / name
            self._pending_disk_commits[identity] = (lease, path)
            lease.bind_path(path)

    def _commit_spill(self, lease, directory, name, info):
        if lease is not None:
            identity = info.st_dev, info.st_ino
            lease.commit(path=directory.path / name)
            self._pending_disk_commits.pop(identity, None)

    def retry_disk_commits(self):
        """Explicitly retry commits after a file/rename accounting refusal."""
        with self._thread_lock:
            count = 0
            for identity, (lease, path) in tuple(self._pending_disk_commits.items()):
                if not path.exists():
                    lease.release()
                    self._spill_leases.pop(identity, None)
                else:
                    lease.commit(path=path)
                self._pending_disk_commits.pop(identity, None)
                count += 1
            return count

    def discard_ephemeral(self):
        """Remove only the factory-created inode journal, after full preflight.

        Unknown/replaced entries refuse the entire deletion before any unlink.
        This is not a recursive deletion API for ordinary stores or user paths.
        """
        identity = getattr(self, "_ephemeral_identity", None)
        if identity is None:
            raise UltraStateError("ordinary/adopted state stores cannot be discarded")
        # Some scratch-store owners dispose directly without calling close().
        # Complete native RAM retries before callbacks can affect the file
        # preflight, and before any authorized scratch unlink.
        if self._blob_ram_head is not None:
            with self._thread_lock:
                self._retry_blob_ram_releases()
        with self._thread_lock:
            self._retire_checkpoint_read_ahead()
        root = getattr(self, "root", None)
        if root is None or not root.exists():
            return
        authenticated_guard = getattr(self, "_authenticated_prefix_unlink_guard", None)
        if authenticated_guard is not None:
            from .authenticated_prefix_index import _require_unlink_guard
            _require_unlink_guard(self, authenticated_guard).preflight()
        with self._thread_lock, _Directory.root(root) as directory:
            info = directory.stat()
            if (info.st_dev, info.st_ino) != identity:
                raise UltraStateError("ephemeral root identity changed; evidence preserved")
            generations = {entry["name"]: entry for entry in self._ephemeral_generations}
            root_files = self._ephemeral_root_files
            names = directory.names(len(generations) + len(root_files))
            if not names <= set(generations) | set(root_files):
                raise UltraStateError("ephemeral root contains unowned entries; evidence preserved")
            opened = []
            try:
                for name in names & set(root_files):
                    value = directory.stat(name)
                    _regular(value)
                    if (value.st_dev, value.st_ino) != root_files[name]:
                        raise UltraStateError("ephemeral file identity changed; evidence preserved")
                for name in names & set(generations):
                    record = generations[name]
                    gen = directory.child(name)
                    opened.append(gen)
                    value = gen.stat()
                    if (value.st_dev, value.st_ino) != record["identity"]:
                        raise UltraStateError("ephemeral generation identity changed; evidence preserved")
                    allowed = set(record["files"]) | ({"blobs"} if record["blobs_identity"] is not None else set())
                    actual = gen.names(len(allowed))
                    if not actual <= allowed:
                        raise UltraStateError("ephemeral generation contains unowned entries; evidence preserved")
                    for filename in actual & set(record["files"]):
                        value = gen.stat(filename); _regular(value)
                        if (value.st_dev, value.st_ino) != record["files"][filename]:
                            raise UltraStateError("ephemeral metadata identity changed; evidence preserved")
                    if "blobs" in actual:
                        blobs = gen.child("blobs"); opened.append(blobs)
                        value = blobs.stat()
                        if (value.st_dev, value.st_ino) != record["blobs_identity"]:
                            raise UltraStateError("ephemeral blob directory identity changed; evidence preserved")
                        actual_blobs = blobs.names(len(record["blobs"]))
                        if not actual_blobs <= set(record["blobs"]):
                            raise UltraStateError("ephemeral blob directory contains unowned entries; evidence preserved")
                        for filename in actual_blobs:
                            value = blobs.stat(filename); _regular(value)
                            if (value.st_dev, value.st_ino) != record["blobs"][filename]:
                                raise UltraStateError("ephemeral blob identity changed; evidence preserved")
                        record["open_blobs"] = blobs
                    record["open_generation"] = gen
                # Nothing above unlinks or adopts external files.
                if self._lock_fd is not None:
                    os.close(self._lock_fd); self._lock_fd = None
                for name in names & set(generations):
                    record = generations[name]; gen = record["open_generation"]
                    blobs = record.get("open_blobs")
                    if blobs is not None:
                        for filename, owned_identity in record["blobs"].items():
                            self._ephemeral_unlink(blobs, filename, owned_identity)
                        self._ephemeral_unlink(gen, "blobs", record["blobs_identity"], directory=True)
                    for filename, owned_identity in record["files"].items():
                        self._ephemeral_unlink(gen, filename, owned_identity)
                    self._ephemeral_unlink(directory, name, record["identity"], directory=True)
                for name, owned_identity in root_files.items():
                    self._ephemeral_unlink(directory, name, owned_identity)
                self.retry_disk_commits()
                for key, lease in tuple(self._spill_leases.items()):
                    lease.release(); self._spill_leases.pop(key, None)
                if self._directory is not None: self._directory.close()
                self._closed = True
            finally:
                for handle in reversed(opened): handle.close()
        with _Directory.root(root.parent) as parent:
            self._ephemeral_unlink(parent, root.name, identity, directory=True)
        if root.exists():
            raise UltraStateError("ephemeral cleanup incomplete; evidence preserved")
        self._retire_authenticated_prefix_guard()

    def _guard_ephemeral_unlink(self, parent, name, identity, *, directory=False):
        guard = getattr(self, "_authenticated_prefix_unlink_guard", None)
        if guard is None: return
        # Additional refusal only. The original fixed paths, full inventory
        # preflight, inode checks and quota retirement below are never skipped.
        from .authenticated_prefix_index import _require_unlink_guard
        _require_unlink_guard(self, guard).before(parent, name, identity, directory=directory)

    def _ephemeral_unlink(self, parent, name, identity, *, directory=False):
        operation = parent.rmdir_owned if directory else parent.unlink_owned
        if getattr(self, "_authenticated_prefix_unlink_guard", None) is None:
            return operation(name, identity)
        return operation(name, identity, _before_unlink=lambda:
            self._guard_ephemeral_unlink(parent, name, identity, directory=directory))

    def _retire_authenticated_prefix_guard(self):
        guard = getattr(self, "_authenticated_prefix_unlink_guard", None)
        if guard is None: return
        from .authenticated_prefix_index import _retire_unlink_guard
        _retire_unlink_guard(self, guard)

    def _reserve(self, size, operation, *, override=None):
        callback = self.reserve if override is None else override
        if callback is not None and not callable(callback):
            raise UltraStateError("resource reservation hook must be callable")
        return nullcontext() if callback is None else callback(size, operation)

    def _reserve_optional_prefix_read(self, size, operation, policy):
        if getattr(self, "_issued_prefix_read_geometry", None) is None:
            raise UltraStateError("optional prefix RAM admission needs an issued signed lazy read")
        from .offload import _optional_prefix_ladder_reserve
        # Choose at the original grant, not before the preceding descriptor,
        # tensor-custody or policy callbacks have run.
        override = _optional_prefix_ladder_reserve(policy, self.reserve)
        return (self._reserve(size, operation) if override is None
            else self._reserve(size, operation, override=override))

    @contextmanager
    def _locked(self):
        with self._thread_lock:
            if self._closed:
                raise UltraStateError("state store is closed")
            if self._read_only:
                self._assert_owner()
                yield
                return
            depth = getattr(self._lock_depth, "value", 0)
            if not depth:
                if fcntl is not None:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
                else:
                    os.lseek(self._lock_fd, 0, os.SEEK_SET)
                    msvcrt.locking(self._lock_fd, msvcrt.LK_LOCK, 1)
            self._lock_depth.value = depth + 1
            try:
                self._assert_owner()
                yield
            finally:
                self._lock_depth.value = depth
                if not depth:
                    if fcntl is not None:
                        fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                    else:
                        os.lseek(self._lock_fd, 0, os.SEEK_SET)
                        msvcrt.locking(self._lock_fd, msvcrt.LK_UNLCK, 1)

    def _read_metadata(self, directory, name, maximum, *, _known=None, _record_depth=False):
        descriptor = directory.open(name)
        try:
            size = os.fstat(descriptor).st_size
            if size > maximum:
                raise UltraStateBudgetError("metadata exceeds its configured byte budget")
            with self._reserve(size * 32 + min(size, self.chunk_bytes) + 4096, "Ultra metadata parse admission"):
                encoded = bytearray()
                while len(encoded) < size:
                    chunk = os.read(descriptor, min(self.chunk_bytes, size - len(encoded)))
                    if not chunk:
                        raise UltraStateError("metadata was truncated while reading")
                    encoded.extend(chunk)
                if os.read(descriptor, 1):
                    raise UltraStateError("metadata grew while reading")
                raw = bytes(encoded)
                if _known is None and not _record_depth:
                    return _json(raw, self.max_depth), raw
                # Inspect the current parser/depth only after the original
                # reservation and file callbacks, not before entering them.
                parser, depth = _json, self.max_depth
                stock_parser = (parser is _ORIGINAL_JSON and json.loads is _ORIGINAL_JSON_LOADS
                                and _canonical is _ORIGINAL_CANONICAL and _pairs is _ORIGINAL_PAIRS)
                if _known is not None and stock_parser and depth == _known[3] and raw == _known[0]:
                    return _MATCHED_MANIFEST, raw
                parsed = parser(raw, depth)
                if _record_depth:
                    return parsed, raw, depth if stock_parser else None
                return parsed, raw
        finally:
            os.close(descriptor)

    @contextmanager
    def _reading_immutable_generation(self):
        # Generations are never rewritten/GC'd by this store. Paged reads need
        # no CURRENT writer lock, and must not deadlock when a lazy reference
        # from another handle of this same store is re-saved under that lock.
        # Own an independent directory descriptor so closing the store cannot
        # invalidate a page stream already in flight. Do not take another
        # handle's writer mutex while the destination writer lock is held.
        if self._closed:
            raise UltraStateError("state store is closed")
        with _Directory.root(self.root) as directory:
            self._assert_owner(directory)
            yield directory

    def _assert_owner(self, directory=None):
        value, _raw = self._read_metadata(self._directory if directory is None else directory, "OWNER.json", 4096)
        if (type(value) is not dict or type(value.get("version")) is not int
                or value != {"format": _OWNER_FORMAT, "version": VERSION, "owner": self.owner_scope}):
            raise UltraStateError("state store belongs to a foreign owner or version")

    def _write_file(self, directory, name, data, owned=None):
        spill = self._file_spill(directory, name, len(data))
        descriptor = None
        try:
            descriptor = directory.open(name, create=True, writable=True)
            info = os.fstat(descriptor)
            self._journal_file(directory, name, (info.st_dev, info.st_ino))
            if owned is not None:
                owned[name] = (info.st_dev, info.st_ino)
            self._track_spill(spill, directory, name, info)
            view = memoryview(data)
            for start in range(0, len(view), self.chunk_bytes):
                chunk = view[start:start + self.chunk_bytes]
                while chunk:
                    written = os.write(descriptor, chunk)
                    if written <= 0:
                        raise OSError("state write made no progress")
                    chunk = chunk[written:]
            os.fsync(descriptor)
            self._commit_spill(spill, directory, name, info)
        finally:
            if descriptor is not None: os.close(descriptor)
            elif spill is not None: spill.release()

    def _preflight(self, snapshot):
        active, count, estimate = set(), 0, 1024
        def walk(value, depth):
            nonlocal count, estimate
            count += 1
            if count > self.max_nodes or depth > self.max_depth:
                raise UltraStateBudgetError("snapshot exceeds configured node/depth bounds")
            estimate += 64
            kind = type(value)
            if kind in (list, tuple, dict):
                if id(value) in active:
                    raise UltraStateError("snapshot contains a reference cycle")
                active.add(id(value))
                try:
                    if kind is dict:
                        for key, item in value.items():
                            if type(key) is not str:
                                raise UltraStateError("snapshot dictionary keys must be strings")
                            if len(key) > self.metadata_budget_bytes:
                                raise UltraStateBudgetError("snapshot key exceeds metadata admission")
                            estimate += len(key) * 12 + 16
                            walk(item, depth + 1)
                    else:
                        for item in value:
                            walk(item, depth + 1)
                finally:
                    active.remove(id(value))
            elif kind in (bytes, VerifiedBlob, ByteSource):
                size = len(value) if kind is bytes else value.size
                if size > self.payload_budget_bytes:
                    raise UltraStateBudgetError("snapshot byte leaf exceeds payload admission")
                if kind is VerifiedBlob and value.pointer.owner_scope != self.owner_scope:
                    raise UltraStateError("snapshot byte reference belongs to a foreign owner")
                estimate += 192
            elif kind is str:
                if len(value) > self.metadata_budget_bytes:
                    raise UltraStateBudgetError("snapshot string exceeds metadata admission")
                estimate += len(value) * 12
            elif kind is int:
                if value.bit_length() > _MAX_INTEGER_DIGITS * 4 or len(str(value).lstrip("-")) > _MAX_INTEGER_DIGITS:
                    raise UltraStateBudgetError("snapshot integer exceeds bounded encoding")
                estimate += len(str(value))
            elif kind is float:
                if not math.isfinite(value):
                    raise UltraStateError("snapshot floating values must be finite")
            elif value is not None and kind is not bool:
                raise UltraStateError("snapshot contains an unsupported/executable value")
        walk(snapshot, 0)
        return count, min(estimate, self.metadata_budget_bytes)

    def _encode(self, snapshot):
        sources, count, active = {}, 0, set()
        def walk(value, depth):
            nonlocal count
            count += 1
            if count > self.max_nodes or depth > self.max_depth:
                raise UltraStateBudgetError("snapshot changed beyond admitted node/depth bounds")
            kind = type(value)
            if kind in (dict, list, tuple):
                if id(value) in active:
                    raise UltraStateError("snapshot changed into a reference cycle")
                active.add(id(value))
                try:
                    if kind is dict:
                        if any(type(key) is not str for key in value):
                            raise UltraStateError("snapshot dictionary keys must be strings")
                        if any(len(key) > self.metadata_budget_bytes for key in value):
                            raise UltraStateBudgetError("snapshot key exceeds metadata admission")
                        return ["d", [[key, walk(item, depth + 1)] for key, item in value.items()]]
                    return ["l" if kind is list else "t", [walk(item, depth + 1) for item in value]]
                finally:
                    active.remove(id(value))
            if kind in (bytes, VerifiedBlob, ByteSource):
                if kind is bytes:
                    checksum = hashlib.sha256()
                    view = memoryview(value)
                    for start in range(0, len(view), self.chunk_bytes):
                        checksum.update(view[start:start + self.chunk_bytes])
                    digest, size = checksum.hexdigest(), len(value)
                elif kind is VerifiedBlob:
                    if value.pointer.owner_scope != self.owner_scope:
                        raise UltraStateError("snapshot byte reference belongs to a foreign owner")
                    digest, size = value.sha256, value.size
                else:
                    if value.size > self.payload_budget_bytes:
                        raise UltraStateBudgetError("snapshot byte leaf exceeds payload admission")
                    checksum = hashlib.sha256()
                    for chunk in value._chunks(self.chunk_bytes): checksum.update(chunk)
                    digest, size = checksum.hexdigest(), value.size
                if size > self.payload_budget_bytes:
                    raise UltraStateBudgetError("snapshot byte leaf exceeds payload admission")
                if digest not in sources:
                    sources[digest] = (size, value)
                elif sources[digest][0] != size:
                    raise UltraStateError("conflicting checksum-addressed blob lengths")
                return ["x", digest]
            if value is None: return ["n"]
            if kind is bool: return ["b", value]
            if kind is int:
                if value.bit_length() > _MAX_INTEGER_DIGITS * 4 or len(str(value).lstrip("-")) > _MAX_INTEGER_DIGITS:
                    raise UltraStateBudgetError("snapshot integer exceeds bounded encoding")
                return ["i", str(value)]
            if kind is float:
                if not math.isfinite(value): raise UltraStateError("snapshot floating values must be finite")
                return ["f", value]
            if kind is str:
                if len(value) > self.metadata_budget_bytes:
                    raise UltraStateBudgetError("snapshot string exceeds metadata admission")
                return ["s", value]
            raise UltraStateError("snapshot changed to an unsupported value")
        try:
            tree = walk(snapshot, 0)
        finally:
            # A recursive nested function closes over its own cell. Leaving
            # that cycle alive holds `sources`, including mmap-backed
            # ByteSource inputs, until a later cyclic GC pass. The returned
            # source dict is still held by save through the actual write.
            walk = None
        total = sum(size for size, _source in sources.values())
        if total > self.payload_budget_bytes:
            raise UltraStateBudgetError("snapshot unique payload exceeds configured byte admission")
        return tree, sources, count, total

    def _current(self):
        try:
            value, _raw = self._read_metadata(self._directory, "CURRENT", 4096)
        except FileNotFoundError:
            return None
        pointer = StatePointer.from_record(value)
        if pointer.owner_scope != self.owner_scope:
            raise UltraStateError("current state pointer belongs to a foreign owner")
        return pointer

    def current_pointer(self):
        with self._locked():
            return self._current()

    def recover_current(self, pointer):
        """Recover a convenience pointer from a verified external authority.

        Complete brain.json/import owns the commit fate, not this file. Verify
        the exact immutable generation first; no payload is created/replayed,
        and advanced uncommitted generations are neither adopted nor deleted.
        The caller must pass its committed parent pointer explicitly.
        """
        if self._read_only: raise UltraStateError("immutable state readers cannot publish a convenience pointer")
        if type(pointer) is dict: pointer = StatePointer.from_record(pointer)
        if type(pointer) is not StatePointer or pointer.owner_scope != self.owner_scope:
            raise UltraStateError("recovered current pointer belongs to another allocation owner")
        with self._locked():
            with self._directory.child(pointer.generation) as generation:
                metadata_bytes = generation.stat("manifest.json").st_size
            if metadata_bytes > self.metadata_budget_bytes:
                raise UltraStateBudgetError("recovered generation metadata exceeds its explicit byte admission")
            with self._reserve(metadata_bytes * 40 + self.chunk_bytes * 4 + 65536,
                    "Ultra recovered pointer immutable source and final CAS scratch"):
                state, inventory = self.load(pointer, lazy=True), {}
                def collect(value):
                    if type(value) is VerifiedBlob:
                        inventory[value.sha256] = value.size
                    elif type(value) is dict:
                        for item in value.values(): collect(item)
                    elif type(value) in (list, tuple):
                        for item in value: collect(item)
                collect(state)
                previous = self._current()
                before = self._recovery_signature(pointer, inventory)
                if previous == pointer:
                    return {"recovered": False, "pointer": pointer.record(), "payloadReplayed": False}
                name, owned, published = "recover-" + uuid.uuid4().hex + ".tmp", {}, False
                try:
                    self._write_file(self._directory, name, _canonical(pointer.record()), owned)
                    self._directory.fsync()
                    if self._current() != previous:
                        raise UltraStateError("current pointer changed during recovery")
                    if self._recovery_signature(pointer, inventory) != before:
                        raise UltraStateError("recovered immutable generation changed before pointer publication")
                    try:
                        self._publish_pointer(name)
                    except BaseException as error:
                        try: installed = self._current()
                        except BaseException:
                            published = True
                            raise UltraStateCommitUncertain(pointer) from error
                        if installed == pointer:
                            published = True
                            raise UltraStateCommitUncertain(pointer) from error
                        raise
                    published = True
                    try: self._directory.fsync()
                    except BaseException as error: raise UltraStateCommitUncertain(pointer) from error
                    return {"recovered": True, "pointer": pointer.record(), "payloadReplayed": False}
                finally:
                    if not published and name in owned:
                        self._directory.unlink_owned(name, owned[name])

    def _recovery_signature(self, pointer, inventory):
        """Pre-admitted, callback-free exact source check just before rename."""
        def file(directory, name, *, expected=None, size=None, metadata=False):
            descriptor = directory.open(name)
            try:
                info, digest, raw = os.fstat(descriptor), hashlib.sha256(), bytearray()
                if size is not None and info.st_size != size:
                    raise UltraStateError("recovered generation source length changed")
                if metadata and info.st_size > 4096:
                    raise UltraStateError("recovered native owner marker is oversized")
                while True:
                    block = os.read(descriptor, min(65536, self.chunk_bytes))
                    if not block: break
                    digest.update(block)
                    if metadata: raw.extend(block)
                after = os.fstat(descriptor)
                identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
                if identity(after) != identity(info) or identity(directory.stat(name)) != identity(info):
                    raise UltraStateError("recovered generation source identity changed while reading")
                if expected is not None and digest.hexdigest() != expected:
                    raise UltraStateError("recovered immutable generation source checksum changed")
                return identity(info), digest.digest(), (_json(bytes(raw), 16) if metadata else None)
            finally: os.close(descriptor)
        owner = file(self._directory, "OWNER.json", metadata=True)
        if owner[2] != {"format": _OWNER_FORMAT, "version": VERSION, "owner": self.owner_scope}:
            raise UltraStateError("recovered generation store owner changed")
        with self._directory.child(pointer.generation) as generation:
            if generation.names(3) != {"generation.json", "manifest.json", "blobs"}:
                raise UltraStateError("recovered generation directory closure changed")
            marker = file(generation, "generation.json", metadata=True)
            if marker[2] != {"format": _GENERATION_FORMAT, "version": VERSION, "owner": self.owner_scope,
                    "generation": pointer.generation, "revision": pointer.revision}:
                raise UltraStateError("recovered generation owner marker changed")
            manifest = file(generation, "manifest.json", expected=pointer.manifest_sha256)
            with generation.child("blobs") as blobs:
                if blobs.names(len(inventory)) != {digest + ".bin" for digest in inventory}:
                    raise UltraStateError("recovered generation blob closure changed")
                signatures = tuple((digest, file(blobs, digest + ".bin", expected=digest, size=size)[:2])
                    for digest, size in sorted(inventory.items()))
        return owner[:2], marker[:2], manifest[:2], signatures

    def _write_blob(self, directory, digest, source, size, owned):
        spill = self._file_spill(directory, digest + ".bin", size)
        descriptor = None
        try:
            descriptor = directory.open(digest + ".bin", create=True, writable=True)
            info = os.fstat(descriptor)
            owned[digest + ".bin"] = (info.st_dev, info.st_ino)
            self._track_spill(spill, directory, digest + ".bin", info)
            checksum, written_total = hashlib.sha256(), 0
            if type(source) is VerifiedBlob:
                chunks = source.iter_chunks()
            elif type(source) is ByteSource:
                chunks = source._chunks(self.chunk_bytes)
            else:
                view = memoryview(source)
                chunks = (view[start:start + self.chunk_bytes] for start in range(0, len(view), self.chunk_bytes))
            try:
                for part in chunks:
                    for start in range(0, len(part), self.chunk_bytes):
                        chunk = memoryview(part)[start:start + self.chunk_bytes]
                        checksum.update(chunk)
                        written_total += len(chunk)
                        while chunk:
                            written = os.write(descriptor, chunk)
                            if written <= 0: raise OSError("blob write made no progress")
                            chunk = chunk[written:]
                if written_total != size or checksum.hexdigest() != digest:
                    raise UltraStateError("saved blob does not match its admitted digest/length")
                os.fsync(descriptor)
                self._commit_spill(spill, directory, digest + ".bin", info)
            finally:
                close = getattr(chunks, "close", None)
                if callable(close): close()
        finally:
            if descriptor is not None: os.close(descriptor)
            elif spill is not None: spill.release()

    def _publish_pointer(self, name):
        self._directory.replace(name, "CURRENT")
        info = self._directory.stat("CURRENT")
        self._journal_file(self._directory, "CURRENT", (info.st_dev, info.st_ino))
        files = getattr(self, "_ephemeral_root_files", None)
        if files is not None: files.pop(name, None)
        identity = info.st_dev, info.st_ino
        spill = self._spill_leases.get(identity)
        if spill is not None:
            self._pending_disk_commits[identity] = (spill, self.root / "CURRENT")
            self._commit_spill(spill, self._directory, "CURRENT", info)

    def save(self, snapshot, revision, *, validate_source=None):
        if self._read_only: raise UltraStateError("immutable state readers cannot save a generation")
        """Publish a closed snapshot, optionally checking its fenced source.

        ``validate_source`` is a trusted host-only guard, never stored metadata.
        It must raise if the source changed. The guard runs after the final
        file-admission/write callback and immediately before pointer publication;
        callers using borrowed byte streams retain their own fences throughout.
        """
        _int(revision, "revision")
        if validate_source is not None and not callable(validate_source):
            raise TypeError("state source validator must be callable")
        _count, estimate = self._preflight(snapshot)
        with self._reserve(estimate * 32 + self.chunk_bytes + 4096, "Ultra snapshot metadata encoding"):
            tree, sources, count, total = self._encode(snapshot)
            transfer = max([self.chunk_bytes, *(value.store.chunk_bytes
                for _size, value in sources.values() if type(value) is VerifiedBlob)])
            with self._locked(), self._reserve(4 * transfer + 4096, "Ultra checkpoint bounded transfer scratch"):
                previous = self._current()
                if previous is not None and revision <= previous.revision:
                    raise UltraStateError("new checkpoint revision must advance the durable owner revision")
                generation = "gen-" + uuid.uuid4().hex
                marker = {"format": _GENERATION_FORMAT, "version": VERSION, "owner": self.owner_scope,
                    "generation": generation, "revision": revision}
                manifest = {"format": FORMAT, "version": VERSION, "owner": self.owner_scope,
                    "generation": generation, "revision": revision, "payloadBytes": total, "nodeCount": count,
                    "blobs": [{"sha256": digest, "size": sources[digest][0]} for digest in sorted(sources)], "tree": tree}
                encoded = _canonical_bounded(manifest, self.metadata_budget_bytes)
                if len(encoded) > self.metadata_budget_bytes:
                    raise UltraStateBudgetError("encoded snapshot metadata exceeds configured byte admission")
                pointer = StatePointer(self.owner_scope, generation, revision, hashlib.sha256(encoded).hexdigest())
                gen = self._directory.child(generation, create=True)
                generation_info = gen.stat()
                generation_identity = generation_info.st_dev, generation_info.st_ino
                owned, blob_owned, blobs, blob_identity, pointer_owned = {}, {}, None, None, {}
                journal = None
                if getattr(self, "_ephemeral_generations", None) is not None:
                    journal = dict(name=generation, identity=generation_identity, files=owned, blobs=blob_owned, blobs_identity=None)
                    self._ephemeral_generations.append(journal)
                temporary = "current-" + uuid.uuid4().hex + ".tmp"
                published = False
                try:
                    self._write_file(gen, "generation.json", _canonical(marker), owned)
                    blobs = gen.child("blobs", create=True)
                    info = blobs.stat(); blob_identity = info.st_dev, info.st_ino
                    if journal is not None: journal["blobs_identity"] = blob_identity
                    for digest, (size, source) in sources.items():
                        self._write_blob(blobs, digest, source, size, blob_owned)
                    blobs.fsync()
                    self._write_file(gen, "manifest.json", encoded, owned)
                    gen.fsync()
                    self._directory.fsync()
                    if self._current() != previous:
                        raise UltraStateError("durable current pointer changed outside the owner transaction")
                    self._write_file(self._directory, temporary, _canonical(pointer.record()), pointer_owned)
                    # _publish_pointer begins with the callback-free rename.
                    # Do not put admission, binding or write callbacks between
                    # this final source CAS and that authoritative replacement.
                    if validate_source is not None:
                        validate_source()
                    try:
                        self._publish_pointer(temporary)
                    except BaseException as error:
                        # A transport/filesystem can lose acknowledgement after
                        # rename. Never delete a generation CURRENT may own.
                        try:
                            installed = self._current()
                        except BaseException:
                            published = True
                            raise UltraStateCommitUncertain(pointer) from error
                        if installed == pointer:
                            published = True
                            raise UltraStateCommitUncertain(pointer) from error
                        raise
                    published = True
                    try:
                        self._directory.fsync()
                    except OSError as error:
                        raise UltraStateCommitUncertain(pointer) from error
                    return pointer
                finally:
                    if not published:
                        for name, identity in pointer_owned.items():
                            self._directory.unlink_owned(name, identity)
                        if blobs is not None:
                            for name, identity in blob_owned.items():
                                blobs.unlink_owned(name, identity)
                        for name, identity in owned.items():
                            gen.unlink_owned(name, identity)
                        if blob_identity is not None:
                            gen.rmdir_owned("blobs", blob_identity)
                    if blobs is not None: blobs.close()
                    gen.close()
                    if not published:
                        self._directory.rmdir_owned(generation, generation_identity)

    @contextmanager
    def _generation_directories(self, pointer, *, root_directory=None):
        if type(pointer) is not StatePointer or pointer.owner_scope != self.owner_scope:
            raise UltraStateError("checkpoint pointer belongs to a foreign owner")
        root = self._directory if root_directory is None else root_directory
        with root.child(pointer.generation) as generation:
            self._assert_generation(generation, pointer)
            with generation.child("blobs") as blobs:
                yield generation, blobs

    def _assert_generation(self, generation, pointer):
        if generation.names(3) != {"generation.json", "manifest.json", "blobs"}:
            raise UltraStateError("generation directory closure is incomplete")
        marker, _raw = self._read_metadata(generation, "generation.json", 4096)
        if (type(marker) is not dict or set(marker) != _MARKER_FIELDS
                or type(marker.get("version")) is not int or type(marker.get("revision")) is not int
                or marker != {"format": _GENERATION_FORMAT, "version": VERSION, "owner": self.owner_scope,
                    "generation": pointer.generation, "revision": pointer.revision}):
            raise UltraStateError("generation owner/revision marker is invalid")

    def _decode(self, node, blobs, *, build, seen, counter, depth=0):
        counter[0] += 1
        if counter[0] > self.max_nodes or depth > self.max_depth:
            raise UltraStateBudgetError("stored tree exceeds configured node/depth bounds")
        if type(node) is not list or not node or type(node[0]) is not str:
            raise UltraStateError("stored tree node/tag is invalid")
        tag = node[0]
        if tag == "n":
            if len(node) != 1: raise UltraStateError("null node has unknown fields")
            return None
        if len(node) != 2:
            raise UltraStateError("stored tree node has unknown fields")
        value = node[1]
        if tag in ("d", "l", "t"):
            if type(value) is not list: raise UltraStateError("container node is invalid")
            if tag == "d":
                output, keys = {}, set()
                for entry in value:
                    if type(entry) is not list or len(entry) != 2 or type(entry[0]) is not str or entry[0] in keys:
                        raise UltraStateError("dictionary node has invalid/duplicate keys")
                    keys.add(entry[0])
                    item = self._decode(entry[1], blobs, build=build, seen=seen, counter=counter, depth=depth + 1)
                    if build: output[entry[0]] = item
                return output if build else None
            output = [self._decode(item, blobs, build=build, seen=seen, counter=counter, depth=depth + 1) for item in value]
            return (tuple(output) if tag == "t" else output) if build else None
        if tag == "x":
            _digest(value)
            if value not in blobs: raise UltraStateError("tree references a blob outside the closed inventory")
            seen.add(value)
            return blobs[value] if build else None
        if tag == "s" and type(value) is str: return value if build else None
        if tag == "b" and type(value) is bool: return value if build else None
        if tag == "f" and type(value) is float and math.isfinite(value): return value if build else None
        if tag == "i" and type(value) is str and len(value.lstrip("-")) <= _MAX_INTEGER_DIGITS:
            if re.fullmatch(r"0|-?[1-9][0-9]*", value) is not None: return int(value) if build else None
        raise UltraStateError("stored tree has an unknown tag or invalid scalar")

    def _admitted_read_geometry(self):
        span, budget = self.chunk_bytes, self.metadata_budget_bytes
        sealed = getattr(self, "_issued_prefix_read_geometry", None)
        if sealed is not None and (type(span) is not int or type(budget) is not int or (span, budget) != sealed):
            raise UltraStateError("signed Store read geometry changed")
        return span, budget

    def _require_admitted_read_geometry(self, expected):
        if self._admitted_read_geometry() != expected:
            raise UltraStateError("Store read geometry changed after admission")

    def _verify_blob(self, blobs, pointer, digest, size, *, _verified_source=None):
        geometry = self._admitted_read_geometry()
        span, _budget = geometry
        if _verified_source is not None: _verified_source.prepare_blob(self, pointer, digest, size)
        descriptor = blobs.open(digest + ".bin")
        try:
            before = os.fstat(descriptor)
            if os.fstat(descriptor).st_size != size:
                raise UltraStateError("blob length does not match its closed inventory")
            accelerated = acceleration_enabled()
            if accelerated and 0 < size <= span:
                # One actual descriptor chunk is the entire file. Its
                # freshly computed page digest also proves the closed blob.
                checksum = None
                hashes = (hashlib.sha256(self._read_exact(descriptor, size)).hexdigest(),)
            else:
                if (accelerated and size >= 32 * 1024 * 1024 and (span in (65536, 1024 * 1024)
                        or span == 256 * 1024 and getattr(self, "_issued_prefix_read_geometry", None) == geometry)
                        and type(self) is UltraStateStore
                        and type(blobs) is _Directory and self._read_exact is _ORIGINAL_READ_EXACT
                        and hashlib.sha256 is _ORIGINAL_SHA256 and os.read is _ORIGINAL_OS_READ):
                    from .checkpoint_read_ahead import checkpoint_read_ahead
                    with checkpoint_read_ahead(self, descriptor, size, span, permitted=True,
                            verified_source=_verified_source) as ahead:
                        checksum, hashes = self._hash_blob_pages(descriptor, size, ahead, span=span)
                    if ahead is not None and not ahead.unchanged():
                        # Do not accept a mixture of earlier positional data
                        # and a changed current descriptor. The unreturned
                        # read-only verification reverts to one literal pass.
                        os.lseek(descriptor, 0, os.SEEK_SET)
                        checksum, hashes = self._hash_blob_pages(descriptor, size, span=span)
                else:
                    checksum, hashes = self._hash_blob_pages(descriptor, size, span=span)
            if os.read(descriptor, 1) or (hashes[0] if checksum is None else checksum.hexdigest()) != digest:
                raise UltraStateError("blob digest or trailing length is invalid")
            self._require_admitted_read_geometry(geometry)
            result = VerifiedBlob(self, pointer, digest, size, tuple(hashes))
            if _verified_source is not None:
                _verified_source.record_blob(self, pointer, digest, descriptor,
                    (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns), result)
            return result
        finally:
            os.close(descriptor)

    def _hash_blob_pages(self, descriptor, size, ahead=None, *, span=None):
        if span is None: span, _budget = self._admitted_read_geometry()
        checksum, hashes, remaining = hashlib.sha256(), [], size
        while remaining:
            count = min(remaining, span)
            ready = (None if ahead is None or self._read_exact is not _ORIGINAL_READ_EXACT
                else ahead.take(size - remaining, count))
            if ready is None:
                chunk = self._read_exact(descriptor, count)
                page_hash = None
            else:
                chunk, page_hash = ready
            remaining -= count
            if ahead is not None:
                ahead.offer(size - remaining)
            checksum.update(chunk)
            hashes.append(hashlib.sha256(chunk).hexdigest() if page_hash is None else page_hash)
        return checksum, hashes

    @staticmethod
    def _read_exact(descriptor, count):
        if count <= 0:
            return b""
        # A regular-file read commonly returns the whole immutable chunk.
        # Only assemble a buffer when the original descriptor read is short.
        if acceleration_enabled():
            first = os.read(descriptor, count)
            if len(first) == count:
                return first
            if not first:
                raise UltraStateError("blob was truncated while reading")
            result = bytearray(first)
            del first
        else:
            result = bytearray()
        while len(result) < count:
            chunk = os.read(descriptor, count - len(result))
            if not chunk: raise UltraStateError("blob was truncated while reading")
            result.extend(chunk)
        return bytes(result)

    def _blob_chunks(self, blob, *, _closed_manifest=None):
        span, budget = self._admitted_read_geometry()
        with self._reading_immutable_generation() as root:
            with self._generation_directories(blob.pointer, root_directory=root) as (generation, blobs):
                reader = self._read_metadata
                if _closed_manifest is not None and getattr(reader, "__func__", None) is _ORIGINAL_READ_METADATA:
                    manifest, raw = reader(generation, "manifest.json", budget, _known=_closed_manifest)
                else:
                    manifest, raw = reader(generation, "manifest.json", budget)
                if hashlib.sha256(raw).hexdigest() != blob.pointer.manifest_sha256:
                    raise UltraStateError("verified blob manifest changed")
                if manifest is _MATCHED_MANIFEST and _closed_manifest is not None and raw == _closed_manifest[0]:
                    # Only eager load owns this already authenticated manifest
                    # inventory. The matching fresh descriptor bytes are still
                    # hashed, and the complete current names still checked.
                    inventory, names = _closed_manifest[1:3]
                else:
                    if type(manifest) is not dict or type(manifest.get("blobs")) is not list:
                        raise UltraStateError("verified blob inventory changed")
                    inventory = {}
                    for entry in manifest["blobs"]:
                        if type(entry) is not dict or set(entry) != {"sha256", "size"}:
                            raise UltraStateError("verified blob inventory entry changed")
                        digest = _digest(entry["sha256"])
                        if digest in inventory:
                            raise UltraStateError("verified blob inventory contains duplicate entries")
                        inventory[digest] = _int(entry["size"], "verified blob inventory length")
                    names = {key + ".bin" for key in inventory}
                if inventory.get(blob.sha256) != blob.size or blobs.names(len(inventory)) != names:
                    raise UltraStateError("verified blob inventory closure changed")
                yield from self._read_bound_blob(blobs, blob, span)

    def _read_bound_blob(self, blobs, blob, span, *, _held_descriptor=None):
        descriptor = blobs.open(blob.sha256 + ".bin") if _held_descriptor is None else _held_descriptor
        try:
            if os.fstat(descriptor).st_size != blob.size:
                raise UltraStateError("verified blob length changed")
            remaining = blob.size
            for expected in blob.chunk_hashes:
                chunk = self._read_exact(descriptor, min(remaining, span))
                if hashlib.sha256(chunk).hexdigest() != expected:
                    raise UltraStateError("verified blob page changed before admission")
                remaining -= len(chunk)
                yield chunk
            if remaining or os.read(descriptor, 1):
                raise UltraStateError("verified blob page inventory changed")
        finally:
            if _held_descriptor is None:
                os.close(descriptor)

    @contextmanager
    def _held_packed_pages(self, pointer, pages, *, _ahead=None):
        """Stage demanded leaves in one owned, immutable packed batch (TensorFold FSR)."""
        owned = getattr(self, "_ephemeral_generations", ())
        if (os.name != "posix" or self._closed or type(pointer) is not StatePointer
                or pointer.owner_scope != self.owner_scope or len(owned) != 1
                or owned[0]["name"] != pointer.generation):
            raise UltraStateError("packed batch does not own an immutable POSIX generation")
        geometry = self._admitted_read_geometry()
        span, budget = geometry
        with _Directory.root(self.root) as root, root.child(pointer.generation) as generation:
            with generation.child("blobs") as blobs:
                def stamp(info):
                    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
                            info.st_size, info.st_mtime_ns, info.st_ctime_ns)

                def witness():
                    return (stamp(root.path.lstat()), stamp(root.stat("OWNER.json")),
                            stamp(root.stat(pointer.generation)), stamp(generation.stat("generation.json")),
                            stamp(generation.stat("manifest.json")), stamp(generation.stat("blobs")))

                stable = witness()
                if (stable[0] != stamp(root.stat()) or stable[2] != stamp(generation.stat())
                        or stable[5] != stamp(blobs.stat())):
                    raise UltraStateError("packed batch directory ownership changed")
                self._assert_owner(root)
                self._assert_generation(generation, pointer)
                manifest, raw = self._read_metadata(generation, "manifest.json", budget)
                if hashlib.sha256(raw).hexdigest() != pointer.manifest_sha256:
                    raise UltraStateError("verified packed batch manifest changed")
                entries = manifest.get("blobs") if type(manifest) is dict else None
                if (type(entries) is not list or len(entries) != len(pages)
                        or {key + ".bin" for key in pages} != blobs.names(len(pages))):
                    raise UltraStateError("verified packed batch inventory closure changed")
                seen = set()
                for entry in entries:
                    if type(entry) is not dict or set(entry) != {"sha256", "size"}:
                        raise UltraStateError("verified packed batch inventory entry changed")
                    key = _digest(entry["sha256"])
                    if key in seen or key not in pages or pages[key].size != _int(entry["size"], "packed page size"):
                        raise UltraStateError("verified packed batch inventory entry changed")
                    seen.add(key)
                del seen, entries, manifest, raw
                prepared, advised = None, False

                def read(blob):
                    nonlocal prepared, advised
                    if (self._closed or blob.store is not self or blob.pointer != pointer
                            or blob.sha256 not in pages or pages[blob.sha256].blob is not blob):
                        raise UltraStateError("verified packed batch leaf binding changed")
                    self._require_admitted_read_geometry(geometry)
                    if witness() != stable:
                        raise UltraStateError("verified packed batch changed before page admission")
                    descriptor = None
                    if _ahead is not None:
                        if blob is _ahead[0] and prepared is None:
                            next_blob = _ahead[1]
                            if (next_blob.store is self and next_blob.pointer == pointer
                                    and next_blob.sha256 in pages and pages[next_blob.sha256].blob is next_blob):
                                name = next_blob.sha256 + ".bin"
                                try:
                                    # Nonblocking, no-follow lookup with no
                                    # payload buffer or ahead-of-demand admission.
                                    _regular(blobs.stat(name))
                                    prepared = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK,
                                                       dir_fd=blobs.fd)
                                    info = os.fstat(prepared)
                                    _regular(info)
                                    if info.st_size != next_blob.size:
                                        raise UltraStateError("ahead page length changed")
                                    _advise_packed_page(prepared, next_blob.size)
                                except (OSError, UltraStateError):
                                    pass  # Clean the optional FD at scope exit, not before demand.
                                else:
                                    advised = True
                        elif blob is _ahead[1] and advised:
                            try:
                                named, held = blobs.stat(blob.sha256 + ".bin"), os.fstat(prepared)
                                _regular(named)
                                _regular(held)
                                if stamp(named) == stamp(held) and held.st_size == blob.size:
                                    descriptor = prepared
                            except (OSError, UltraStateError):
                                pass  # The ordinary demand open determines any visible failure.
                    chunks = (self._read_bound_blob(blobs, blob, span) if descriptor is None
                              else self._read_bound_blob(blobs, blob, span, _held_descriptor=descriptor))
                    with closing(chunks):
                        # Packed pages fit one validated store chunk. Finish its
                        # EOF/descriptor checks before returning the bytes.
                        data = next(chunks, None)
                        if type(data) is not bytes or len(data) != blob.size or next(chunks, None) is not None:
                            raise UltraStateError("verified packed batch page inventory changed")
                    if witness() != stable:
                        raise UltraStateError("verified packed batch changed during page admission")
                    if descriptor is not None:
                        read.used_ahead = True
                    return data

                read.used_ahead = False
                try:
                    yield read
                except BaseException as operation:
                    if prepared is not None:
                        try:
                            os.close(prepared)
                        except OSError as cleanup:
                            operation.add_note(f"optional packed descriptor cleanup: {cleanup}")
                    raise
                else:
                    if prepared is not None:
                        os.close(prepared)

    def load(self, pointer=None, *, lazy=True, _verified_source=None, _optional_prefix_ram_policy=None):
        if type(lazy) is not bool:
            raise UltraStateError("lazy restoration policy must be boolean")
        if _verified_source is not None and not lazy:
            raise UltraStateError("held verified Store sources require explicit lazy byte leaves")
        if _optional_prefix_ram_policy is not None and (not lazy or _verified_source is not None
                or getattr(self, "_issued_prefix_read_geometry", None) is None):
            raise UltraStateError("optional prefix RAM admission needs an issued signed lazy read")
        if self._read_only and pointer is None:
            raise UltraStateError("immutable state readers require an explicit committed parent pointer")
        with self._locked():
            geometry = self._admitted_read_geometry()
            span, budget = geometry
            if pointer is None:
                pointer = self._current()
                if pointer is None: raise UltraStateError("state store has no committed generation")
            elif type(pointer) is dict:
                pointer = StatePointer.from_record(pointer)
            if _verified_source is not None:
                from .ultra_verified_store_source import UltraVerifiedStoreSource
                if type(_verified_source) is not UltraVerifiedStoreSource:
                    raise UltraStateError("verified Store read requires its exact active typed source guard")
                _verified_source.begin(self, pointer)
            with self._generation_directories(pointer) as (generation, blobs):
                reader, depth = self._read_metadata, None
                if (not lazy and acceleration_enabled() and type(self) is UltraStateStore
                        and getattr(reader, "__func__", None) is _ORIGINAL_READ_METADATA):
                    manifest, encoded, depth = reader(generation, "manifest.json", budget, _record_depth=True)
                else:
                    manifest, encoded = reader(generation, "manifest.json", budget)
                if hashlib.sha256(encoded).hexdigest() != pointer.manifest_sha256:
                    raise UltraStateError("manifest checksum does not match its pointer")
                if (type(manifest) is not dict or set(manifest) != _MANIFEST_FIELDS or manifest["format"] != FORMAT
                        or type(manifest["version"]) is not int or manifest["version"] != VERSION
                        or manifest["owner"] != self.owner_scope or manifest["generation"] != pointer.generation
                        or type(manifest["revision"]) is not int or manifest["revision"] != pointer.revision
                        or type(manifest["blobs"]) is not list):
                    raise UltraStateError("manifest owner/version/inventory is invalid")
                expected_count = _int(manifest["nodeCount"], "node count", 1, self.max_nodes)
                total, inventory = 0, {}
                for entry in manifest["blobs"]:
                    if type(entry) is not dict or set(entry) != {"sha256", "size"}:
                        raise UltraStateError("blob inventory entry is invalid")
                    digest = _digest(entry["sha256"])
                    size = _int(entry["size"], "blob length")
                    if digest in inventory: raise UltraStateError("duplicate blob inventory entry")
                    total += size; inventory[digest] = size
                    if total > self.payload_budget_bytes:
                        raise UltraStateBudgetError("stored payload exceeds configured byte admission")
                if type(manifest["payloadBytes"]) is not int or manifest["payloadBytes"] != total:
                    raise UltraStateError("manifest payload accounting does not close")
                if blobs.names(len(inventory)) != {digest + ".bin" for digest in inventory}:
                    raise UltraStateError("blob directory closure is incomplete")
                seen, counter = set(), [0]
                self._decode(manifest["tree"], inventory, build=False, seen=seen, counter=counter)
                if counter[0] != expected_count or seen != set(inventory):
                    raise UltraStateError("tree/node/blob reference closure is incomplete")
                hash_bytes = sum((size + span - 1) // span
                    for size in inventory.values()) * _VERIFIED_PAGE_HASH_BYTES
                if len(encoded) + hash_bytes > budget:
                    raise UltraStateBudgetError("verified page hash inventory exceeds metadata admission")
                amount = hash_bytes + 4 * span + 4096
                verification = (self._reserve(amount, "Ultra closed blob verification")
                    if _optional_prefix_ram_policy is None else self._reserve_optional_prefix_read(
                        amount, "Ultra closed blob verification", _optional_prefix_ram_policy))
                with verification:
                    # The reservation may run resource callbacks. Recheck
                    # the issued signed geometry before the first blob read.
                    self._require_admitted_read_geometry(geometry)
                    verified = {}
                    for digest, size in inventory.items():
                        self._require_admitted_read_geometry(geometry)
                        verified[digest] = (self._verify_blob(blobs, pointer, digest, size) if _verified_source is None else
                            self._verify_blob(blobs, pointer, digest, size, _verified_source=_verified_source))
                    if _verified_source is not None: _verified_source.seal()
                    if lazy:
                        return self._decode(manifest["tree"], verified, build=True, seen=set(), counter=[0])
                    with self._reserve(2 * total + 4 * span + 4096, "Ultra full snapshot payload materialization"):
                        self._require_admitted_read_geometry(geometry)
                        if depth is not None:
                            closed_manifest = encoded, inventory, {digest + ".bin" for digest in inventory}, depth
                            materialized = {digest: blob._materialize_admitted(_closed_manifest=closed_manifest)
                                            for digest, blob in verified.items()}
                        else:
                            materialized = {digest: blob._materialize_admitted() for digest, blob in verified.items()}
                        return self._decode(manifest["tree"], materialized, build=True, seen=set(), counter=[0])

    def _hold_blob_ram_release(self, retirement, lease):
        # Never re-exit a consumed/unknown context manager. The actual native
        # RAM token alone has an acknowledged, idempotent release operation.
        if not __package__: return False
        ledger = sys.modules.get(__package__ + ".shared_resource_ledger")
        offload = sys.modules.get(__package__ + ".offload")
        proofs = sys.modules.get(__package__ + ".exact_prefix_reuse")
        if ledger is None or proofs is None: return False
        canonical = proofs.canonical_pure_type
        wrapped = type(lease) is getattr(offload, "_POLICY_RESOURCE_LEASE_NATIVE_CLASS", None)
        actual = lease._lease if wrapped else lease
        if (type(actual) is not getattr(ledger, "_SHARED_ALLOCATION_LEASE_NATIVE_CLASS", None)
                or actual.kind != "ram" or actual.allocated or "release" in vars(actual)
                or not canonical(type(actual), "release")):
            return False
        if wrapped and ("release" in vars(lease) or "_call" in vars(lease)
                        or not canonical(type(lease), "release") or not canonical(type(lease), "_call")):
            return False
        release = lease.release
        with self._thread_lock:
            retirement[0] = release
            if self._blob_ram_tail is None: self._blob_ram_head = retirement
            else: self._blob_ram_tail[1] = retirement
            self._blob_ram_tail = retirement
        return True

    def _retry_blob_ram_releases(self):
        if self._blob_ram_releasing: raise RuntimeError("blob RAM release is already in progress")
        self._blob_ram_releasing = True
        try:
            while self._blob_ram_head is not None:
                head = self._blob_ram_head
                head[0]()
                self._blob_ram_head = head[1]
                if self._blob_ram_head is None: self._blob_ram_tail = None
        finally:
            self._blob_ram_releasing = False

    def _retire_checkpoint_read_ahead(self):
        pending = getattr(self, "_checkpoint_read_ahead_pending", None)
        if pending is not None:
            pending.close()
            self._checkpoint_read_ahead_pending = None

    def close(self):
        with self._thread_lock:
            self._retire_checkpoint_read_ahead()
            self._retry_blob_ram_releases()
            self.retry_disk_commits()
            for identity, lease in tuple(self._spill_leases.items()):
                lease.release(); self._spill_leases.pop(identity, None)
            if getattr(self, "_lock_fd", None) is not None:
                os.close(self._lock_fd)
                self._lock_fd = None
            if getattr(self, "_directory", None) is not None:
                self._directory.close()
            self._closed = True
            self._retire_authenticated_prefix_guard()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


_ORIGINAL_READ_METADATA = UltraStateStore._read_metadata
_ORIGINAL_BLOB_MATERIALIZE = VerifiedBlob.materialize
_ORIGINAL_STORE_LOAD = UltraStateStore.load, id(UltraStateStore.load.__code__)
_ORIGINAL_VERIFIED_ITER = VerifiedBlob.iter_chunks, id(VerifiedBlob.iter_chunks.__code__)
_ORIGINAL_BLOB_CHUNKS = UltraStateStore._blob_chunks
_ORIGINAL_READ_EXACT = UltraStateStore._read_exact
_ORIGINAL_SHA256, _ORIGINAL_OS_READ = hashlib.sha256, os.read
_ORIGINAL_JSON, _ORIGINAL_JSON_LOADS, _ORIGINAL_CANONICAL, _ORIGINAL_PAIRS = _json, json.loads, _canonical, _pairs
_MATCHED_MANIFEST = object()
