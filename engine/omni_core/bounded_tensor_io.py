"""Bounded, format-compatible safe-tensor checkpoint I/O.

Only a bounded byte chunk is copied at once, including for one tensor larger
than the transfer budget. The safe-tensor reader validates the header before
exposing raw data offsets. No checkpoint file is ever opened writable.
"""

from __future__ import annotations

import json
import errno
import math
import os
import stat
import struct
import sys
import tempfile
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack, closing
from dataclasses import dataclass
from functools import lru_cache, partial
from operator import itemgetter
from pathlib import Path
from time import perf_counter_ns
from types import BuiltinFunctionType, CodeType, ModuleType
from typing import Any, Callable, Optional

import torch

from safetensors import safe_open

from .acceleration import acceleration_enabled


TRANSFER_BYTES = 4 * 1024 * 1024
_DIRECT_ALIGNMENT = 4096
_DIRECT_REFUSED = (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS)
_DIRECT_AVAILABLE = sys.platform == "win32" or (
    sys.platform.startswith("linux") and hasattr(os, "O_DIRECT") and hasattr(os, "preadv"))


@lru_cache(maxsize=1)
def _windows_direct_api():
    import ctypes as c
    import msvcrt
    from ctypes import wintypes as w

    kernel = c.WinDLL("kernel32", use_last_error=True)
    reopen, read, close = kernel.ReOpenFile, kernel.ReadFile, kernel.CloseHandle
    reopen.argtypes, reopen.restype = [w.HANDLE, w.DWORD, w.DWORD, w.DWORD], w.HANDLE
    read.argtypes = [w.HANDLE, c.c_void_p, w.DWORD, c.POINTER(w.DWORD), c.c_void_p]
    read.restype = close.restype = w.BOOL
    close.argtypes = [w.HANDLE]
    return c, w.DWORD, msvcrt, reopen, read, close


def _windows_direct_error(c):
    error = c.get_last_error()
    # Unsupported filesystem / sector or buffer geometry, not data errors.
    if error in (1, 50, 87, 1784):
        return OSError(errno.EINVAL, "unbuffered checkpoint I/O was refused")
    return c.WinError(error)


def _windows_reopen_fd(descriptor, sharing, flags):
    c, _, crt, reopen, _, close = _windows_direct_api()
    handle = reopen(crt.get_osfhandle(descriptor), 0x80000000, sharing, flags)
    if handle == c.c_void_p(-1).value:
        raise _windows_direct_error(c)
    try:
        return crt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        close(handle)
        raise


def _windows_direct_fd(descriptor):
    # TensorFold enables direct I/O on Windows as well as Linux. Reopen the
    # held object (not the pathname); keep sharing and read-only access.
    return _windows_reopen_fd(descriptor, 0x7, 0x20000000)


def _windows_map_budget(step, size):
    # The packaged Windows CPython uses MSVC ctypes' SEH-protected ffi_call.
    if (not acceleration_enabled() or sys.platform != "win32" or sys.implementation.name != "cpython"
            or sys.version_info[:3] != (3, 11, 9) or not getattr(sys, "frozen", False)
            or size < 6 * step or step > TRANSFER_BYTES):
        return 0
    import mmap
    span = step + mmap.ALLOCATIONGRANULARITY - 1
    # Charge both the backing pages and potential COW commitment. This is
    # separate from the already admitted ordinary transfer scratch.
    return 2 * ((span + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE


def _windows_read_mapped_chunk(handle, view, offset, require_source):
    """Copy only through the pinned CPython ctypes FFI's Win32 fault guard."""
    import ctypes
    import mmap
    try:
        # No FILE_SHARE_WRITE/DELETE: refuse existing writers and writable
        # mappings, and keep new writers/truncators out until after unmap.
        descriptor = _windows_reopen_fd(handle.fileno(), 0x1, 0)
    except InterruptedError:
        raise
    except OSError:
        return False
    try:
        held = os.fdopen(descriptor, "rb", buffering=0)
    except BaseException:
        os.close(descriptor)
        raise
    with held:
        require_source(held)
        leading = offset % mmap.ALLOCATIONGRANULARITY
        try:
            # Same held-file slice as TensorFold. COW permits ctypes' pointer
            # export from a read-only file; the mapping is never written.
            mapping = mmap.mmap(held.fileno(), leading + len(view), access=mmap.ACCESS_COPY, offset=offset - leading)
        except InterruptedError:
            raise
        except (OSError, MemoryError):
            return False
        with mapping:
            source = ctypes.c_ubyte.from_buffer(mapping, leading)
            try:
                target = ctypes.c_ubyte.from_buffer(view)
                ctypes.memmove(ctypes.addressof(target), ctypes.addressof(source), len(view))
            except InterruptedError:
                raise
            except OSError:
                # A map can fault despite immutable bytes (e.g. storage I/O).
                # The original reader overwrites the still-unpublished span.
                return False
            finally:
                del source  # no exported view outlives the mapping
        require_source(held)
        return True


def _windows_direct_pread(descriptor, view, offset):
    c, dword, crt, _, read, _ = _windows_direct_api()
    # This descriptor belongs to one sequential _file_chunks consumer.
    os.lseek(descriptor, offset, os.SEEK_SET)
    count = dword()
    target = c.c_ubyte.from_buffer(view)
    if read(crt.get_osfhandle(descriptor), c.byref(target), len(view), c.byref(count), None):
        return count.value
    if c.get_last_error() == 38:  # ERROR_HANDLE_EOF
        return 0
    raise _windows_direct_error(c)


def _direct_readinto(descriptor, view, offset):
    """TensorFold direct_io.readAt: True for complete, False for refusal, None for a short read."""
    read = 0
    while read < len(view):
        aligned = read - read % _DIRECT_ALIGNMENT
        try:
            if sys.platform == "win32":
                size = _windows_direct_pread(descriptor, view[aligned:], offset + aligned)
            else:
                size = os.preadv(descriptor, [view[aligned:]], offset + aligned)
        except OSError as error:
            if error.errno not in _DIRECT_REFUSED:
                raise
            return False
        if not read < aligned + size <= len(view):
            return None  # Repeat this unpublished span through the original reader.
        read = aligned + size
    return True


_DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8,
    "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
    "F16": torch.float16, "BF16": torch.bfloat16,
    "F32": torch.float32, "F64": torch.float64,
}
_DTYPE_CODES = {value: key for key, value in _DTYPES.items()}
_PUBLICATION_ISSUER = object()

# The optional interval index is data only. Keep the literal scan for an
# unknown runtime or any Python/Torch observer, including one installed by
# the last original tensor operation rather than at writer entry.
_SPAN_TENSOR, _SPAN_DEVICE, _SPAN_C = torch.Tensor, torch.device, torch._C
_SPAN_TENSOR_BASE = getattr(_SPAN_C, "TensorBase", None)
_SPAN_TENSOR_MRO = (_SPAN_TENSOR, _SPAN_TENSOR_BASE, object)
_SPAN_DEVICE_ATTR = None if _SPAN_TENSOR_BASE is None else _SPAN_TENSOR_BASE.__dict__.get("device")
_SPAN_FUNCTION_STACK = getattr(_SPAN_C, "_len_torch_function_stack", None)
_SPAN_DISPATCH_STACK = getattr(_SPAN_C, "_len_torch_dispatch_stack", None)
_SPAN_TORCH_QUERIES = (type(_SPAN_C) is ModuleType and all(
    type(query) is BuiltinFunctionType and query.__self__ is _SPAN_C and query.__name__ == name
    for query, name in ((_SPAN_FUNCTION_STACK, "_len_torch_function_stack"),
                        (_SPAN_DISPATCH_STACK, "_len_torch_dispatch_stack"))))
_SPAN_PROFILE, _SPAN_TRACE = sys.getprofile, sys.gettrace
_SPAN_PROFILE_CALL, _SPAN_TRACE_CALL = partial(_SPAN_PROFILE), partial(_SPAN_TRACE)
_SPAN_BUILTIN_TYPE, _SPAN_BUILTIN_LEN = type, len
_SPAN_LEN = partial(_SPAN_BUILTIN_LEN)
_SPAN_MONITOR = getattr(sys, "monitoring", None)
_SPAN_EVENTS = getattr(_SPAN_MONITOR, "get_events", None)
_SPAN_LOCAL = getattr(_SPAN_MONITOR, "get_local_events", None)
_SPAN_SLOTS = (0, 1, 2, 3, 4, 5)
_SPAN_PY_QUERIES = sys.implementation.name == "cpython" and all(type(query) is BuiltinFunctionType
    and query.__self__ is sys and query.__name__ == name
    for query, name in ((_SPAN_PROFILE, "getprofile"), (_SPAN_TRACE, "gettrace")))
_SPAN_MONITOR_QUERIES = all(type(query) is BuiltinFunctionType and query.__self__ is _SPAN_MONITOR
    and query.__name__ == name for query, name in ((_SPAN_EVENTS, "get_events"), (_SPAN_LOCAL, "get_local_events")))
_SPAN_ANY, _SPAN_BISECT, _SPAN_START = any, bisect_left, itemgetter(1)


class _OwnedTensorPublication:
    """Opt-in create-FD/write/publication custody, not a stored read capability.

    Only a real writer can populate its file identity. The retained original
    inode descriptor disambiguates interrupted rename/close acknowledgements;
    matching path metadata alone never adopts a file. Ordinary saves allocate
    no holder and keep their existing implementation and return value.
    """
    def __init__(self, issuer, path, *, private_directory=None):
        if issuer is not _PUBLICATION_ISSUER: raise TypeError("owned publication has no actual writer issuer")
        self.path = Path(path).absolute()
        if private_directory is not None and Path(private_directory).absolute() != self.path.parent:
            raise ValueError("publication can retire only its actual private parent")
        self.private_directory = private_directory is not None
        self.temporary = self.receipt = self.identity = None
        self.fd = self.raw_write_fd = self.parent_fd = self.handle = None
        self.delete_shared_proof = False
        self.size = None
        self.expected_write_bytes = None
        self.claimed = self.create_attempted = self.publish_attempted = self.published = False
        self.write_finished = self.data_retired = self.directory_retired = self.closed = False
        self.directory_removal_attempted = False
        self.parent_identity = None

    def __reduce_ex__(self, _protocol): raise TypeError("writer file custody cannot be serialized")
    def __deepcopy__(self, _memo): raise TypeError("writer file custody cannot be copied")

    def claim(self, path):
        from .native_core_paging import _native_parent
        if self.claimed or self.closed or Path(path).absolute() != self.path:
            raise ValueError("owned publication requires its original one-shot writer/target")
        self.claimed = True
        with _native_parent(self.path) as (descriptor, identity):
            self.parent_identity = identity
            if descriptor is not None: self.parent_fd = os.dup(descriptor)

    def created(self, descriptor, temporary):
        from .native_core_paging import _NativeFileReceipt, _native_file_identity, _native_no_link
        self.temporary = Path(temporary).absolute()
        if self.temporary.parent != self.path.parent: raise ValueError("writer temporary escaped its actual parent")
        self.fd = descriptor  # Own the actual create FD even if dup later fails.
        info = os.fstat(descriptor)
        self.identity, self.size = _native_file_identity(info), info.st_size
        if not _native_no_link(info): raise ValueError("writer did not create a single-link regular file")
        self.receipt = _NativeFileReceipt(self.temporary)
        self.receipt.capture(descriptor)
        if self.receipt.parent_identity != self.parent_identity:
            raise ValueError("writer created its temporary under a changed parent")
        self._parent_current()
        if os.name == "nt": self._ensure_delete_shared_proof()
        else:
            self.fd = os.dup(descriptor)
            self.raw_write_fd = descriptor
            self.delete_shared_proof = True

    def _ensure_delete_shared_proof(self):
        if os.name != "nt" or self.delete_shared_proof: return
        if self.receipt is None or self.identity is None:
            raise ValueError("Windows cleanup retains its unverified actual create descriptor")
        from .native_core_paging import _native_open_file_proof, _native_file_identity
        self._parent_current()
        original = self._original()
        proof = _native_open_file_proof(self.temporary)
        try:
            observed = os.fstat(proof)
            if (_native_file_identity(observed) != _native_file_identity(original)
                    or not self.receipt.matches(observed) or not self.receipt.current()):
                raise ValueError("Windows shared proof differs from its still-held actual create FD")
        except BaseException:
            os.close(proof)
            raise
        # The original CRT descriptor still belongs to its writer until that
        # writer closes. Only this matching delete-shared proof survives rename.
        self.raw_write_fd, self.fd = self.fd, proof
        self.delete_shared_proof = True

    def attached(self, handle):
        self.handle, self.raw_write_fd = handle, None

    def _parent_current(self, *, allow_retired=False):
        from .native_core_paging import _native_file_identity, _native_no_link
        try: info = self.path.parent.lstat()
        except FileNotFoundError:
            if allow_retired and self.private_directory and self.data_retired and self.directory_removal_attempted:
                # APFS can retain st_nlink==2 on an already-rmdir'd directory
                # FD. Retire only the absent fixed name after our actual
                # removal attempt; never infer a new path or claim its inode
                # was destroyed. A directory moved elsewhere is preserved.
                self.directory_retired = True
                return
            raise
        if not _native_no_link(info, directory=True) or _native_file_identity(info) != self.parent_identity:
            raise ValueError("owned writer parent changed; original custody preserved")
        if self.parent_fd is not None:
            held = os.fstat(self.parent_fd)
            if not _native_no_link(held, directory=True) or _native_file_identity(held) != self.parent_identity:
                raise ValueError("owned writer parent descriptor changed; unrelated descriptor preserved")

    def _stat(self, path):
        from .native_core_paging import _native_file_identity
        if self.parent_fd is not None and _native_file_identity(os.fstat(self.parent_fd)) != self.parent_identity:
            raise ValueError("owned writer cannot access an unrelated parent descriptor")
        try:
            return (os.stat(path.name, dir_fd=self.parent_fd, follow_symlinks=False)
                if self.parent_fd is not None else path.lstat())
        except FileNotFoundError: return None

    def _original(self):
        from .native_core_paging import _native_file_identity
        if self.fd is None: raise ValueError("writer original inode descriptor is unavailable")
        info = os.fstat(self.fd)
        if _native_file_identity(info) != self.identity: raise ValueError("writer original inode descriptor changed")
        return info

    def finished(self, expected):
        if self.handle is None or not self.handle.closed:
            raise ValueError("writer handle has no actual close acknowledgement")
        info = self._original()
        if info.st_size != expected: raise ValueError("owned writer did not produce its exact wire length")
        self.receipt.resized(self.fd, expected)
        self.size, self.write_finished = expected, True

    def before_publish(self):
        self._parent_current()
        if not self.write_finished or not self.receipt.current():
            raise ValueError("writer temporary changed before publication")
        if self._stat(self.path) is not None:
            raise FileExistsError("owned rollback target already exists; no replacement authority")
        self.publish_attempted = True

    def require_created_temporary(self):
        """A prepaid-write/alias check only, never a data-read grant."""
        if (not self.claimed or not self.create_attempted or self.closed or self.data_retired
                or self.receipt is None or self.handle is not None or self.publish_attempted
                or self.write_finished or type(self.expected_write_bytes) is not int):
            raise ValueError("spill publication requires its actual pre-payload created-file holder")
        self._parent_current()
        self.receipt.resized(self.fd, 0)
        if not self.receipt.current(): raise ValueError("spill publication temporary changed its created inode")

    def replace(self):
        if self.parent_fd is not None:
            os.replace(self.temporary.name, self.path.name, src_dir_fd=self.parent_fd, dst_dir_fd=self.parent_fd)
        else: os.replace(self.temporary, self.path)

    def observe_publication(self):
        from .native_core_paging import _NativeFileReceipt
        self._parent_current()
        original = self._original()
        self.receipt.resized(self.fd, self.size)
        temporary, target = self._stat(self.temporary), self._stat(self.path)
        if target is not None and temporary is None:
            result = _NativeFileReceipt(self.path)
            result.capture(self.fd)  # Genuine retained create FD, not path-only adoption.
            if result.size != self.size or original.st_nlink != 1:
                raise ValueError("owned publication has a different fixed-size inode")
            self.published = True
            return True
        if target is None and temporary is not None and self.receipt.matches(temporary): return False
        raise ValueError("owned publication fate is unknown; files and custody preserved")

    def require_published(self):
        """Additional refusal only; never a replacement for read authority."""
        if (self.closed or self.data_retired or not self.published or not self.write_finished
                or self.handle is None or not self.handle.closed):
            raise ValueError("rollback no longer has its original completed writer")
        if not self.observe_publication(): raise ValueError("rollback no longer names its original published inode")

    def _close_fd(self, name, identity):
        from .native_core_paging import _native_file_identity
        descriptor = getattr(self, name)
        if descriptor is None: return
        try: observed = os.fstat(descriptor)
        except OSError as error:
            if error.errno != errno.EBADF: raise
            setattr(self, name, None)
            return
        if _native_file_identity(observed) != identity:
            # The original FD was closed/reused. Never close its new occupant.
            setattr(self, name, None)
            return
        try: os.close(descriptor)
        except BaseException:
            try: current = os.fstat(descriptor)
            except OSError as observed_error:
                if observed_error.errno == errno.EBADF: setattr(self, name, None)
            else:
                if _native_file_identity(current) != identity: setattr(self, name, None)
            raise
        setattr(self, name, None)

    def close(self):
        from .native_core_paging import _NativeFileReceipt, _native_no_link
        if self.closed: return
        try:
            if self.parent_identity is None and not self.create_attempted:
                # No writer-created file and no issued directory proof. Never
                # turn an unclaimed target path into directory-delete authority.
                self.closed = True
                return
            if self.fd is not None: self._ensure_delete_shared_proof()
            if self.handle is not None and not self.handle.closed: self.handle.close()
            self.handle = None
            if self.raw_write_fd is not None: self._close_fd("raw_write_fd", self.identity)
            if not self.directory_retired: self._parent_current(allow_retired=True)
            if not self.data_retired and self.receipt is not None:
                original = self._original()
                if original.st_nlink not in (0, 1): raise ValueError("owned writer acquired an external hardlink")
                if not self.write_finished:
                    self.size = original.st_size
                    if original.st_nlink: self.receipt.resized(self.fd, self.size)
                elif original.st_size != self.size:
                    raise ValueError("owned rollback fixed file size changed")
                entries = []
                for path in (self.temporary, self.path):
                    info = self._stat(path)
                    if info is None: continue
                    if path == self.path and not self.publish_attempted:
                        raise ValueError("unpublished rollback target is not writer-owned")
                    candidate = _NativeFileReceipt(path)
                    candidate.capture(self.fd)
                    if candidate.size != self.size or not _native_no_link(info) or not candidate.matches(info):
                        raise ValueError("owned rollback name was replaced")
                    entries.append(candidate)
                if len(entries) > 1 or not entries and original.st_nlink:
                    raise ValueError("owned rollback inode moved outside its exact names")
                for candidate in entries:
                    if not candidate.unlink(): raise ValueError("owned rollback unlink awaits original file identity")
                self.data_retired = True
            elif not self.data_retired:
                # Before mkstemp, no data file exists. A failed create without
                # a returned FD cannot supply an arbitrary name to erase.
                if self._stat(self.path) is not None: raise ValueError("unissued rollback target is not owned")
                if self.create_attempted: raise ValueError("writer creation has no returned inode receipt")
                self.data_retired = True
            if self.private_directory and not self.directory_retired:
                self._parent_current()
                self.directory_removal_attempted = True
                self.path.parent.rmdir()
                self.directory_retired = True
            self._close_fd("fd", self.identity)
            self._close_fd("parent_fd", self.parent_identity)
            self.closed = True
        except BaseException as error:
            error.retirement_owner = self
            raise


def _begin_owned_tensor_publication(path, *, private_directory=None):
    return _OwnedTensorPublication(_PUBLICATION_ISSUER, path, private_directory=private_directory)
@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int
    byte_count: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


class BoundedTensorFile:
    """Verified shape inventory and byte-chunk reads from one immutable file."""

    @staticmethod
    def _source_identity(info):
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("bounded checkpoint source must be a regular file")
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def _require_source(self, handle):
        if self._source_identity(os.fstat(handle.fileno())) != self._identity:
            raise ValueError("bounded checkpoint source changed after validation")

    def _validator_path(self, handle):
        # Where supported, the native validator opens the held descriptor,
        # not a second resolution of the selected pathname. Keep the ordinary
        # native validator on platforms without a verified descriptor path.
        directory = ("/dev/fd" if sys.platform == "darwin" else
                     "/proc/self/fd" if sys.platform.startswith("linux") else None)
        if directory is not None:
            candidate = "%s/%d" % (directory, handle.fileno())
            try:
                if self._source_identity(os.stat(candidate)) == self._identity:
                    return candidate
            except (OSError, ValueError):
                pass
        return str(self.path)

    def _direct_source(self, handle, spec, step):
        # Keep the admitted transfer window. Only reopen the held file,
        # never resolve the checkpoint path again.
        if (self._direct_open_refused or spec.byte_count < 2 * step or step > TRANSFER_BYTES
                or step % _DIRECT_ALIGNMENT):
            return None
        try:
            if sys.platform == "win32":
                descriptor = _windows_direct_fd(handle.fileno())
            else:
                direct = getattr(os, "O_DIRECT", 0)
                if not sys.platform.startswith("linux") or not direct or not hasattr(os, "preadv"):
                    return None
                descriptor = os.open("/proc/self/fd/%d" % handle.fileno(), os.O_RDONLY | os.O_CLOEXEC | direct)
        except InterruptedError:
            raise
        except OSError as error:
            # These failures describe opening the held inode, not a
            # particular tensor offset. Do not retry them for every tensor.
            if error.errno in _DIRECT_REFUSED:
                self._direct_open_refused = True
            return None
        try:
            if self._source_identity(os.fstat(descriptor)) == self._identity:
                source = os.fdopen(descriptor, "rb", buffering=0)
                descriptor = None
                return source
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def __init__(self, path: Path, *, chunk_bytes: int = TRANSFER_BYTES):
        if sys.byteorder != "little":
            raise RuntimeError("bounded safe-tensor I/O requires a little-endian host")
        self.path = Path(path)
        self.chunk_bytes = max(8, int(chunk_bytes))
        self.peak_transfer_bytes = 0
        self._direct_open_refused = False
        self._direct_read_refused_step = None
        with self.path.open("rb") as handle:
            self._identity = self._source_identity(os.fstat(handle.fileno()))
            # The installed primary reader still rejects malformed dtypes,
            # shapes, overlapping offsets, trailing bytes and header layouts.
            with safe_open(self._validator_path(handle), framework="pt", device="cpu") as source:
                names = set(source.keys())
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError("truncated safe-tensor header")
            length = struct.unpack("<Q", prefix)[0]
            if length > 100_000_000:
                raise ValueError("safe-tensor header exceeds the format limit")
            encoded = handle.read(length)
            if len(encoded) != length:
                raise ValueError("truncated safe-tensor header")
            header = json.loads(encoded)
            self._require_source(handle)
            if self._source_identity(self.path.stat()) != self._identity:
                raise ValueError("bounded checkpoint source changed after validation")
        self.specs: dict[str, TensorSpec] = {}
        for name in sorted(names):
            value = header[name]
            dtype = _DTYPES.get(value["dtype"])
            if dtype is None:
                raise ValueError("unsupported bounded checkpoint dtype: %s" % value["dtype"])
            start, end = value["data_offsets"]
            shape = tuple(int(part) for part in value["shape"])
            self.specs[name] = TensorSpec(shape, dtype, 8 + length + start, end - start)
        self.metadata = dict(header.get("__metadata__", {}))

    @torch.no_grad()
    def copy_into(
        self,
        name: str,
        target: torch.Tensor,
        *,
        on_chunk: Optional[Callable[[str, int, int], None]] = None,
        cancelled: Optional[Callable[[], bool]] = None,
        _mapped_read=None,
    ) -> None:
        spec = self.specs[name]
        if target.dtype != spec.dtype or tuple(target.shape) != spec.shape:
            raise ValueError("checkpoint shape/dtype mismatch for %s" % name)
        if not target.is_contiguous() or target.layout != torch.strided:
            raise ValueError("bounded checkpoint target must be contiguous")
        item_bytes = target.element_size()
        step = max(item_bytes, self.chunk_bytes // item_bytes * item_bytes)
        flat = target.reshape(-1)
        reader = (self._file_chunks(spec, step, cancelled, "load") if _mapped_read is None else
            self._file_chunks(spec, step, cancelled, "load", _mapped_read=_mapped_read))
        with closing(reader) as chunks:
            for start, count, view in chunks:
                source = torch.frombuffer(view, dtype=spec.dtype)
                flat[start // item_bytes : (start + count) // item_bytes].copy_(source)
                self.peak_transfer_bytes = max(self.peak_transfer_bytes, count)
                # Imported lazily to keep the tensor wire-format layer usable
                # without a pager and to avoid a module dependency cycle.
                from .native_core_paging import release_native_tensor_chunk
                release_native_tensor_chunk(target, start, count)
                from .router_state_paging import release_router_tensor_chunk
                release_router_tensor_chunk(target, start, count)
                if on_chunk is not None:
                    on_chunk(name, start, count)

    def _file_chunks(self, spec, step, cancelled, operation, *, _mapped_read=None):
        """One checked source and one scratch window for either consumer."""
        accelerated = acceleration_enabled()
        if not accelerated:
            _mapped_read = None
        with self.path.open("rb") as handle, ExitStack() as owned:
            self._require_source(handle)
            direct = (self._direct_source(handle, spec, step)
                if accelerated and _DIRECT_AVAILABLE and self._direct_read_refused_step != step else None)
            scratch = None
            if direct is not None:
                owned.enter_context(direct)
                import mmap
                try:
                    # One page-aligned buffer replaces the original bytearray;
                    # native storage views keep this buffer alive until done.
                    scratch = mmap.mmap(-1, step)
                except InterruptedError:
                    raise
                except (OSError, MemoryError):
                    direct.close()
                    direct = None
            if scratch is None:
                scratch = bytearray(min(step, spec.byte_count))
            handle.seek(spec.offset)
            buffered_position = spec.offset
            leading = spec.offset % _DIRECT_ALIGNMENT if direct is not None else 0
            # Compare three existing full logical chunks, not extra reads of
            # the same bytes (which would favor the second, cache-warm reader).
            # Leave short loads on the existing support-based route.
            try_routes = direct is not None and spec.byte_count >= 4 * step
            buffered_sample = direct_sample = 0
            if spec.byte_count < 6 * step:
                _mapped_read = None
            mapped_sample, use_mapping = 0, False
            for start in range(0, spec.byte_count, step):
                if cancelled is not None and cancelled():
                    raise InterruptedError("checkpoint load cancelled at a bounded byte boundary")
                offset = spec.offset + start
                count = min(step, spec.byte_count - start)
                view = memoryview(scratch)[:count]
                sample = try_routes and direct is not None and start < 3 * step
                map_trial = _mapped_read is not None and start == 3 * step
                compare = _mapped_read is not None and start == 4 * step
                started = perf_counter_ns() if sample or map_trial or compare else None
                mapped = False
                if map_trial or use_mapping and count == step:
                    mapped = _mapped_read(handle, view, offset, self._require_source)
                    if not mapped:
                        _mapped_read, use_mapping = None, False
                use_direct = not mapped and direct is not None and (not sample or start == step)
                if use_direct:
                    copied = (None if count % _DIRECT_ALIGNMENT else
                        _direct_readinto(direct.fileno(), view, offset - leading))
                    if copied is not True:
                        # Like TensorFold's held file, keep using buffered
                        # reads after a direct-read refusal. A short final
                        # span is not a refusal of this transfer geometry.
                        if copied is False: self._direct_read_refused_step = step
                        # Keep the original short tail and callback boundary.
                        direct.close()
                        direct = None
                        handle.seek(offset)
                        buffered_position = offset
                    elif leading:
                        # TensorFold's aligned offset, without widening the
                        # already-admitted buffer. Assemble the exact original
                        # chunk in-place and read only its remaining suffix.
                        middle = count - leading
                        scratch.move(0, leading, middle)
                        handle.seek(offset + middle)
                        if handle.readinto(view[middle:]) != leading:
                            raise ValueError("checkpoint tensor was truncated during " + operation)
                        buffered_position = offset + count
                if not mapped and (not use_direct or direct is None):
                    if buffered_position != offset:
                        handle.seek(offset)
                    if handle.readinto(view) != count:
                        raise ValueError("checkpoint tensor was truncated during " + operation)
                    buffered_position = offset + count
                elapsed = perf_counter_ns() - started if started is not None else 0
                self._require_source(handle)
                if map_trial and mapped:
                    mapped_sample = elapsed
                elif compare and _mapped_read is not None:
                    previous = direct_sample if direct is not None else buffered_sample
                    baseline = min(previous, elapsed) if previous > 0 else elapsed
                    use_mapping = 0 < 10 * mapped_sample < 9 * baseline
                if sample and direct is not None:
                    if start == 0:
                        buffered_sample = elapsed
                    elif start == step:
                        direct_sample = elapsed
                    # Require a clear win against both buffered samples. Do
                    # not persist timing across a different tensor or load.
                    elif direct_sample <= 0 or 10 * direct_sample >= 9 * min(buffered_sample, elapsed):
                        direct.close()
                        direct = None
                yield start, count, view

    def tensor(self, name: str) -> torch.Tensor:
        """Deliberate full *single*-tensor access for small control recovery."""
        spec = self.specs[name]
        value = torch.empty(spec.shape, dtype=spec.dtype)
        self.copy_into(name, value)
        return value

    def chunks(self, name: str):
        """Yield temporary bounded CPU views; consume before requesting next."""
        spec = self.specs[name]
        item_bytes = torch.empty((), dtype=spec.dtype).element_size()
        step = max(item_bytes, self.chunk_bytes // item_bytes * item_bytes)
        with closing(self._file_chunks(spec, step, None, "scan")) as chunks:
            for _start, count, view in chunks:
                self.peak_transfer_bytes = max(self.peak_transfer_bytes, count)
                yield torch.frombuffer(view, dtype=spec.dtype)


class LazyTensorMapping(Mapping[str, torch.Tensor]):
    """Recovery inventory: reads one requested tensor, never retains a core map."""

    def __init__(self, path: Path, *, max_tensor_bytes: int = TRANSFER_BYTES):
        self.reader = BoundedTensorFile(path)
        self.max_tensor_bytes = max(0, int(max_tensor_bytes))

    def __getitem__(self, name: str) -> torch.Tensor:
        if self.reader.specs[name].byte_count > self.max_tensor_bytes:
            raise ValueError("recovery control tensor exceeds bounded scratch allowance")
        return self.reader.tensor(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self.reader.specs)

    def __len__(self) -> int:
        return len(self.reader.specs)


class AdmittedTensorMapping(Mapping[str, torch.Tensor]):
    """Selected final resident state, read lazily without retaining a source map.

    Large learned/module tensors must instead use ``load_module_bounded`` into
    their existing owners. This view is for activity/cache destinations that
    the caller adopts directly. Admission precedes allocation, transfer scratch
    stays chunk-bounded, and this mapping never caches the returned tensor.
    """

    def __init__(
        self,
        reader: BoundedTensorFile,
        *,
        names: Optional[Iterable[str]] = None,
        reserve: Optional[Callable[[int, str], None]] = None,
        cancelled: Optional[Callable[[], bool]] = None,
    ):
        self.reader = reader
        self._names = frozenset(reader.specs if names is None else names)
        if not self._names.issubset(reader.specs):
            raise ValueError("admitted checkpoint view contains an unknown tensor")
        self.reserve = reserve
        self.cancelled = cancelled
        self.destination_bytes_read = 0

    def __getitem__(self, name: str) -> torch.Tensor:
        if name not in self._names:
            raise KeyError(name)
        spec = self.reader.specs[name]
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("resident checkpoint state load cancelled before allocation")
        if self.reserve is not None:
            self.reserve(spec.byte_count + min(spec.byte_count, self.reader.chunk_bytes), name)
        target = torch.empty(spec.shape, dtype=spec.dtype, device="cpu")
        self.reader.copy_into(name, target, cancelled=self.cancelled)
        self.destination_bytes_read += spec.byte_count
        return target

    def __contains__(self, name: object) -> bool:
        return name in self._names

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._names))

    def __len__(self) -> int:
        return len(self._names)


def _discard_ordinary_tensor_temporary(temporary, descriptor, identity):
    try:
        if descriptor is not None:
            try:
                held = os.fstat(descriptor)
            except OSError as error:
                # A failing fdopen may already have consumed the descriptor.
                if error.errno != errno.EBADF: raise
            else:
                if identity is None or (held.st_dev, held.st_ino) == identity:
                    os.close(descriptor)
    finally:
        if identity is not None:
            try:
                named = os.stat(temporary, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if (named.st_dev, named.st_ino) == identity:
                    os.unlink(temporary)


def atomic_save_tensors_bounded(
    path: Path,
    tensors: Mapping[str, torch.Tensor],
    metadata: Optional[Mapping[str, str]] = None,
    *,
    chunk_bytes: int = TRANSFER_BYTES,
    on_chunk: Optional[Callable[[torch.Tensor, int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    spill_lease: Any = None,
    _publication: Optional[_OwnedTensorPublication] = None,
) -> None:
    """Write the standard safe-tensor wire format without a whole CPU clone.

    The caller serializes neural mutation with checkpointing. Shared tensor
    storage is rejected, as in safetensors.save_file. A cancelled/error write
    removes only its private temporary; the previously committed file survives.
    """
    if sys.byteorder != "little":
        raise RuntimeError("bounded safe-tensor I/O requires a little-endian host")
    path = Path(path)
    if _publication is not None:
        if type(_publication) is not _OwnedTensorPublication: raise TypeError("writer needs its actual issued publication holder")
        _publication.claim(path)
        if spill_lease is not None: spill_lease.begin_file_publication(_publication)
    names = sorted(tensors)
    header: dict[str, Any] = {}
    spans: list[tuple[torch.device, int, int]] = []
    # This is an optional scratch/work crossover, not a tensor or file limit.
    index_allowed = (acceleration_enabled() and _SPAN_BUILTIN_TYPE(tensors) is dict and _SPAN_BUILTIN_TYPE(names) is list
                     and 128 <= _SPAN_LEN(names) <= 8192)
    indexed = None
    offset = 0
    for name in names:
        value = tensors[name]
        if not isinstance(name, str) or name == "__metadata__":
            raise ValueError("invalid checkpoint tensor name")
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError("checkpoint values must be dense tensors")
        if not value.is_contiguous() or value.dtype not in _DTYPE_CODES:
            raise ValueError("unsupported/noncontiguous bounded checkpoint tensor")
        count = value.numel() * value.element_size()
        if count:
            start = value.data_ptr()
            end = start + count
            indexed_span = None
            if (index_allowed and type is _SPAN_BUILTIN_TYPE and len is _SPAN_BUILTIN_LEN
                    and type(value) is _SPAN_TENSOR and type(start) is int and type(end) is int
                    and 0 <= start < end and any is _SPAN_ANY and bisect_left is _SPAN_BISECT
                    and _SPAN_PY_QUERIES and sys.getprofile is _SPAN_PROFILE and sys.gettrace is _SPAN_TRACE
                    and _SPAN_PROFILE_CALL() is None and _SPAN_TRACE_CALL() is None):
                clear = False
                if sys.version_info < (3, 12):
                    clear = getattr(sys, "monitoring", None) is None
                elif (_SPAN_MONITOR_QUERIES and getattr(sys, "monitoring", None) is _SPAN_MONITOR
                        and _SPAN_MONITOR.get_events is _SPAN_EVENTS and _SPAN_MONITOR.get_local_events is _SPAN_LOCAL):
                    clear = True
                    for slot in _SPAN_SLOTS:
                        if _SPAN_EVENTS(slot) or _SPAN_LOCAL(slot, _SPAN_WRITER_CODE) or _SPAN_LOCAL(slot, _SPAN_SCAN_CODE):
                            clear = False
                            break
                if clear:
                    try:
                        clear = (_SPAN_TORCH_QUERIES and type(torch) is ModuleType and torch._C is _SPAN_C
                                and _SPAN_C._len_torch_function_stack is _SPAN_FUNCTION_STACK
                                and _SPAN_C._len_torch_dispatch_stack is _SPAN_DISPATCH_STACK
                                and torch.Tensor is _SPAN_TENSOR and torch.device is _SPAN_DEVICE
                                and _SPAN_TENSOR.__mro__ == _SPAN_TENSOR_MRO
                                and _SPAN_DEVICE_ATTR is not None and _SPAN_TENSOR_BASE.__dict__.get("device") is _SPAN_DEVICE_ATTR
                                and _SPAN_FUNCTION_STACK() == 0 and _SPAN_DISPATCH_STACK() == 0)
                        if clear:
                            tensor_namespace = _SPAN_TENSOR.__dict__
                            clear = not ("__getattribute__" in tensor_namespace or "__getattr__" in tensor_namespace
                                         or "device" in tensor_namespace)
                    except MemoryError:
                        clear = False
                    if clear:
                        device = value.device  # A required read, not optional index scratch.
                        if type(device) is _SPAN_DEVICE:
                            ordered = None
                            try:
                                if indexed is None:
                                    indexed = {}
                                if device not in indexed:
                                    indexed[device] = []
                                ordered = indexed[device]
                                position = _SPAN_BISECT(ordered, start, key=_SPAN_START)
                            except MemoryError:
                                ordered = None
                            if ordered is not None:
                                if ((position and ordered[position - 1][2] > start)
                                        or (position < len(ordered) and ordered[position][1] < end)):
                                    raise ValueError("checkpoint tensors share storage")
                                indexed_span = (device, start, end)
                                try:
                                    ordered.insert(position, indexed_span)
                                except MemoryError:
                                    indexed_span = None
                            ordered = None  # Literal fallback keeps only the original spans.
            if indexed_span is None:
                index_allowed, indexed = False, None
                if any(device == value.device and start < stop and first < end
                       for device, first, stop in spans):
                    raise ValueError("checkpoint tensors share storage")
                indexed_span = (value.device, start, end)
            spans.append(indexed_span)
        header[name] = {
            "dtype": _DTYPE_CODES[value.dtype], "shape": list(value.shape),
            "data_offsets": [offset, offset + count],
        }
        offset += count
    del indexed  # Keep no optional index while encoding or writing the file.
    if metadata:
        if any(not isinstance(key, str) or not isinstance(value, str)
               for key, value in metadata.items()):
            raise ValueError("safe-tensor metadata must contain strings")
        header["__metadata__"] = dict(metadata)
    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _publication is not None:
        _publication.expected_write_bytes = 8 + len(encoded) + offset
        _publication._parent_current()
        _publication.create_attempted = True
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    raw_descriptor, ordinary_identity = descriptor, None
    if _publication is not None:
        _publication.created(descriptor, temporary)
        if spill_lease is not None: spill_lease.prepare_file_publication(_publication)
        if _publication._stat(_publication.path) is not None:
            raise ValueError("owned rollback target already exists; no payload/replacement authority")
    interrupted = None
    try:
        if _publication is None:
            original = os.fstat(descriptor)
            ordinary_identity = original.st_dev, original.st_ino
            if spill_lease is not None: spill_lease.bind_path(Path(temporary))
        handle = os.fdopen(descriptor, "wb")
        raw_descriptor = None  # The file object now owns the create descriptor.
        with handle:
            if _publication is not None: _publication.attached(handle)
            handle.write(struct.pack("<Q", len(encoded)))
            handle.write(encoded)
            with torch.no_grad():
                for name in names:
                    value = tensors[name].detach()
                    flat = value.reshape(-1)
                    elements = max(1, int(chunk_bytes) // value.element_size())
                    for start in range(0, value.numel(), elements):
                        if cancelled is not None and cancelled():
                            raise InterruptedError("checkpoint save cancelled at a bounded byte boundary")
                        end = min(value.numel(), start + elements)
                        block = flat[start:end].to(device="cpu").contiguous()
                        handle.write(memoryview(block.view(torch.uint8).numpy()))
                        from .native_core_paging import release_native_tensor_chunk
                        release_native_tensor_chunk(value, start * value.element_size(), (end - start) * value.element_size())
                        from .router_state_paging import release_router_tensor_chunk
                        release_router_tensor_chunk(value, start * value.element_size(), (end - start) * value.element_size())
                        if on_chunk is not None:
                            on_chunk(value, start * value.element_size(), (end - start) * value.element_size())
            handle.flush()
            os.fsync(handle.fileno())
        if _publication is not None:
            _publication.finished(8 + len(encoded) + offset)
            _publication.before_publish()
            try: _publication.replace()
            finally: published = _publication.observe_publication()
            if not published: raise ValueError("owned rollback writer did not publish its original inode")
        else:
            named = os.stat(temporary, follow_symlinks=False)
            if (named.st_dev, named.st_ino) != ordinary_identity:
                raise ValueError("checkpoint temporary no longer names its created file")
            os.replace(temporary, str(path))
        if spill_lease is not None:
            if _publication is None:
                spill_lease.bind_path(path)
                spill_lease.commit(path=path)
            else:
                spill_lease.finish_file_publication(_publication)
                if not _publication.observe_publication():
                    raise ValueError("owned rollback source changed during quota publication")
    except InterruptedError as stop:
        interrupted = stop
        raise
    finally:
        if _publication is None:
            try:
                _discard_ordinary_tensor_temporary(temporary, raw_descriptor, ordinary_identity)
            except BaseException as cleanup:
                if interrupted is None or cleanup is interrupted: raise
                interrupted.cleanup_error = cleanup
                raise interrupted from cleanup


_SPAN_WRITER_CODE = atomic_save_tensors_bounded.__code__
_SPAN_SCAN_CODE = next(code for code in _SPAN_WRITER_CODE.co_consts
                       if type(code) is CodeType and code.co_name == "<genexpr>"
                       and "start" in code.co_freevars and "end" in code.co_freevars)


@torch.no_grad()
def load_module_bounded(
    module: torch.nn.Module,
    reader: BoundedTensorFile,
    prefix: str,
    *,
    overrides: Optional[Mapping[str, torch.Tensor]] = None,
    on_chunk: Optional[Callable[[str, int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    excluded_prefixes: tuple[str, ...] = (),
) -> None:
    """Strict native state loading into already-sized owners in byte chunks."""
    defaults: dict[str, torch.Tensor] = {}
    if any(not value or not value.endswith(".") for value in excluded_prefixes):
        raise ValueError("bounded load exclusions must name complete child prefixes")
    def excluded(name):
        return any(name.startswith(value) for value in excluded_prefixes)
    for name, child in module.named_modules():
        child_path = name + "." if name else ""
        if excluded(child_path):
            continue
        prepare = getattr(child, "prepare_bounded_state_load", None)
        if callable(prepare):
            prepare(reader.specs, prefix + child_path)
        optional = getattr(child, "bounded_optional_state_defaults", None)
        if callable(optional):
            provided = optional(reader.specs, prefix + child_path)
            if not isinstance(provided, Mapping):
                raise ValueError("bounded optional state defaults must be an explicit mapping")
            for key, value in provided.items():
                if not isinstance(key, str) or not key or not isinstance(value, torch.Tensor):
                    raise ValueError("invalid bounded optional state default")
                relative_name = child_path + key
                if relative_name in defaults or prefix + relative_name in reader.specs:
                    raise ValueError("bounded optional state defaults overlap saved state")
                defaults[relative_name] = value
    state = {name: value for name, value in module.state_dict(keep_vars=True).items() if not excluded(name)}
    actual = {name[len(prefix):] for name in reader.specs if name.startswith(prefix) and not excluded(name[len(prefix):])}
    expected = set(state)
    if (actual | set(defaults)) != expected:
        raise ValueError("%s checkpoint mismatch (missing=%s, unexpected=%s)" % (
            prefix.rstrip("."), sorted(expected - actual - set(defaults)), sorted((actual | set(defaults)) - expected)))
    # Verify every destination before the first learned/control byte changes.
    for name, target in state.items():
        spec = reader.specs.get(prefix + name)
        source = defaults.get(name)
        dtype, shape = (spec.dtype, spec.shape) if spec is not None else (source.dtype, tuple(source.shape))
        if target.dtype != dtype or tuple(target.shape) != shape:
            raise ValueError("checkpoint shape/dtype mismatch for %s" % (prefix + name))
    for name, target in state.items():
        full_name = prefix + name
        replacement = (overrides or {}).get(full_name)
        if cancelled is not None and cancelled():
            raise InterruptedError("checkpoint load cancelled at a bounded state boundary")
        if name in defaults:
            if replacement is not None:
                raise ValueError("recovered checkpoint override overlaps optional default")
            target.copy_(defaults[name])
        elif replacement is None:
            reader.copy_into(full_name, target, on_chunk=on_chunk, cancelled=cancelled)
        else:
            spec = reader.specs[full_name]
            if replacement.dtype != spec.dtype or tuple(replacement.shape) != spec.shape:
                raise ValueError("invalid recovered checkpoint override")
            target.copy_(replacement)
    for name, child in module.named_modules():
        if excluded(name + "."):
            continue
        validate_bounded = getattr(child, "validate_bounded_state_load", None)
        if callable(validate_bounded):
            validate_bounded()
        validate = getattr(child, "_validate_packed", None)
        if callable(validate):
            validate()


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
