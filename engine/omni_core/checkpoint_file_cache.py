"""TensorFold-style release of a completed copy's private staging pages.

The caller retains the only staged-read authority and calls the hint only
after an independently verified destination has been made durable. The hint
never changes the file's contents or its descriptor position and is not disk
or RAM quota credit. Canonical checkpoint readers are not callers here.
"""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
import mmap
import os
import stat
import sys

from .acceleration import acceleration_enabled


_APPLE_ARM64 = sys.platform == "darwin" and os.uname().machine == "arm64"
_MIN_SHARD = 8 * 1024 * 1024
_WINDOW = 64 * 1024 * 1024
# Darwin sys/mman.h, also used by TensorFold's checkpoint_file_cache.zig.
_MS_SYNC_INVALIDATE = 0x0010 | 0x0002
_MAP_FAILED = ctypes.c_void_p(-1).value
_LOAD = ctypes.CDLL
_COUNTERPART = None
_GETPROFILE, _GETTRACE = sys.getprofile, sys.gettrace


def copied_checkpoint_cache_supported():
    if (not acceleration_enabled() or not _APPLE_ARM64 or getattr(sys, "frozen", False) is not True
            or sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 11, 9)
            or sys.getprofile is not _GETPROFILE or sys.gettrace is not _GETTRACE
            or _GETPROFILE() is not None or _GETTRACE() is not None or getattr(sys, "monitoring", None) is not None):
        return False
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    return ordinary_native_observers_qualified()


def _native():
    global _COUNTERPART
    if _COUNTERPART is None:
        system = _LOAD("/usr/lib/libSystem.B.dylib")
        mapping, sync, unmap = system.mmap, system.msync, system.munmap
        mapping.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
        sync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        unmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        mapping.restype, sync.restype, unmap.restype = ctypes.c_void_p, ctypes.c_int, ctypes.c_int
        _COUNTERPART = (system, mapping, sync, unmap)
    return _COUNTERPART


def _directory_identity(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_uid


def _file_identity(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink


def private_stage_identity(path):
    if not copied_checkpoint_cache_supported():
        return None
    try:
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700 and info.st_uid == os.getuid():
            return _directory_identity(info)
    except InterruptedError:
        raise
    except OSError:
        pass
    return None


class _HeldCopiedShard:
    def __init__(self, *, root, root_identity, parent, leaf, path, fd, identity):
        self.root, self.root_identity = root, root_identity
        self.parent, self.leaf, self.path, self.fd, self.identity = parent, leaf, path, fd, identity
        self.consumed = False

    def current(self):
        return (_directory_identity(self.root.lstat()) == self.root_identity
            and _file_identity(os.fstat(self.fd)) == self.identity
            and _file_identity(os.stat(self.leaf, dir_fd=self.parent, follow_symlinks=False)) == self.identity
            and _file_identity(self.path.lstat()) == self.identity)

    def completed_copy(self):
        """Exactly once, after the actual final copy returned successfully."""
        if self.consumed or not copied_checkpoint_cache_supported():
            return False
        self.consumed = True
        try:
            if not self.current():
                return False
            return _drop_positional(self.fd, self.identity[3])
        except InterruptedError:
            raise
        except (OSError, AttributeError, ValueError):
            return False  # The literal successful copy remains the authority.


def _drop_positional(fd, size):
    """Map without touching pages. Unlike lseek, this preserves FD position."""
    _system, mapping, sync, unmap = _native()
    for offset in range(0, size, _WINDOW):
        length = min(_WINDOW, size - offset)
        base = mapping(None, length, mmap.PROT_READ, mmap.MAP_SHARED, fd, offset)
        if base is None or base == _MAP_FAILED:
            return False
        try:
            if sync(base, length, _MS_SYNC_INVALIDATE) != 0:
                return False
        finally:
            if unmap(base, length) != 0:
                raise OSError("completed checkpoint cache mapping could not retire")
    return True


@contextmanager
def hold_private_copied_shard(root, root_identity, path):
    """Pin only an exact single-link state blob under a fresh owned stage."""
    owned, shard = [], None
    try:
        try:
            if root_identity is not None and copied_checkpoint_cache_supported():
                parts = path.relative_to(root).parts
                if (len(parts) == 4 and parts[:3] == ("engine", "state", "blobs")
                        and parts[-1].endswith(".safetensors") and len(parts[-1]) == 76
                        and all(char in "0123456789abcdef" for char in parts[-1][:64])):
                    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
                    directory = os.open(root, flags)
                    owned.append(directory)
                    if _directory_identity(os.fstat(directory)) == root_identity:
                        for part in parts[:-1]:
                            directory = os.open(part, flags, dir_fd=directory)
                            owned.append(directory)
                        info = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
                        if (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size >= _MIN_SHARD
                                and info.st_uid == os.getuid()):
                            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                            owned.append(fd)
                            candidate = _HeldCopiedShard(root=root, root_identity=root_identity, parent=directory,
                                leaf=parts[-1], path=path, fd=fd, identity=_file_identity(info))
                            if candidate.current():
                                shard = candidate
        except InterruptedError:
            raise
        except (OSError, AttributeError, ValueError):
            pass
        yield shard
    finally:
        for fd in reversed(owned):
            os.close(fd)
