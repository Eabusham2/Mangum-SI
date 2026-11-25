"""Additive identity of the live frozen executable and its actual PYZ archive.

This hashes observed packaged artifact bytes, not source sidecars. It neither
exports/decompiles bytecode nor grants execution, routing or tool authority.
Only the existing PyInstaller one-directory layout is understood; other
frozen loaders/layouts fail closed rather than borrowing a nearby file.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import stat
import sys
import types


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
        getattr(info, "st_file_attributes", 0))


def _regular(info, *, directory=False):
    return (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)) and not (
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _absolute(value):
    if type(value) is not str or not value or not Path(value).is_absolute():
        raise ValueError("Frozen runtime code has no exact absolute artifact path")
    path = Path(value)
    if path.resolve(strict=True) != path:
        raise ValueError("Frozen runtime code cannot follow artifact links")
    return path


def _open_unchanged(path, expected):
    if not _regular(path.lstat()) or _stamp(path.lstat()) != expected:
        raise ValueError("Frozen runtime code artifact changed before reading")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if _stamp(os.fstat(fd)) != expected:
            raise ValueError("Frozen runtime code artifact was replaced during open")
    except BaseException:
        os.close(fd)
        raise
    return fd


@lru_cache(maxsize=8)
def _artifact_sha(path, expected):
    fd = _open_unchanged(Path(path), expected)
    try:
        hasher = hashlib.sha256()
        while True:
            block = os.read(fd, 65536)
            if not block:
                break
            hasher.update(block)
        if _stamp(os.fstat(fd)) != expected or _stamp(Path(path).lstat()) != expected:
            raise ValueError("Frozen runtime code artifact changed while hashing")
        return hasher.hexdigest()
    finally:
        os.close(fd)


def _pyz_header(path, expected, offset):
    fd = _open_unchanged(path, expected)
    try:
        os.lseek(fd, offset, os.SEEK_SET)
        magic = os.read(fd, 8)
        if magic != b"PYZ\0" + importlib.util.MAGIC_NUMBER:
            raise ValueError("Frozen runtime code archive has an incompatible PYZ header")
        if _stamp(os.fstat(fd)) != expected or _stamp(path.lstat()) != expected:
            raise ValueError("Frozen runtime code archive changed during its header read")
    finally:
        os.close(fd)


def capture_frozen_runtime_code():
    """Return observed artifact identity, or None only for unfrozen Python.

    The loader/archive references are the live objects installed by the
    bootloader, not a manifest, path guess, model argument or permission token.
    Callers still retain all existing source, runtime and ownership checks.
    """
    runtime = sys
    frozen = getattr(runtime, "frozen", False)
    if frozen is False and not hasattr(runtime, "_MEIPASS"):
        return None
    if frozen is not True:
        raise ValueError("Frozen runtime code has an unsupported process declaration")
    internal_path, executable_path = getattr(runtime, "_MEIPASS", None), runtime.executable
    runtime_platform, modules = getattr(runtime, "platform", None), runtime.modules
    internal = _absolute(internal_path)
    executable = _absolute(executable_path)
    if (internal.name != "_internal" or internal.parent != executable.parent
            or executable.name not in {"omni-engine", "omni-engine.exe"}
            or not _regular(internal.lstat(), directory=True)):
        raise ValueError("Frozen runtime code requires the existing one-directory worker layout")
    importers = modules.get("pyimod02_importers")
    archive_module = modules.get("pyimod01_archive")
    loader, spec = globals().get("__loader__"), globals().get("__spec__")
    module_name = __name__
    archive = getattr(importers, "pyz_archive", None)
    loader_type, archive_type = getattr(importers, "PyiFrozenLoader", None), getattr(archive_module, "ZlibArchiveReader", None)
    toc = getattr(archive, "toc", None)
    entry = toc.get(module_name) if type(toc) is dict else None
    if (importers is None or archive_module is None
            or type(loader) is not loader_type or type(archive) is not archive_type
            or spec is None or spec.loader is not loader or spec.name != module_name
            or getattr(loader, "name", None) != module_name
            or getattr(loader, "_pyz_entry_name", None) != module_name
            or getattr(loader, "_pyz_archive", None) is not archive
            or type(entry) is not tuple or len(entry) != 3 or any(type(value) is not int for value in entry)):
        raise ValueError("Frozen runtime code has no matching live PYZ loader identity")
    archive_path = _absolute(getattr(archive, "_filename", None))
    offset = getattr(archive, "_start_offset", None)
    executable_info, archive_info = executable.lstat(), archive_path.lstat()
    if (not _regular(executable_info) or not _regular(archive_info)
            or type(offset) is not int or offset < 0 or offset + 8 > archive_info.st_size):
        raise ValueError("Frozen runtime code archive has no regular finite byte extent")
    if archive_path == executable:
        location, relative = "embedded-executable", executable.name
    elif internal in archive_path.parents and archive_path.suffix.lower() == ".pyz" and offset == 0:
        # Windows stat ctime is creation time, not content-change time. A
        # writable external PYZ could retain size/mtime and reuse a stale
        # stat-keyed hash. Normal pinned builds embed PYZ in the executable;
        # do not admit this other layout without stronger change-time proof.
        if runtime_platform == "win32":
            raise ValueError("Frozen runtime code cannot verify a mutable external PYZ on Windows")
        location, relative = "internal-pyz", archive_path.relative_to(executable.parent).as_posix()
    else:
        raise ValueError("Frozen runtime code archive is outside the known worker layout")
    executable_stamp, archive_stamp = _stamp(executable_info), _stamp(archive_info)
    _pyz_header(archive_path, archive_stamp, offset)
    executable_sha = _artifact_sha(str(executable), executable_stamp)
    archive_sha = _artifact_sha(str(archive_path), archive_stamp)
    if (_stamp(executable.lstat()) != executable_stamp or _stamp(archive_path.lstat()) != archive_stamp
            or sys is not runtime or getattr(runtime, "frozen", None) is not True
            or getattr(runtime, "_MEIPASS", None) != internal_path
            or getattr(runtime, "executable", None) != executable_path
            or getattr(runtime, "platform", None) != runtime_platform
            or runtime.modules is not modules
            or modules.get("pyimod02_importers") is not importers
            or modules.get("pyimod01_archive") is not archive_module
            or getattr(importers, "PyiFrozenLoader", None) is not loader_type or type(loader) is not loader_type
            or getattr(archive_module, "ZlibArchiveReader", None) is not archive_type or type(archive) is not archive_type
            or getattr(importers, "pyz_archive", None) is not archive
            or globals().get("__loader__") is not loader or globals().get("__spec__") is not spec
            or globals().get("__name__") != module_name
            or getattr(spec, "loader", None) is not loader or getattr(spec, "name", None) != module_name
            or getattr(loader, "name", None) != module_name or getattr(loader, "_pyz_entry_name", None) != module_name
            or getattr(loader, "_pyz_archive", None) is not archive
            or getattr(archive, "toc", None) is not toc or toc.get(module_name) is not entry
            or getattr(archive, "_filename", None) != str(archive_path)
            or type(getattr(archive, "_start_offset", None)) is not int or archive._start_offset != offset):
        raise ValueError("Frozen runtime code identity changed during capture")
    return {"format": "omni-frozen-runtime-code", "version": 1,
        "executable": {"bytes": executable_info.st_size, "sha256": executable_sha},
        "pyz": {"location": location, "path": relative, "offset": offset,
            "bytes": archive_info.st_size, "sha256": archive_sha}}


def frozen_module_code_origins(origins):
    """Qualify relative PYZ filenames through the actual live module loader.

    PyInstaller deliberately replaces bytecode filenames with relative module
    names.  Joining such a name to a trusted directory is not origin proof.
    This metadata-only check instead binds the actual module/spec/loader/TOC
    entry to the already-observed executable archive.  The caller must still
    enforce native-operator provenance and all live helper/code witnesses;
    this is not PYZ-bytecode membership for a transitive helper, permission to
    execute imported code or proof of pre-import monkeypatches.  No module,
    code or loader is retained here.
    """
    if type(origins) is not tuple or not origins or len(origins) > 2048:
        return False
    observed = capture_frozen_runtime_code()
    if observed is None:
        return False
    runtime, modules = sys, sys.modules
    internal = _absolute(getattr(runtime, "_MEIPASS", None))
    importers, archive_module = modules.get("pyimod02_importers"), modules.get("pyimod01_archive")
    loader_type, archive_type = getattr(importers, "PyiFrozenLoader", None), getattr(archive_module, "ZlibArchiveReader", None)
    archive = getattr(importers, "pyz_archive", None)
    toc = getattr(archive, "toc", None)
    if type(archive) is not archive_type or type(toc) is not dict:
        return False
    witnesses = []
    for origin in origins:
        if type(origin) is not tuple or len(origin) != 2:
            return False
        module, code = origin
        if type(module) is not types.ModuleType or type(code) is not types.CodeType:
            return False
        namespace = vars(module)
        name, loader, spec = namespace.get("__name__"), namespace.get("__loader__"), namespace.get("__spec__")
        if (type(name) is not str or not name or any(not part.isidentifier() for part in name.split("."))
                or modules.get(name) is not module or type(loader) is not loader_type
                or type(spec) is not importlib.machinery.ModuleSpec):
            return False
        fields, declaration = vars(loader), vars(spec)
        entry = toc.get(name)
        if (type(entry) is not tuple or len(entry) != 3 or any(type(value) is not int for value in entry)
                or entry[0] not in (0, 1) or entry[1] < 0 or entry[2] <= 0
                or observed["pyz"]["offset"] + entry[1] + entry[2] > observed["pyz"]["bytes"]
                or fields.get("name") != name or fields.get("_pyz_entry_name") != name
                or fields.get("_is_package") is not (entry[0] == 1)
                or fields.get("_pyz_archive") is not archive or declaration.get("name") != name
                or declaration.get("loader") is not loader or declaration.get("_set_fileattr") is not True):
            return False
        parts = name.split(".")
        relative = os.path.join(*parts, "__init__.py") if entry[0] == 1 else os.path.join(*parts) + ".py"
        path = internal / relative
        if (path.resolve(strict=False) != path or code.co_filename != relative
                or namespace.get("__file__") != str(path) or fields.get("path") != str(path)
                or declaration.get("origin") != str(path)):
            return False
        witnesses.append((module, namespace, name, loader, spec, fields, declaration, entry, relative, path, code))
    if capture_frozen_runtime_code() != observed or sys is not runtime or runtime.modules is not modules:
        return False
    if (modules.get("pyimod02_importers") is not importers or modules.get("pyimod01_archive") is not archive_module
            or getattr(importers, "PyiFrozenLoader", None) is not loader_type
            or getattr(archive_module, "ZlibArchiveReader", None) is not archive_type
            or getattr(importers, "pyz_archive", None) is not archive or getattr(archive, "toc", None) is not toc):
        return False
    for module, namespace, name, loader, spec, fields, declaration, entry, relative, path, code in witnesses:
        if (modules.get(name) is not module or vars(module) is not namespace or type(loader) is not loader_type
                or namespace.get("__name__") != name or namespace.get("__loader__") is not loader
                or namespace.get("__spec__") is not spec or namespace.get("__file__") != str(path)
                or vars(loader) is not fields or fields.get("name") != name or fields.get("_pyz_entry_name") != name
                or fields.get("_pyz_archive") is not archive or fields.get("path") != str(path)
                or fields.get("_is_package") is not (entry[0] == 1)
                or vars(spec) is not declaration or declaration.get("name") != name
                or declaration.get("loader") is not loader or declaration.get("origin") != str(path)
                or declaration.get("_set_fileattr") is not True or toc.get(name) is not entry
                or code.co_filename != relative or path.resolve(strict=False) != path):
            return False
    return True


__all__ = ["capture_frozen_runtime_code", "frozen_module_code_origins"]
