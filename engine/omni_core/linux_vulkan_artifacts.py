"""Shared build/runtime system Vulkan loader discovery and artifact checks.

The system loader belongs to the host, not the worker bundle. Nothing here
loads a library, selects a graphics device, or allocates driver storage.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import NamedTuple


LINUX_LIBRARY, LINUX_SHADER = "omni_vulkan_packed_integer.so", "packed_vulkan_integer_linux.spv"
LINUX_MANIFEST, LINUX_RUNTIME = "vulkan-integer-linux-manifest.json", "libvulkan.so.1"
WINDOWS_LIBRARY, WINDOWS_SHADER = "omni_vulkan_packed_integer.dll", "packed_vulkan_integer_windows.spv"
WINDOWS_MANIFEST, WINDOWS_RUNTIME = "vulkan-integer-windows-manifest.json", "vulkan-1.dll"
_ELF_ARCH = {"x86_64": 62, "aarch64": 183}
_PE_ARCH = {"amd64": 0x8664, "arm64": 0xaa64}
_SYSTEM_LIB_DIRS = tuple(Path(path) for path in ("/usr/lib", "/usr/lib64", "/lib", "/lib64"))
_SOURCES = ("packed_vulkan_integer.h", "packed_vulkan_integer.comp", "packed_vulkan_integer.cpp")


def elf_shared_object(path, architecture):
    with path.open("rb") as stream: head = stream.read(64)
    return (len(head) == 64 and head[:7] == b"\x7fELF\x02\x01\x01"
        and int.from_bytes(head[16:18], "little") == 3  # ET_DYN
        and int.from_bytes(head[18:20], "little") == _ELF_ARCH.get(architecture))


def _pe_dll_machine(path):
    with path.open("rb") as stream:
        dos = stream.read(64)
        if len(dos) != 64 or dos[:2] != b"MZ": return None
        offset = int.from_bytes(dos[60:64], "little")
        if not 64 <= offset < 1024 * 1024: return None
        stream.seek(offset)
        head = stream.read(26)
    if (len(head) == 26 and head[:4] == b"PE\0\0" and int.from_bytes(head[22:24], "little") & 0x2000
            and head[24:26] == b"\x0b\x02"):
        return int.from_bytes(head[4:6], "little")
    return None


def pe_shared_object(path, architecture):
    return architecture in _PE_ARCH and _pe_dll_machine(path) == _PE_ARCH[architecture]


def _windows_arm_host(kernel, C):
    current = kernel.GetCurrentProcess
    current.argtypes, current.restype = [], C.c_void_p
    detect = kernel.IsWow64Process2
    detect.argtypes = [C.c_void_p, C.POINTER(C.c_uint16), C.POINTER(C.c_uint16)]
    detect.restype = C.c_int
    process, native = C.c_uint16(), C.c_uint16()
    return bool(detect(current(), C.byref(process), C.byref(native)) and native.value == _PE_ARCH["arm64"])


def windows_system_loader(architecture):
    if sys.platform != "win32" or architecture not in _PE_ARCH: return None
    import ctypes as C

    try:
        kernel = C.WinDLL("kernel32.dll", winmode=0x800)
        lookup = kernel.GetSystemDirectoryW
        lookup.argtypes, lookup.restype = [C.c_wchar_p, C.c_uint], C.c_uint
        path = C.create_unicode_buffer(32768)
        length = lookup(path, len(path))
        if not 0 < length < len(path): return None
        folder = Path(path.value)
        candidate = folder / WINDOWS_RUNTIME
        if (not folder.is_absolute() or candidate.resolve(strict=True) != candidate
                or not _ordinary(folder.lstat(), directory=True)):
            return None
        file_identity(candidate)
        machine = _pe_dll_machine(candidate)
        # Only the independently located System32 loader can be hybrid. An
        # Arm64X DLL can advertise an ARM64 header; LoadLibraryEx and the
        # Vulkan query still have to prove it can run in this worker.
        compatible = machine == _PE_ARCH[architecture] or (
            machine in {_PE_ARCH["arm64"], 0xa64e} and _windows_arm_host(kernel, C))
        return candidate if compatible else None
    except (OSError, ValueError, RuntimeError, AttributeError):
        return None


def _root_owned_path(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
        return False
    return all(info.st_uid == 0 and stat.S_ISDIR(info.st_mode) and not info.st_mode & 0o022
        for parent in path.parents for info in (parent.stat(),))


def _checked_linux_loader(candidate, architecture):
    if (not candidate.is_absolute() or ".." in candidate.parts or candidate.name != LINUX_RUNTIME
            or not any(candidate.is_relative_to(root) for root in _SYSTEM_LIB_DIRS)):
        return None
    try:
        real = candidate.resolve(strict=True)
        if (re.fullmatch(r"libvulkan\.so\.1(?:\.[0-9]+)*", real.name) is None
                or not any(real.is_relative_to(root.resolve()) for root in _SYSTEM_LIB_DIRS)
                or not _root_owned_path(candidate) or not _root_owned_path(real)
                or not elf_shared_object(real, architecture)):
            return None
        return real
    except (OSError, RuntimeError, ValueError): return None


def linux_system_loader(architecture):
    if architecture not in _ELF_ARCH: return None
    candidates = [root / LINUX_RUNTIME for root in _SYSTEM_LIB_DIRS]
    candidates += [root / (architecture + "-linux-gnu") / LINUX_RUNTIME for root in _SYSTEM_LIB_DIRS]
    # Ignore LD_LIBRARY_PATH, caller install paths and unreviewed SDK runtimes.
    for command in (Path("/sbin/ldconfig"), Path("/usr/sbin/ldconfig")):
        try:
            executable = command.resolve(strict=True)
            if (not executable.is_relative_to(Path("/usr/sbin")) and not executable.is_relative_to(Path("/sbin"))
                    or not _root_owned_path(executable)):
                continue
            listing = subprocess.check_output([str(executable), "-p"], text=True, timeout=5,
                env={"LANG": "C", "LC_ALL": "C"})
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            continue
        for line in listing.splitlines():
            advertised, separator, name = line.partition(" => ")
            if separator and advertised.lstrip().startswith(LINUX_RUNTIME + " ("):
                candidates.append(Path(name))
        break
    found = {path for candidate in candidates if (path := _checked_linux_loader(candidate, architecture)) is not None}
    return next(iter(found)) if len(found) == 1 else None


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError("duplicate Vulkan manifest field")
        result[key] = value
    return result


def _ordinary(info, *, directory=False):
    return (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def file_identity(path):
    value = path.lstat()
    if not _ordinary(value): raise ValueError("Vulkan artifact is not a regular owned file")
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            value.update(block)
    return value.hexdigest()


class LinuxBundle(NamedTuple):
    binary: Path
    loader: Path | None
    shader: bytes
    binary_identity: tuple
    loader_identity: tuple | None
    fingerprint: tuple


def verify_linux_bundle(root, architecture, *, source_identity, require_loader=True):
    """Read the fixed package layout; filenames/loader paths are never caller supplied."""
    return _verify_bundle(root, architecture, source_identity, "linux", require_loader)


def verify_windows_bundle(root, architecture, *, source_identity, require_loader=True):
    return _verify_bundle(root, architecture, source_identity, "windows", require_loader)


def _verify_bundle(root, architecture, source_identity, system, require_loader):
    windows = system == "windows"
    arch, image, system_loader, files = ((_PE_ARCH, pe_shared_object, windows_system_loader,
        (WINDOWS_LIBRARY, WINDOWS_SHADER, WINDOWS_MANIFEST, WINDOWS_RUNTIME)) if windows else
        (_ELF_ARCH, elf_shared_object, linux_system_loader, (LINUX_LIBRARY, LINUX_SHADER, LINUX_MANIFEST, LINUX_RUNTIME)))
    library, shader_file, pointer, runtime = files
    if not root.is_absolute() or architecture not in arch:
        raise ValueError("Vulkan package requires its exact host architecture")
    native, kernels = root / "native", root / "kernels"
    if not all(_ordinary(path.lstat(), directory=True) for path in (native, kernels)):
        raise ValueError("Vulkan source/artifact directories cannot be symlinks")
    expected = {"format": "omni-vulkan-packed-integer-" + system, "version": 1, "abi": 1, "backend": "vulkan",
        "physicalBinding": "exact-main-physical-device-uuid", "platform": system, "architecture": architecture,
        "file": library, "shader": shader_file, "runtime": runtime, "runtimePolicy": "trusted-system-loader",
        "operations": ["standard16-i8-to-cpu-i64"], "deviceQualificationPerformed": False, "fixedBufferBytes": 2097152}
    hashes = {"sourceSha256", "sha256", "shaderSha256"}
    if windows: expected["operations"] = ["mini-packed-i64-to-cpu-i64"]
    else: hashes.add("buildRuntimeSha256")
    versions = {"compiler", "shaderCompiler"}
    manifest_path = native / pointer
    before_manifest = file_identity(manifest_path)
    before_sources = tuple(file_identity(kernels / name) for name in _SOURCES)
    with manifest_path.open("rb") as stream: raw = stream.read(8193)
    if len(raw) > 8192: raise ValueError("Vulkan manifest exceeds its owned read envelope")
    manifest = json.loads(raw, object_pairs_hook=_unique)
    if (type(manifest) is not dict or set(manifest) != set(expected) | hashes | versions
            or any(type(manifest.get(key)) is not type(value) or manifest.get(key) != value for key, value in expected.items())
            or any(type(manifest[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", manifest[key]) is None for key in hashes)
            or any(type(manifest[key]) is not str or not 0 < len(manifest[key]) <= 2048 for key in versions)
            or source_identity(kernels) != manifest["sourceSha256"]):
        raise ValueError("Vulkan source/ABI/manifest identity differs")
    binary, shader_path = native / library, native / shader_file
    before_binary, before_shader = file_identity(binary), file_identity(shader_path)
    if not image(binary, architecture):
        raise ValueError("Vulkan shim is not the actual host binary architecture")
    binary_sha = _digest(binary)
    with shader_path.open("rb") as stream: shader = stream.read(65537)
    if (not 20 <= len(shader) <= 65536 or len(shader) % 4 or shader[:4] != b"\x03\x02\x23\x07"
            or binary_sha != manifest["sha256"] or hashlib.sha256(shader).hexdigest() != manifest["shaderSha256"]
            or (file_identity(manifest_path), file_identity(binary), file_identity(shader_path))
                != (before_manifest, before_binary, before_shader)
            or tuple(file_identity(kernels / name) for name in _SOURCES) != before_sources):
        raise ValueError("Vulkan binary, shader, or manifest identity changed")
    if not require_loader:
        # Offline package consumers verify exact data and architecture only.
        # Worker loaders always need the current trusted host Vulkan library.
        return LinuxBundle(binary, None, shader, before_binary, None,
            (manifest["sourceSha256"], binary_sha, manifest["shaderSha256"], None, None))
    loader = system_loader(architecture)
    if loader is None: raise ValueError("no unique verified current Vulkan system loader")
    before_loader = file_identity(loader)
    actual_loader_sha = _digest(loader)
    if file_identity(loader) != before_loader:
        raise ValueError("Vulkan loader changed during verification")
    return LinuxBundle(binary, loader, shader, before_binary, before_loader,
        (manifest["sourceSha256"], binary_sha, manifest["shaderSha256"], actual_loader_sha, before_loader))


def selected_discrete_uuid(grant, row):
    """Only a matching already-issued physical CUDA UUID; no ordinal fallback."""
    if type(grant) is not dict or type(row) is not dict:
        return None
    identifier, device = grant.get("device_id"), grant.get("execution_device")
    if (type(identifier) is not str or type(device) is not str or not device.startswith("cuda:")
            or row.get("backend") != "cuda" or row.get("unifiedMemory") is not False
            or (row.get("id"), row.get("executionDevice"), row.get("memoryGroupId"))
                != (identifier, device, identifier) or grant.get("memory_group_id") != identifier):
        return None
    matched = re.fullmatch(r"cuda:(GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})", identifier)
    if matched is None: return None
    uuid = matched[1].lower()
    reported = grant.get("physicalDeviceUuid", matched[1])
    if type(reported) is not str or reported.lower() != uuid: return None
    raw = bytes.fromhex(uuid[4:].replace("-", ""))
    return raw if any(raw) else None
