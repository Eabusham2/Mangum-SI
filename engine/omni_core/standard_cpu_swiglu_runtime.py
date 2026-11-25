"""Qualify the exact installed ATen Apple arm64 vector exponential.

Code signing and loader-path rewrites affect Mach-O commands/linkedit, not
its loaded section bytes. Do not call an export from a merely version-matched
build or load another Torch library to acquire the optional operation.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import stat
import struct


_TORCH_COMMIT = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
_TORCH_SECTIONS_SHA256 = "31c5bf9a3b8574253bc64edf2698af2c64d2d6ced9ca14e4602e1b13e9ef8f6d"
_SLEEF_EXPORT_OFFSET = 0x04E06C30
_ZEROFILL_TYPES = {0x1, 0xC, 0x12}
_MAX_LIBRARY_BYTES = 512 * 1024 * 1024
_READ_BYTES = 64 * 1024
_SWIGLU_LIBRARY = "omni_standard_cpu_swiglu.dylib"
_SWIGLU_MANIFEST = "standard-cpu-swiglu-manifest.json"
_SWIGLU_FORMAT = "omni-standard-cpu-swiglu-native-kernel"


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("marked Torch image is truncated")
    return data


def _file_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _section_receipt(path):
    """Hash descriptors and bytes, excluding mutable envelope/load commands."""
    digest = hashlib.sha256(b"omni-aten-cpu-macho-sections-v1\0")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or not 32 <= before.st_size <= _MAX_LIBRARY_BYTES:
            raise ValueError("marked Torch image is not a bounded regular file")
        header = _read_exact(stream, 32)
        magic, cpu, subtype, file_type, count, command_size, _, _ = struct.unpack("<8I", header)
        if (magic, cpu, subtype, file_type) != (0xFEEDFACF, 0x100000C, 0, 6) or not 0 < count <= command_size // 8:
            raise ValueError("marked Torch image is not the supported thin Apple arm64 dylib")
        if command_size > min(_READ_BYTES, before.st_size - len(header)):
            raise ValueError("marked Torch image load commands exceed bounds")
        digest.update(header[:16])
        commands = _read_exact(stream, command_size)
        offset, sections = 0, []
        for _ in range(count):
            if offset + 8 > command_size:
                raise ValueError("marked Torch image load command is missing")
            opcode, size = struct.unpack_from("<2I", commands, offset)
            if size < 8 or size % 8 or size > command_size - offset:
                raise ValueError("marked Torch image load command is malformed")
            if opcode == 0x19:  # LC_SEGMENT_64
                if size < 72:
                    raise ValueError("marked Torch image segment is malformed")
                n = struct.unpack_from("<I", commands, offset + 64)[0]
                if size != 72 + 80 * n:
                    raise ValueError("marked Torch image section descriptors are malformed")
                for s in range(offset + 72, offset + size, 80):
                    name = commands[s:s + 32]
                    address, length, disk, _, _, _, flags = struct.unpack_from("<2Q5I", commands, s + 32)
                    sections.append((name, address, length, disk, flags))
            offset += size
        if offset != command_size or not sections:
            raise ValueError("marked Torch image section list is incomplete")
        digest.update(struct.pack("<I", len(sections)))
        extents = []
        for name, address, length, disk, flags in sections:
            digest.update(name + struct.pack("<2QI", address, length, flags))
            if not length or (flags & 0xFF) in _ZEROFILL_TYPES:
                # The loader maps no on-disk data for zero-fill sections;
                # LC_SEGMENT_64 can still carry a nonzero offset marker.
                continue
            end = disk + length
            if disk < 32 + command_size or end > before.st_size or any(disk < b and a < end for a, b in extents):
                raise ValueError("marked Torch image section extents are invalid")
            extents.append((disk, end))
            stream.seek(disk)
            left = length
            while left:
                take = min(left, _READ_BYTES)
                digest.update(_read_exact(stream, take))
                left -= take
        after = os.fstat(stream.fileno())
        if _file_identity(before) != _file_identity(after) or _file_identity(after) != _file_identity(path.stat()):
            raise ValueError("marked Torch image changed while checking the loaded receipt")
    return digest.hexdigest(), _file_identity(after)


class _DlInfo(ctypes.Structure):
    _fields_ = [("path", ctypes.c_char_p), ("base", ctypes.c_void_p),
                ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]


def installed_sleef_exp4(torch):
    """Return a retained pointer into the exact already-loaded CPU image."""
    if (torch.__version__ != "2.10.0" or torch.version.git_version != _TORCH_COMMIT
            or torch.backends.cpu.get_cpu_capability() != "DEFAULT" or not hasattr(os, "RTLD_NOLOAD")):
        return None
    try:
        path = (Path(torch.__file__).resolve().parent / "lib" / "libtorch_cpu.dylib").resolve(strict=True)
        library = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        pointer = ctypes.cast(library.Sleef_expf4_u10, ctypes.c_void_p)
        dladdr = ctypes.CDLL(None).dladdr
        dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
        dladdr.restype = ctypes.c_int
        info = _DlInfo()
        if (not dladdr(pointer, ctypes.byref(info)) or not info.path or not info.base
                or pointer.value != info.address or pointer.value - info.base != _SLEEF_EXPORT_OFFSET
                or Path(os.fsdecode(info.path)).resolve(strict=True) != path):
            return None
        digest, file_identity = _section_receipt(path)
        if digest == _TORCH_SECTIONS_SHA256 and _file_identity(path.stat()) == file_identity:
            return pointer
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _plain_sha(path, max_bytes):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= max_bytes:
        raise ValueError("Standard CPU SwiGLU needs a bounded plain asset")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def installed_swiglu_descriptor(module_root, ordinary_library, torch):
    """Bind the optional artifact without changing the ordinary ABI1 image."""
    directory = module_root / "native"
    library_path, manifest_path = directory / _SWIGLU_LIBRARY, directory / _SWIGLU_MANIFEST
    try:
        info = manifest_path.lstat()
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 16384:
            return None
        manifest = json.loads(manifest_path.read_bytes())
        identity = {"format": _SWIGLU_FORMAT, "abi": 1, "file": _SWIGLU_LIBRARY,
            "platform": "darwin", "architecture": "arm64", "machoPayloadVersion": 1}
        hashes = {"sha256", "sourceSha256", "stockSourceSha256", "machoPayloadSha256"}
        if type(manifest) is not dict or set(manifest) != identity.keys() | hashes or any(
                type(manifest[k]) is not type(v) or manifest[k] != v for k, v in identity.items()):
            return None
        if any(type(manifest[k]) is not str or len(manifest[k]) != 64
               or any(c not in "0123456789abcdef" for c in manifest[k]) for k in hashes):
            return None
        sources = module_root / "kernels"
        if (_plain_sha(sources / "standard_cpu_swiglu.cpp", 1024 * 1024) != manifest["sourceSha256"]
                or _plain_sha(sources / "weighted_ternary.cpp", 1024 * 1024) != manifest["stockSourceSha256"]
                or _plain_sha(library_path, 1024 * 1024) != manifest["sha256"]):
            return None

        # The caller already checked ABI1's own source/binary manifest. Bind
        # exactly its loaded stock symbol; the sidecar has no dylib dependency
        # on it and cannot change its load or selection on ordinary work.
        ordinary = ordinary_library.omni_weighted_ternary_forward_i8
        stock_path = (directory / "omni_packed_kernel.dylib").resolve(strict=True)
        if Path(ordinary_library._name).resolve(strict=True) != stock_path:
            return None
        # This independent route retains the real Torch SiLU operation. No
        # exported exponential or Torch image scan is needed to fold the
        # preactivation arithmetic of the packed projection.
        if (torch.__version__ != "2.10.0" or torch.version.git_version != _TORCH_COMMIT
                or torch.backends.cpu.get_cpu_capability() != "DEFAULT"):
            return None
        cpu = [line for line in torch._C._dispatch_dump_table("aten::mul.Tensor").splitlines()
            if line.startswith("CPU:")]
        if (len(cpu) != 1 or not cpu[0].endswith("/ATen/RegisterCPU_0.cpp:3627 [kernel]")):
            return None
        library = ctypes.CDLL(str(library_path))
        abi, bind = library.omni_standard_cpu_swiglu_abi, library.omni_standard_cpu_swiglu_bind_i8
        abi.argtypes, abi.restype = [], ctypes.c_int
        bind.argtypes, bind.restype = [ctypes.c_void_p], ctypes.c_int
        if abi() != 1 or bind(ctypes.cast(ordinary, ctypes.c_void_p)) != 0:
            return None
        raw = library.omni_weighted_ternary_forward_swiglu_up_f32
        activation = library.omni_swiglu_activation_f32
        raw.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int64] * 3
        activation.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int64] * 2 + [ctypes.c_void_p]
        raw.restype = activation.restype = ctypes.c_int
        raw._omni_stock_projection = ordinary
        multiply = library.omni_swiglu_stock_value_mul_f32
        multiply.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 2
        multiply.restype = ctypes.c_int
        return raw, None, multiply
    except (AttributeError, OSError, TypeError, ValueError):
        return None
