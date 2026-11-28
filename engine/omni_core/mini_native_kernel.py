"""Verified optional Mini CPU arithmetic, never a model or installer."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import chain
import json
from pathlib import Path
import platform
import re
import stat
import sys
import sysconfig


_ABI = 1
_FORMAT = "omni-mini-littlebit-native-kernel"
_FIELDS = {"format", "version", "abi", "file", "sha256", "sourceSha256", "platform", "architecture"}
_MAC_FIELDS = {"machoPayloadVersion", "machoPayloadSha256"}
_METAL_SOURCE_NAMES = ("mini_littlebit_metal_host.mm", "mini_littlebit_metal_fp64.metal")
_UINT = ctypes.c_uint64
_DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)


def mini_library_name():
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    return "omni_mini_littlebit_kernel" + suffix


def _architecture():
    if ctypes.sizeof(ctypes.c_void_p) != 8 or sys.byteorder != "little":
        raise RuntimeError("Mini CPU kernel requires a little-endian 64-bit process")
    name = sysconfig.get_platform().lower() if sys.platform == "win32" else platform.machine().lower()
    if name in {"win-amd64", "x86_64", "amd64"}:
        return "x86_64"
    if name in {"win-arm64", "arm64", "aarch64"}:
        return "arm64"
    raise RuntimeError("Mini CPU kernel has no qualified process architecture")


def _file_identity(path):
    facts = path.lstat()
    if not stat.S_ISREG(facts.st_mode) or getattr(facts, "st_file_attributes", 0) & 0x400:
        raise RuntimeError("Mini CPU kernel requires its plain trusted artifact and manifest")
    return facts.st_dev, facts.st_ino, facts.st_size, facts.st_mtime_ns, facts.st_ctime_ns


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_fields(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Mini CPU kernel manifest contains duplicate keys")
    return result


@dataclass(frozen=True, slots=True)
class _MiniCpuKernel:
    library: object  # Retain the actual loaded handle for the lifetime of the function.
    forward: object
    identity: tuple
    metal_shader_sha256: str | None = None

    def project(self, layout, payload, batch):
        """Caller holds the exact packed snapshot plus admitted input/output scratch."""
        m, n, r, rows = layout.rows, layout.cols, layout.ranks[0], len(batch)
        if (type(payload) is not bytes or len(payload) != layout.payload_bytes or not 1 <= rows <= 32
                or any(len(row) != n for row in batch)):
            return None
        if layout.scale_group != 1:
            from .mini_projection_abi import kernel_payload
            payload = kernel_payload(layout, payload)
        source = (ctypes.c_double * (rows * n))(*chain.from_iterable(batch))
        target = (ctypes.c_double * (rows * m))()
        scratch = (ctypes.c_double * (n + r))()
        code = self.forward(ctypes.c_char_p(payload), len(payload), m, n, r,
            r if len(layout.ranks) == 2 else 0, source, len(source), rows, target, len(target), scratch, len(scratch))
        if code != 0:
            return None  # Neither output nor scratch has been published.
        return tuple(tuple(target[start:start + m]) for start in range(0, len(target), m))


def load_mini_native_kernel(directory=None):
    """Only a trusted installation/build caller may supply a different directory."""
    home = Path(__file__).with_name("native") if directory is None else Path(directory)
    binary = home / mini_library_name()
    manifest_path = home / "mini-littlebit-manifest.json"
    if not binary.exists() and not binary.is_symlink():
        return None
    before = _file_identity(binary)
    manifest_before = _file_identity(manifest_path)
    with manifest_path.open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise RuntimeError("Mini CPU kernel manifest exceeds bounded metadata")
    manifest = json.loads(raw, object_pairs_hook=_unique_fields)
    mac = sys.platform == "darwin"
    architecture = _architecture()
    metal = type(manifest) is dict and "metalSourceSha256" in manifest
    if (type(manifest) is not dict or set(manifest) != _FIELDS | (_MAC_FIELDS if mac else set()) |
            ({"metalSourceSha256"} if metal and mac and architecture == "x86_64" else set())
            or manifest["format"] != _FORMAT or type(manifest["abi"]) is not int or manifest["abi"] != _ABI
            or type(manifest["version"]) is not int or manifest["version"] != 1
            or manifest["file"] != binary.name or manifest["platform"] != sys.platform
            or manifest["architecture"] != architecture
            or mac and (type(manifest["machoPayloadVersion"]) is not int or manifest["machoPayloadVersion"] != 1)):
        raise RuntimeError("Mini CPU kernel manifest identity/ABI is incompatible")
    for field in ("sha256", "sourceSha256") + (("machoPayloadSha256",) if mac else ()):
        if type(manifest[field]) is not str or not re.fullmatch("[0-9a-f]{64}", manifest[field]):
            raise RuntimeError("Mini CPU kernel manifest digest is invalid")
    source = Path(__file__).with_name("kernels") / "mini_littlebit.cpp"
    source_before = _file_identity(source)
    if (_sha(source) != manifest["sourceSha256"] or _sha(binary) != manifest["sha256"]
            or _file_identity(binary) != before or _file_identity(source) != source_before
            or _file_identity(manifest_path) != manifest_before):
        raise RuntimeError("Mini CPU kernel source/binary integrity verification failed")
    metal_shader = None
    if metal:
        digest = hashlib.sha256()
        for filename in _METAL_SOURCE_NAMES:
            path = source.with_name(filename)
            stamp = _file_identity(path)
            if not 0 < stamp[2] <= 65536:
                raise RuntimeError("Mini direct Metal requires its bounded source binding")
            with path.open("rb") as stream:
                body = stream.read(65537)
            if len(body) != stamp[2] or _file_identity(path) != stamp:
                raise RuntimeError("Mini direct Metal source changed during verification")
            digest.update(len(body).to_bytes(8, "big"))
            digest.update(body)
            metal_shader = hashlib.sha256(body).hexdigest()
        if digest.hexdigest() != manifest["metalSourceSha256"]:
            raise RuntimeError("Mini direct Metal source binding is incompatible")
    library = ctypes.CDLL(str(binary))
    version = library.omni_mini_littlebit_kernel_abi
    version.argtypes, version.restype = [], ctypes.c_int
    if version() != _ABI or _file_identity(binary) != before:
        raise RuntimeError("Mini CPU kernel exported ABI or loaded file is incompatible")
    function = library.omni_mini_littlebit_linear_f64_v1
    function.argtypes = [ctypes.c_void_p, _UINT, _UINT, _UINT, _UINT, _UINT, _DOUBLE_PTR, _UINT,
                         _UINT, _DOUBLE_PTR, _UINT, _DOUBLE_PTR, _UINT]
    function.restype = ctypes.c_int
    identity = (_ABI, sys.platform, manifest["architecture"], manifest["sha256"], manifest["sourceSha256"])
    return _MiniCpuKernel(library, function, identity, metal_shader)


@lru_cache(maxsize=1)
def installed_mini_cpu_kernel():
    """Optional capability. Refuse invalid/missing installs without changing reference output."""
    try:
        return load_mini_native_kernel()
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None
