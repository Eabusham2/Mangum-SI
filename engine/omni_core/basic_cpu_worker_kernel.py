"""Optional Darwin arm64 Basic worker image, separate from the stock ABI3.

Loading an image is not a grant to dispatch it. The Basic read owner must
still admit stacks and the current operation, validate provenance and Stop,
and select it only after comparing the genuine stock kernel. No caller
chooses this path simply because the image exists.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

from .basic_native_kernel import _architecture


WORKER_ABI = 1
WORKERS_UNAVAILABLE = 10
WORKER_LIBRARY = "omni_basic_radix3_workers_kernel.dylib"
WORKER_MANIFEST = "basic-cpu-workers-manifest.json"
WORKER_SOURCE = "basic_radix3_workers.cpp"
STOCK_SOURCE = "basic_radix3.cpp"
ABI_EXPORT = "omni_basic_radix3_workers_kernel_abi"
FORWARD_EXPORT = "omni_basic_radix3_forward_workers_f32"
FORMAT = "omni-basic-abi3-cpu-workers"
_MAX_LIBRARY = 2 * 1024 * 1024
_MAX_SOURCE = 512 * 1024
_ARGUMENTS = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64,
    ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p,
    ctypes.c_uint64, ctypes.c_int)


def cpu_worker_runtime_supported():
    return sys.platform == "darwin" and _architecture() == "arm64"


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _plain_bytes(path, maximum):
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or not 1 <= before.st_size <= maximum:
        raise ValueError("Basic CPU worker requires a plain file of bounded extent: " + path.name)
    expected = _stamp(before)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if _stamp(os.fstat(fd)) != expected:
            raise ValueError("Basic CPU worker input changed before its verified read")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(before.st_size + 1)
        if len(raw) != before.st_size or _stamp(os.fstat(fd)) != expected or _stamp(path.lstat()) != expected:
            raise ValueError("Basic CPU worker input changed during its verified read")
        return raw, expected
    finally:
        os.close(fd)


def qualified_cpu_worker_manifest(image, worker_source, stock_source, macho_payload_sha256):
    """Manifest of the exact compiler inputs and output, not model state."""
    return {"format": FORMAT, "version": 1, "abi": WORKER_ABI, "stockAbi": 3,
        "platform": "darwin", "architecture": "arm64", "file": WORKER_LIBRARY,
        "sha256": hashlib.sha256(image).hexdigest(),
        "sourceSha256": hashlib.sha256(worker_source).hexdigest(),
        "stockSourceSha256": hashlib.sha256(stock_source).hexdigest(),
        "machoPayloadVersion": 1, "machoPayloadSha256": macho_payload_sha256}


def load_basic_cpu_worker_kernel(directory=None):
    """None when absent/unsupported; never use an unverifiable present pair."""
    if not cpu_worker_runtime_supported():
        return None
    directory = (Path(__file__).with_name("native") if directory is None else Path(directory)).absolute()
    library, manifest = directory / WORKER_LIBRARY, directory / WORKER_MANIFEST
    if not os.path.lexists(library) and not os.path.lexists(manifest):
        return None
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError("Basic CPU worker pair must live in a plain directory")
    root_stamp = _stamp(directory.lstat())
    raw, image_stamp = _plain_bytes(library, _MAX_LIBRARY)
    metadata, manifest_stamp = _plain_bytes(manifest, 16384)
    sources = Path(__file__).with_name("kernels")
    worker, worker_stamp = _plain_bytes(sources / WORKER_SOURCE, _MAX_SOURCE)
    stock, stock_stamp = _plain_bytes(sources / STOCK_SOURCE, _MAX_SOURCE)
    value = json.loads(metadata)
    payload = value.get("machoPayloadSha256") if type(value) is dict else None
    # Build finalization checks the normalized payload before it reseals the
    # complete final file. Runtime still requires that exact full-file hash.
    if (type(payload) is not str or len(payload) != 64 or any(c not in "0123456789abcdef" for c in payload)
            or any(type(value.get(name)) is not int for name in ("version", "abi", "stockAbi", "machoPayloadVersion"))
            or value != qualified_cpu_worker_manifest(raw, worker, stock, payload)):
        raise ValueError("Basic CPU worker compiler/source/artifact identity is incompatible")
    expected_files = ((directory, root_stamp), (library, image_stamp), (manifest, manifest_stamp),
        (sources / WORKER_SOURCE, worker_stamp), (sources / STOCK_SOURCE, stock_stamp))

    def require_current():
        if any(_stamp(path.lstat()) != expected for path, expected in expected_files):
            raise ValueError("Basic CPU worker compiler pair changed during binding")

    require_current()
    image = ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL)
    version, forward = getattr(image, ABI_EXPORT), getattr(image, FORWARD_EXPORT)
    version.argtypes, version.restype = [], ctypes.c_int
    if version() != WORKER_ABI:
        raise ValueError("Basic CPU worker exported an incompatible ABI")
    forward.argtypes, forward.restype = list(_ARGUMENTS), ctypes.c_int
    require_current()
    return image, forward
