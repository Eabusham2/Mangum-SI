"""Stdlib-only loader for separate Basic CONVOLUTION ABI6; never builds.

This arithmetic artifact grants no live owner, source, resource-policy,
autograd, persistence or whole-brain authority. Bias remains a separate real
table owner in the later factory join. ABI3/4/5 sources/artifacts stay unchanged.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import platform
import sys

from .basic_native_kernel import _architecture, _sha


BASIC_CONVOLUTION_ABI = 6
BASIC_CONVOLUTION_SCRATCH_BYTES = 160
BASIC_CONVOLUTION_SCRATCH_ALIGNMENT = 4
BASIC_CONVOLUTION_GEOMETRY_WORDS = 25
BASIC_CONVOLUTION_GEOMETRY_VERSION = 1
BASIC_CONVOLUTION_EXPORTS = ("omni_basic_radix3_convolution_forward_f32",
    "omni_basic_radix3_convolution_input_gradient_f32", "omni_basic_radix3_convolution_derivative_group_f32",
    "omni_basic_radix3_convolution_forward_f32_literal", "omni_basic_radix3_convolution_derivative_group_f32_literal")
_FIELDS = {"format", "version", "abi", "file", "sha256", "sourceSha256", "platform", "architecture",
    "scratchBytes", "scratchAlignment", "canonicalFormat", "canonicalVersion", "geometryWords", "geometryVersion"}
BASIC_CONVOLUTION_VISION_PROCESS = sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}
BASIC_CONVOLUTION_VISION_LIBRARY = "omni_basic_radix3_convolution_vision_kernel.dylib"
BASIC_CONVOLUTION_VISION_MANIFEST = "basic-convolution-vision-manifest.json"
BASIC_CONVOLUTION_VISION_SOURCE = "basic_convolution_vision.cpp"
BASIC_CONVOLUTION_VISION_EXPORTS = ("omni_basic_radix3_convolution_vision_forward_f32",)


def basic_convolution_library_name():
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    return "omni_basic_radix3_convolution_kernel" + suffix


def load_basic_convolution_kernel(directory=None):
    """Trusted install/temp directory only, never serialized DATA authority."""
    directory = Path(__file__).with_name("native") if directory is None else Path(directory)
    path = directory / basic_convolution_library_name()
    pointer = directory / "basic-convolution-manifest.json"
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_file() or pointer.is_symlink() or not pointer.is_file():
        raise RuntimeError("Basic convolution kernel needs its plain trusted artifact/manifest")
    with pointer.open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise RuntimeError("Basic convolution manifest exceeds bounded metadata")
    manifest = json.loads(raw.decode("utf-8"))
    fields = _FIELDS | ({"machoPayloadVersion", "machoPayloadSha256"} if sys.platform == "darwin" else set())
    if (type(manifest) is not dict or set(manifest) != fields
            or manifest["format"] != "omni-basic-convolution-native-kernel"
            or type(manifest["version"]) is not int or manifest["version"] != 1
            or type(manifest["abi"]) is not int or manifest["abi"] != BASIC_CONVOLUTION_ABI
            or manifest["file"] != path.name or manifest["platform"] != sys.platform or manifest["architecture"] != _architecture()
            or type(manifest["scratchBytes"]) is not int or manifest["scratchBytes"] != BASIC_CONVOLUTION_SCRATCH_BYTES
            or type(manifest["scratchAlignment"]) is not int or manifest["scratchAlignment"] != BASIC_CONVOLUTION_SCRATCH_ALIGNMENT
            or type(manifest["geometryWords"]) is not int or manifest["geometryWords"] != BASIC_CONVOLUTION_GEOMETRY_WORDS
            or type(manifest["geometryVersion"]) is not int or manifest["geometryVersion"] != BASIC_CONVOLUTION_GEOMETRY_VERSION
            or manifest["canonicalFormat"] != "omni-basic-radix3-g128-f16"
            or type(manifest["canonicalVersion"]) is not int or manifest["canonicalVersion"] != 1):
        raise RuntimeError("Basic convolution identity/ABI/geometry/canonical format is incompatible")
    for name in ("sha256", "sourceSha256") + (("machoPayloadSha256",) if sys.platform == "darwin" else ()):
        value = manifest[name]
        if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise RuntimeError("Basic convolution manifest has an invalid digest")
    if sys.platform == "darwin" and (type(manifest["machoPayloadVersion"]) is not int or manifest["machoPayloadVersion"] != 1):
        raise RuntimeError("Basic convolution manifest has an invalid Mach-O payload declaration")
    source = Path(__file__).with_name("kernels") / "basic_convolution.cpp"
    if source.is_symlink() or not source.is_file() or _sha(source) != manifest["sourceSha256"] or _sha(path) != manifest["sha256"]:
        raise RuntimeError("Basic convolution source/binary integrity verification failed")
    library = ctypes.CDLL(str(path))
    library.omni_basic_radix3_convolution_kernel_abi.argtypes = []
    library.omni_basic_radix3_convolution_kernel_abi.restype = ctypes.c_int
    if library.omni_basic_radix3_convolution_kernel_abi() != BASIC_CONVOLUTION_ABI:
        raise RuntimeError("Basic convolution exported ABI is incompatible")
    p, u, i = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64
    projection = [p, u, p, u, p, u, p, u, p, u, p, u]
    derivative = [p, u, p, u, p, u, i, p, u]
    signatures = (projection, projection, derivative, projection, derivative)
    for name, signature in zip(BASIC_CONVOLUTION_EXPORTS, signatures):
        function = getattr(library, name)
        function.argtypes, function.restype = signature, ctypes.c_int
    return library


def basic_convolution_vision_paths(directory=None):
    """Ordered source/binary proof for the optional installed convolution image."""
    home = Path(__file__).parent
    directory = home / "native" if directory is None else Path(directory)
    return (directory / BASIC_CONVOLUTION_VISION_LIBRARY, directory / BASIC_CONVOLUTION_VISION_MANIFEST,
        home / "kernels" / BASIC_CONVOLUTION_VISION_SOURCE, home / "kernels" / "basic_convolution.cpp")


def load_basic_convolution_vision_kernel(directory=None):
    """A plain trusted optional image; no fallback for partially installed or changed bytes."""
    if not BASIC_CONVOLUTION_VISION_PROCESS:
        return None
    path, pointer, source, stock = basic_convolution_vision_paths(directory)
    present = tuple(value.exists() or value.is_symlink() for value in (path, pointer))
    if present == (False, False):
        return None
    if not all(value.is_file() and not value.is_symlink() for value in (path, pointer, source, stock)):
        raise RuntimeError("Basic vision convolution needs its plain companion and both exact sources")
    with pointer.open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise RuntimeError("Basic vision convolution manifest exceeds bounded metadata")
    record = json.loads(raw.decode("utf-8"))
    expected = {
        "format": "omni-basic-convolution-vision-native-kernel",
        "version": 1, "abi": BASIC_CONVOLUTION_ABI, "file": path.name, "platform": "darwin", "architecture": "arm64",
        "scratchBytes": BASIC_CONVOLUTION_SCRATCH_BYTES, "scratchAlignment": BASIC_CONVOLUTION_SCRATCH_ALIGNMENT,
        "geometryWords": BASIC_CONVOLUTION_GEOMETRY_WORDS, "geometryVersion": BASIC_CONVOLUTION_GEOMETRY_VERSION,
        "canonicalFormat": "omni-basic-radix3-g128-f16", "canonicalVersion": 1, "machoPayloadVersion": 1,
    }
    digests = ("sha256", "sourceSha256", "stockSourceSha256", "machoPayloadSha256")
    if (type(record) is not dict or set(record) != set(expected).union(digests)
            or _architecture() != "arm64"
            or any(type(record[key]) is not type(value) or record[key] != value for key, value in expected.items())):
        raise RuntimeError("Basic vision convolution identity/ABI/geometry/canonical format is incompatible")
    for key in digests:
        value = record[key]
        if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise RuntimeError("Basic vision convolution manifest has an invalid digest")
    if (_sha(source) != record["sourceSha256"] or _sha(stock) != record["stockSourceSha256"]
            or _sha(path) != record["sha256"]):
        raise RuntimeError("Basic vision convolution sources/binary integrity verification failed")
    library = ctypes.CDLL(str(path))
    abi = library.omni_basic_radix3_convolution_vision_kernel_abi
    abi.argtypes, abi.restype = [], ctypes.c_int
    if abi() != BASIC_CONVOLUTION_ABI:
        raise RuntimeError("Basic vision convolution exported ABI is incompatible")
    function = getattr(library, BASIC_CONVOLUTION_VISION_EXPORTS[0])
    function.argtypes, function.restype = [ctypes.c_void_p, ctypes.c_uint64] * 6, ctypes.c_int
    return library


__all__ = ["BASIC_CONVOLUTION_ABI", "BASIC_CONVOLUTION_SCRATCH_BYTES", "BASIC_CONVOLUTION_SCRATCH_ALIGNMENT",
    "BASIC_CONVOLUTION_GEOMETRY_WORDS", "BASIC_CONVOLUTION_GEOMETRY_VERSION", "BASIC_CONVOLUTION_EXPORTS",
    "basic_convolution_library_name", "load_basic_convolution_kernel", "BASIC_CONVOLUTION_VISION_PROCESS",
    "BASIC_CONVOLUTION_VISION_LIBRARY", "BASIC_CONVOLUTION_VISION_MANIFEST", "BASIC_CONVOLUTION_VISION_SOURCE",
    "BASIC_CONVOLUTION_VISION_EXPORTS", "basic_convolution_vision_paths", "load_basic_convolution_vision_kernel"]
