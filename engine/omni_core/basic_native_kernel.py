"""Stdlib-only loader for Basic's SEPARATE CPU radix3 ABI3 artifact.

Loading never builds, downloads, imports Torch or selects a model. The optional
directory is a trusted installation/build caller path, NEVER serialized model,
renderer, RPC or imported-data authority. This arithmetic primitive does not
own/admit operands: its future typed owner must pin source/input/output/scratch
allocations and prevent mutation for the whole native call (including both
output passes). No Basic live-owner/device/training acceptance is implied.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import platform
import sys
import sysconfig


BASIC_KERNEL_ABI = 3
BASIC_SCRATCH_BYTES = 160
BASIC_SCRATCH_ALIGNMENT = 4
BASIC_EXPORTS = ("omni_basic_radix3_validate", "omni_basic_radix3_forward_f32", "omni_basic_radix3_input_gradient_f32",
    "omni_basic_radix3_forward_f32_literal", "omni_basic_radix3_input_gradient_f32_literal")
_FIELDS = {"format", "version", "abi", "file", "sha256", "sourceSha256", "platform", "architecture",
    "scratchBytes", "scratchAlignment"}
_MACHO_FIELDS = {"machoPayloadVersion", "machoPayloadSha256"}


class BasicNativeKernelError(RuntimeError):
    def __init__(self, code):
        labels = {1: "invalid dimensions/overflow", 2: "wrong exact buffer extent", 3: "invalid ternary rank",
            4: "noncanonical final padding", 5: "invalid shared FP16 scale", 6: "scratch extent/alignment",
            7: "pointer range/alignment/alias", 8: "nonfinite activity", 9: "unrepresentable F32 output"}
        super().__init__("Basic native kernel refused " + labels.get(code, "unknown status"))
        self.code = code


def require_basic_kernel_success(code):
    if type(code) is not int or code != 0:
        raise BasicNativeKernelError(code)


def basic_library_name():
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    return "omni_basic_radix3_kernel" + suffix


def _architecture():
    if ctypes.sizeof(ctypes.c_void_p) != 8 or sys.byteorder != "little":
        raise RuntimeError("Basic native CPU kernel requires a little-endian 64-bit process")
    value = sysconfig.get_platform().lower() if sys.platform == "win32" else platform.machine().lower()
    if value in {"win-amd64", "x86_64", "amd64"}: return "x86_64"
    if value in {"win-arm64", "arm64", "aarch64"}: return "arm64"
    raise RuntimeError("Basic native CPU kernel has no qualified process architecture")


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(65536)
            if not block: return digest.hexdigest()
            digest.update(block)


def load_basic_native_kernel(directory=None):
    directory = Path(__file__).with_name("native") if directory is None else Path(directory)
    path = directory / basic_library_name()
    if not path.exists(): return None
    manifest_path = directory / "basic-manifest.json"
    if path.is_symlink() or not path.is_file() or manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError("Basic native kernel requires its plain trusted artifact/manifest")
    with manifest_path.open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise RuntimeError("Basic native kernel manifest exceeds bounded metadata")
    manifest = json.loads(raw.decode("utf-8"))
    fields = set(manifest) if type(manifest) is dict else set()
    expected = _FIELDS | (_MACHO_FIELDS if sys.platform == "darwin" else set())
    if (fields != expected or manifest["format"] != "omni-basic-native-kernel" or type(manifest["version"]) is not int
            or manifest["version"] != 1 or type(manifest["abi"]) is not int or manifest["abi"] != BASIC_KERNEL_ABI
            or manifest["file"] != path.name or manifest["platform"] != sys.platform or manifest["architecture"] != _architecture()
            or type(manifest["scratchBytes"]) is not int or manifest["scratchBytes"] != BASIC_SCRATCH_BYTES
            or type(manifest["scratchAlignment"]) is not int or manifest["scratchAlignment"] != BASIC_SCRATCH_ALIGNMENT):
        raise RuntimeError("Basic native kernel manifest identity/ABI is incompatible")
    for name in ("sha256", "sourceSha256") + (("machoPayloadSha256",) if sys.platform == "darwin" else ()):
        value = manifest[name]
        if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise RuntimeError("Basic native kernel manifest digest is invalid")
    if sys.platform == "darwin" and (type(manifest["machoPayloadVersion"]) is not int or manifest["machoPayloadVersion"] != 1):
        raise RuntimeError("Basic native kernel Mach-O payload declaration is invalid")
    source = Path(__file__).with_name("kernels") / "basic_radix3.cpp"
    if source.is_symlink() or not source.is_file() or _sha(source) != manifest["sourceSha256"] or _sha(path) != manifest["sha256"]:
        raise RuntimeError("Basic native kernel source/binary integrity verification failed")
    library = ctypes.CDLL(str(path))
    library.omni_basic_radix3_kernel_abi.restype = ctypes.c_int
    if library.omni_basic_radix3_kernel_abi() != BASIC_KERNEL_ABI:
        raise RuntimeError("Basic native kernel exported ABI is incompatible")
    library.omni_basic_radix3_validate.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
    library.omni_basic_radix3_validate.restype = ctypes.c_int
    arguments = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
    for name in BASIC_EXPORTS[1:]:
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, ctypes.c_int
    return library


__all__ = ["BASIC_KERNEL_ABI", "BASIC_SCRATCH_BYTES", "BASIC_SCRATCH_ALIGNMENT", "BASIC_EXPORTS",
    "BasicNativeKernelError", "basic_library_name", "load_basic_native_kernel", "require_basic_kernel_success"]


if __package__:
    # The helper-only registry is stdlib-only at import. Do not register
    # tensor modules, load an artifact, or inspect inputs from this footer.
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
