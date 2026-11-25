"""Stdlib-only loader for separate Basic TABLE ABI4; never builds/downloads.

Canonical learned bytes remain radix3-g128-f16 v1. ABI3's matrix artifact and
loader are unchanged. Directory overrides are process-private trusted install
or test-build dependencies, never imported model/RPC/JSON authority.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import sys

from .basic_native_kernel import _architecture, _sha


BASIC_TABLE_ABI = 4
BASIC_TABLE_SCRATCH_BYTES = 2208
BASIC_TABLE_SCRATCH_ALIGNMENT = 8
BASIC_TABLE_EXPORTS = ("omni_basic_radix3_gather_f32", "omni_basic_radix3_column_norms_f32",
    "omni_basic_radix3_column_scores_f32", "omni_basic_radix3_nearest_i64", "omni_basic_radix3_score_input_gradient_f32")
_FIELDS = {"format", "version", "abi", "file", "sha256", "sourceSha256", "platform", "architecture",
    "scratchBytes", "scratchAlignment", "canonicalFormat", "canonicalVersion"}


def basic_table_library_name():
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    return "omni_basic_radix3_tables_kernel" + suffix


def load_basic_table_kernel(directory=None):
    directory = Path(__file__).with_name("native") if directory is None else Path(directory)
    path, pointer = directory / basic_table_library_name(), directory / "basic-tables-manifest.json"
    if not path.exists(): return None
    if path.is_symlink() or not path.is_file() or pointer.is_symlink() or not pointer.is_file():
        raise RuntimeError("Basic table kernel needs its plain trusted artifact/manifest")
    with pointer.open("rb") as stream: raw = stream.read(16385)
    if len(raw) > 16384: raise RuntimeError("Basic table manifest exceeds bounded metadata")
    manifest = json.loads(raw.decode("utf-8"))
    fields = _FIELDS | ({"machoPayloadVersion", "machoPayloadSha256"} if sys.platform == "darwin" else set())
    if (type(manifest) is not dict or set(manifest) != fields or manifest["format"] != "omni-basic-table-native-kernel"
            or type(manifest["version"]) is not int or manifest["version"] != 1
            or type(manifest["abi"]) is not int or manifest["abi"] != BASIC_TABLE_ABI
            or manifest["file"] != path.name or manifest["platform"] != sys.platform or manifest["architecture"] != _architecture()
            or type(manifest["scratchBytes"]) is not int or manifest["scratchBytes"] != BASIC_TABLE_SCRATCH_BYTES
            or type(manifest["scratchAlignment"]) is not int or manifest["scratchAlignment"] != BASIC_TABLE_SCRATCH_ALIGNMENT
            or manifest["canonicalFormat"] != "omni-basic-radix3-g128-f16"
            or type(manifest["canonicalVersion"]) is not int or manifest["canonicalVersion"] != 1):
        raise RuntimeError("Basic table kernel identity/ABI/canonical format is incompatible")
    for name in ("sha256", "sourceSha256") + (("machoPayloadSha256",) if sys.platform == "darwin" else ()):
        value = manifest[name]
        if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise RuntimeError("Basic table manifest has an invalid digest")
    if sys.platform == "darwin" and (type(manifest["machoPayloadVersion"]) is not int or manifest["machoPayloadVersion"] != 1):
        raise RuntimeError("Basic table manifest has an invalid Mach-O payload declaration")
    source = Path(__file__).with_name("kernels") / "basic_tables.cpp"
    if source.is_symlink() or not source.is_file() or _sha(source) != manifest["sourceSha256"] or _sha(path) != manifest["sha256"]:
        raise RuntimeError("Basic table source/binary integrity verification failed")
    library = ctypes.CDLL(str(path))
    library.omni_basic_radix3_tables_kernel_abi.restype = ctypes.c_int
    if library.omni_basic_radix3_tables_kernel_abi() != BASIC_TABLE_ABI:
        raise RuntimeError("Basic table exported ABI is incompatible")
    p, u, i, b = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64, ctypes.c_int32
    signatures = (
        [p, u, p, u, i, i, p, u, b, b, i, i, i, p, u, p, u],
        [p, u, p, u, i, i, i, i, p, u, p, u],
        [p, u, p, u, p, u, i, i, i, i, i, p, u, p, u],
        [p, u, p, u, p, u, i, i, i, p, u, p, u],
        [p, u, p, u, p, u, i, i, i, i, i, p, u, p, u],
    )
    for name, signature in zip(BASIC_TABLE_EXPORTS, signatures):
        function = getattr(library, name)
        function.argtypes, function.restype = signature, ctypes.c_int
    return library


__all__ = ["BASIC_TABLE_ABI", "BASIC_TABLE_SCRATCH_BYTES", "BASIC_TABLE_SCRATCH_ALIGNMENT", "BASIC_TABLE_EXPORTS",
    "basic_table_library_name", "load_basic_table_kernel"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
