"""Stdlib-only loader for separate CPU scalar/RMS ABI5; no runtime build."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import sys

from .basic_native_kernel import _architecture, _sha
from .basic_gain_layout import GAIN_MATH


BASIC_GAIN_ABI, BASIC_GAIN_SCRATCH_BYTES, BASIC_GAIN_SCRATCH_ALIGNMENT = 5, 160, 4
BASIC_GAIN_EXPORTS = ("omni_basic_radix3_rms_forward_f32", "omni_basic_radix3_rms_backward_f32",
    "omni_basic_radix3_scalar_forward_f32", "omni_basic_radix3_scalar_backward_f32", "omni_basic_radix3_rms_gain_gradient_f32")
_FIELDS = {"format", "version", "abi", "file", "sha256", "sourceSha256", "platform", "architecture",
    "scratchBytes", "scratchAlignment", "canonicalFormat", "canonicalVersion", "math"}


def basic_gain_library_name():
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    return "omni_basic_radix3_gains_kernel" + suffix


def load_basic_gain_kernel(directory=None):
    directory = Path(__file__).with_name("native") if directory is None else Path(directory)
    path, pointer = directory / basic_gain_library_name(), directory / "basic-gains-manifest.json"
    if not path.exists(): return None
    if path.is_symlink() or not path.is_file() or pointer.is_symlink() or not pointer.is_file():
        raise RuntimeError("Basic gain kernel needs its plain trusted artifact/manifest")
    with pointer.open("rb") as stream: raw = stream.read(16385)
    if len(raw) > 16384: raise RuntimeError("Basic gain manifest exceeds bounded metadata")
    value = json.loads(raw.decode("utf-8"))
    fields = _FIELDS | ({"machoPayloadVersion", "machoPayloadSha256"} if sys.platform == "darwin" else set())
    if (type(value) is not dict or set(value) != fields or value["format"] != "omni-basic-gain-native-kernel"
            or type(value["version"]) is not int or value["version"] != 1 or type(value["abi"]) is not int or value["abi"] != 5
            or value["file"] != path.name or value["platform"] != sys.platform or value["architecture"] != _architecture()
            or type(value["scratchBytes"]) is not int or value["scratchBytes"] != 160
            or type(value["scratchAlignment"]) is not int or value["scratchAlignment"] != 4
            or value["canonicalFormat"] != "omni-basic-radix3-g128-f16" or type(value["canonicalVersion"]) is not int
            or value["canonicalVersion"] != 1 or value["math"] != GAIN_MATH):
        raise RuntimeError("Basic gain kernel has another closed ABI/math/canonical convention")
    for name in ("sha256", "sourceSha256") + (("machoPayloadSha256",) if sys.platform == "darwin" else ()):
        encoded = value[name]
        if type(encoded) is not str or len(encoded) != 64 or any(c not in "0123456789abcdef" for c in encoded):
            raise RuntimeError("Basic gain manifest has another digest")
    if sys.platform == "darwin" and (type(value["machoPayloadVersion"]) is not int or value["machoPayloadVersion"] != 1):
        raise RuntimeError("Basic gain manifest has another Mach-O payload declaration")
    source = Path(__file__).with_name("kernels") / "basic_gains.cpp"
    if source.is_symlink() or not source.is_file() or _sha(source) != value["sourceSha256"] or _sha(path) != value["sha256"]:
        raise RuntimeError("Basic gain source/binary integrity verification failed")
    library = ctypes.CDLL(str(path))
    library.omni_basic_radix3_gains_kernel_abi.restype = ctypes.c_int
    if library.omni_basic_radix3_gains_kernel_abi() != 5: raise RuntimeError("Basic gain exported ABI is incompatible")
    p, u, i, d = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64, ctypes.c_double
    signatures = ([p,u,p,u,p,u,i,i,d,p,u,p,u], [p,u,p,u,p,u,p,u,i,i,d,p,u,p,u,p,u],
        [p,u,p,u,i,d,p,u,p,u], [p,u,p,u,i,d,p,u,p,u,p,u], [p,u,p,u,p,u,i,i,i,i,p,u])
    for name, arguments in zip(BASIC_GAIN_EXPORTS, signatures):
        function = getattr(library, name); function.argtypes, function.restype = arguments, ctypes.c_int
    return library


__all__ = ["BASIC_GAIN_ABI", "BASIC_GAIN_SCRATCH_BYTES", "BASIC_GAIN_SCRATCH_ALIGNMENT", "BASIC_GAIN_EXPORTS",
    "basic_gain_library_name", "load_basic_gain_kernel"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
