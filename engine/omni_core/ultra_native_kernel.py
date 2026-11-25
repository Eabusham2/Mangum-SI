"""Explicit, integrity-checked CPU ABI2 dispatch for Ultra packed contacts.

Never compiles/downloads on load and never changes the existing ABI1 loader.
Callers own RCC admission and placement. All temporary vectors are bounded;
the learned authority stays in the codec's immutable packed byte streams.
"""
from __future__ import annotations

import ctypes
import hashlib
from functools import lru_cache
import json
import math
from numbers import Real
from pathlib import Path
import re
import platform
import sys
import sysconfig
from typing import Sequence

from .ultra_connections import UltraConnectionMatrix


MAX_INVOCATION_VECTOR_ELEMENTS = 65536
_PACKAGED_F64_FORWARD = None
_PACKAGED_F64_ADJOINT = None
_F64_ARGTYPES = (ctypes.c_void_p,) * 4 + (ctypes.c_int64,) * 6 + (ctypes.c_void_p,)
_ERRORS = {1: "reserved or corrupt Ultra contact code", 2: "Ultra kernel dimensions or lengths overflow",
           3: "Ultra kernel is missing a required pointer", 4: "Ultra activity is nonfinite"}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _runtime_architecture():
    if sys.platform == "win32":
        selected = sysconfig.get_platform().lower()
        return {"win-amd64": "x86_64", "win-arm64": "arm64"}.get(selected)
    return {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine().lower())


def _load_packaged_ultra_kernel(module_root, *, required):
    root = Path(module_root)
    directory = root / "native"
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    library, pointer = directory / ("omni_ultra_packed_kernel" + suffix), directory / "ultra-manifest.json"
    if not library.exists() and not pointer.exists():
        if required:
            raise RuntimeError("Packaged Ultra CPU kernel is missing; no runtime build or legacy substitution is allowed")
        return None
    if pointer.is_symlink() or not pointer.is_file() or pointer.stat().st_size > 16384:
        raise ValueError("Ultra CPU kernel manifest custody is invalid")
    manifest = json.loads(pointer.read_text(encoding="utf-8"))
    fields = {"abi", "platform", "architecture", "sourceSha256", "sha256", "file"}
    if sys.platform == "darwin": fields |= {"machoPayloadVersion", "machoPayloadSha256"}
    if (type(manifest) is not dict or set(manifest) != fields or type(manifest["abi"]) is not int
            or manifest["abi"] != 2 or manifest["file"] != library.name or manifest["platform"] != sys.platform
            or _runtime_architecture() is None or manifest["architecture"] != _runtime_architecture()
            or any(type(manifest[key]) is not str or _SHA256.fullmatch(manifest[key]) is None
                for key in ("sha256", "sourceSha256"))):
        raise ValueError("Ultra CPU kernel manifest ABI/platform/source identity is invalid")
    if sys.platform == "darwin" and (type(manifest["machoPayloadVersion"]) is not int
            or manifest["machoPayloadVersion"] != 1 or type(manifest["machoPayloadSha256"]) is not str
            or _SHA256.fullmatch(manifest["machoPayloadSha256"]) is None):
        raise ValueError("Ultra CPU kernel Mach-O payload identity is invalid")
    source = root / "kernels/ultra_weighted_ternary.cpp"
    if source.is_symlink() or not source.is_file() or _digest(source) != manifest["sourceSha256"]:
        raise ValueError("Ultra CPU kernel must be rebuilt for its exact current source")
    return UltraNativeKernel(library, expected_sha256=manifest["sha256"])


@lru_cache(maxsize=1)
def load_packaged_ultra_kernel():
    """Load only the separate verified ABI2 artifact, without compiling."""
    global _PACKAGED_F64_FORWARD, _PACKAGED_F64_ADJOINT
    kernel = _load_packaged_ultra_kernel(Path(__file__).parent, required=bool(getattr(sys, "frozen", False)))
    _PACKAGED_F64_FORWARD = None
    _PACKAGED_F64_ADJOINT = None
    if (kernel is not None and sys.platform == "darwin" and sys.version_info[:3] == (3, 11, 9)
            and _runtime_architecture() == "arm64"):
        # Only the manifest-verified default loader can authorize passing
        # borrowed addresses to this particular initialized function object.
        library = kernel._library
        entry = vars(library).get("omni_ultra26_forward_f64")
        if (type(library) is ctypes.CDLL and type(entry) is library._FuncPtr
                and type(entry.argtypes) is list and tuple(entry.argtypes) == _F64_ARGTYPES
                and entry.restype is ctypes.c_int and entry.errcheck is None):
            _PACKAGED_F64_FORWARD = (kernel, library, entry, entry.argtypes)
        entry = vars(library).get("omni_ultra26_input_gradient_f64")
        if (type(library) is ctypes.CDLL and type(entry) is library._FuncPtr
                and type(entry.argtypes) is list and tuple(entry.argtypes) == _F64_ARGTYPES
                and entry.restype is ctypes.c_int and entry.errcheck is None):
            _PACKAGED_F64_ADJOINT = (kernel, library, entry, entry.argtypes)
    return kernel


class UltraNativeKernel:
    """A verified separate Ultra library, with no automatic build side effect."""

    def __init__(self, path: Path, *, expected_sha256: str):
        if not isinstance(expected_sha256, str) or _SHA256.fullmatch(expected_sha256) is None:
            raise ValueError("Ultra native library requires an explicit SHA256")
        path = Path(path)
        if path.is_symlink() or not path.is_file() or _digest(path) != expected_sha256:
            raise ValueError("Ultra native library integrity verification failed")
        library = ctypes.CDLL(str(path.resolve()))
        abi = library.omni_ultra_packed_kernel_abi
        abi.argtypes, abi.restype = [], ctypes.c_int
        if abi() != 2:
            raise ValueError("Ultra native kernel ABI is incompatible")
        for name in ("forward_i8", "forward_f32", "forward_f64", "input_gradient_f32", "input_gradient_f64",
                     "forward_i8_literal", "forward_f32_literal", "forward_f64_literal"):
            function = getattr(library, "omni_ultra26_" + name)
            function.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 6 + [ctypes.c_void_p]
            function.restype = ctypes.c_int
        validator = library.omni_ultra26_validate
        validator.argtypes = [ctypes.c_void_p, ctypes.c_int64] * 3 + [ctypes.c_int64] * 2
        validator.restype = ctypes.c_int
        self._library = library
        self.path, self.sha256 = path.resolve(), expected_sha256

    @staticmethod
    def _finish(code):
        if code:
            raise ValueError(_ERRORS.get(code, "Ultra native kernel rejected its invocation"))

    def validate(self, matrix: UltraConnectionMatrix) -> None:
        if not isinstance(matrix, UltraConnectionMatrix):
            raise TypeError("Ultra kernel requires the Ultra connection codec")
        self._finish(self._library.omni_ultra26_validate(
            ctypes.c_char_p(matrix.signs), len(matrix.signs),
            ctypes.c_char_p(matrix.strengths), len(matrix.strengths),
            ctypes.c_char_p(matrix.resistance), len(matrix.resistance), matrix.columns, matrix.rows))

    def _run(self, matrix, values, *, dtype, transpose):
        if not isinstance(matrix, UltraConnectionMatrix):
            raise TypeError("Ultra kernel requires the Ultra connection codec")
        if dtype not in {"i8", "f32", "f64"} or (transpose and dtype == "i8"):
            raise ValueError("unsupported Ultra kernel activity type")
        if not isinstance(values, (tuple, list)):
            raise ValueError("Ultra native invocation requires a bounded batch sequence")
        width = matrix.rows if transpose else matrix.columns
        returned = matrix.columns if transpose else matrix.rows
        count = len(values)
        if max(count * width, count * returned) > MAX_INVOCATION_VECTOR_ELEMENTS:
            raise ValueError("Ultra native invocation requires smaller admitted activity tiles")
        for vector in values:
            if not isinstance(vector, (tuple, list)) or len(vector) != width:
                raise ValueError("Ultra native activity has the wrong shape")
            for value in vector:
                if dtype == "i8":
                    if type(value) is not int or not -128 <= value <= 127:
                        raise ValueError("Ultra i8 input must contain signed bytes")
                elif isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                    raise ValueError("Ultra floating input must be finite")
        item = {"i8": ctypes.c_int8, "f32": ctypes.c_float, "f64": ctypes.c_double}[dtype]
        output_item = ctypes.c_int64 if dtype == "i8" else item
        inputs = (item * (count * width))(*(value for vector in values for value in vector))
        if dtype != "i8" and any(not math.isfinite(value) for value in inputs):
            raise ValueError("Ultra activity overflows the requested floating representation")
        output = (output_item * (count * returned))()
        from .acceleration import acceleration_enabled
        name = ("input_gradient_" if transpose else "forward_") + dtype
        if not transpose and not acceleration_enabled():
            name += "_literal"
        self._finish(getattr(self._library, "omni_ultra26_" + name)(
            inputs, ctypes.c_char_p(matrix.signs), ctypes.c_char_p(matrix.strengths),
            ctypes.c_char_p(matrix.resistance), count, matrix.columns, matrix.rows,
            len(matrix.signs), len(matrix.strengths), len(matrix.resistance), output))
        # ABI2 reads base streams directly. Independent repeated contacts must
        # remain separate contributions, not disappear or be coalesced to26.
        for contact in matrix.parallel.iter_contacts():
            for sample, vector in enumerate(values):
                index = sample * returned + (contact.column if transpose else contact.row)
                source = contact.row if transpose else contact.column
                addition = vector[source] if dtype == "i8" else inputs[sample * width + source]
                updated = output[index] + addition * contact.weight
                if dtype == "i8" and not -(1 << 63) <= updated < (1 << 63):
                    raise ValueError("Ultra repeated-contact integer accumulation overflow")
                output[index] = updated
        if dtype != "i8" and any(not math.isfinite(value) for value in output):
            raise ValueError("Ultra floating accumulation overflow")
        # Match the reference operator's public batch shape on either backend.
        return [[output[sample * returned + index] for index in range(returned)]
                for sample in range(count)]

    def forward(self, matrix: UltraConnectionMatrix, values: Sequence, *, dtype="f64"):
        return self._run(matrix, values, dtype=dtype, transpose=False)

    def input_gradient(self, matrix: UltraConnectionMatrix, values: Sequence, *, dtype="f64"):
        return self._run(matrix, values, dtype=dtype, transpose=True)


class UltraProjectionExecutor:
    """Explicit owner-injected dispatch; a missing native kernel is truthful.

    Both paths execute over the same packed learned authority. No fallback may
    reinterpret it as the legacy16codec or build a float master-weight matrix.
    ``reserve`` is a short-lived scratch reservation; resident owner charges
    belong to the containing runtime and remain separate.
    """

    def __init__(self, *, native: UltraNativeKernel | None = None, reserve=None):
        self.native, self.reserve = native, reserve

    def _run(self, matrix, values, *, transpose):
        if not isinstance(values, (tuple, list)):
            raise ValueError("Ultra projection requires a bounded activity batch")
        if not isinstance(matrix, UltraConnectionMatrix):
            raise TypeError("Ultra projection requires Ultra packed contacts")
        elements = len(values) * (matrix.rows + matrix.columns)
        if elements > MAX_INVOCATION_VECTOR_ELEMENTS:
            raise ValueError("Ultra projection needs smaller admitted activity tiles")
        release = self.reserve(16 * elements + 4096, "Ultra packed projection scratch") if self.reserve else lambda: None
        if not callable(release):
            raise TypeError("Ultra projection reservation must return a release callback")
        try:
            if self.native is not None:
                return (self.native.input_gradient if transpose else self.native.forward)(matrix, values)
            return (matrix.input_gradient if transpose else matrix.forward)(values)
        finally:
            release()

    def forward(self, matrix, values):
        return self._run(matrix, values, transpose=False)

    def input_gradient(self, matrix, values):
        return self._run(matrix, values, transpose=True)

    def status(self):
        return {"backend": "cpu-native-ultra-abi2" if self.native is not None else "bounded-packed-reference",
                "nativeVerified": self.native is not None,
                "kernelSha256": self.native.sha256 if self.native is not None else None}


from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
