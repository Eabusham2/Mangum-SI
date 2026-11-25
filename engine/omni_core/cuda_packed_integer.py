"""Optional ahead-of-time CUDA/HIP integer kernel for an owned GPU window.

No build/download/probe on import or missing-artifact lookup. Only the existing
cooperative projection owner calls this path, after admitting/uploads inside
its Main-granted GPU window. The kernel body performs no dynamic allocation or
BLAS workspace creation; vendor module/JIT residency has its own measured
process lifetime. The caller owns output, status and stream. Missing support
returns None so the original same-device integer implementation remains in use.
This is Standard-I8 support, not a whole-brain CUDA/HIP qualification claim.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import NamedTuple
from contextvars import ContextVar

import torch


_SOURCES = ("packed_device_integer.h", "packed_device_integer.cu")
_ROW_TILE, _COLUMN_TILE, _BATCH_TILE = 64, 256, 8
_CUDA_BATCH_TILE = 32
_GRAPH_HOST_BYTES = 1024 * 1024
_GRAPH_SYMBOLS = ("omni_packed_cuda_graph_create", "omni_packed_cuda_graph_replay", "omni_packed_cuda_graph_destroy")
_SMALL_GRAPH_SYMBOLS = ("omni_packed_cuda_small_graph_create", *_GRAPH_SYMBOLS[1:])
_SMALL_GRAPH_BANK_WORDS = 1 + 2 * _CUDA_BATCH_TILE  # SmallDecodeBank, 8 bytes per word.
ABI = 1
_HASH_CHUNK_BYTES, _MANIFEST_BYTES, _SOURCE_BYTES = 16384, 4096, 65536
_LOADING_SCOPE = ContextVar("owned_native_device_integer_loader", default=None)
_UNAVAILABLE_BACKENDS = set()


class _Kernel(NamedTuple):
    library: object
    bindings: object
    sample_tile: int = _BATCH_TILE
    graph_bindings: object = None
    small_graph_bindings: object = None


def _bound_tile(kernel):
    from .basic_kernel_bindings import require_basic_kernel_bindings
    if type(kernel) is not _Kernel:
        raise TypeError("packed device integer requires its original verified CABI binding")
    try:
        return require_basic_kernel_bindings(kernel.bindings, kernel.library)[0]
    except (RuntimeError, TypeError) as error:
        raise RuntimeError("packed device integer original target/prototype changed") from error


class _CudaProjectionGraph:
    """Keep all captured storage and graph handles until the real window fence."""

    def __init__(self, scope, kernel, retained, *, small=False):
        self.kernel, self.retained = kernel, retained
        self.small = small
        self.device = retained[0].device
        self.handle = ctypes.c_void_p()
        self.host = scope.observer.policy.reserve_ram(_GRAPH_HOST_BYTES, "owned CUDA projection graph metadata")

    def _symbols(self):
        from .basic_kernel_bindings import require_basic_kernel_bindings
        bindings = self.kernel.small_graph_bindings if self.small else self.kernel.graph_bindings
        return require_basic_kernel_bindings(bindings, self.kernel.library)

    def create(self, width, rows, stream):
        activity, signs, states, output, status = self.retained
        create = self._symbols()[0]
        code = create(activity.data_ptr(), signs.data_ptr(), None if states is None else states.data_ptr(),
            activity.shape[0], width, rows,
            output.data_ptr(), status.data_ptr(), stream, ctypes.byref(self.handle))
        if code == 4:
            # Capture did not execute anything. A refused destroy must still
            # stay on the original scope; never continue with uncertain custody.
            self.retire()
            return False
        if code or not self.handle.value:
            raise RuntimeError("packed CUDA projection capture failed with status " + str(code))
        return True

    def replay(self, stream):
        code = self._symbols()[1](self.handle, stream)
        if code == 5 and self.small: return True  # Fenced original reserved-sign word.
        if code: raise RuntimeError("packed CUDA projection replay failed with status " + str(code))
        return False

    def retire(self):
        if self.handle.value:
            with torch.cuda.device(self.device):
                code = self._symbols()[2](self.handle)
            if code: raise RuntimeError("packed CUDA projection graph still awaits retirement")
            self.handle.value = None
        self.retained = ()
        if self.host is not None:
            self.host.release()
            self.host = None


def source_identity(directory):
    digest = hashlib.sha256()
    total = 0
    for name in _SOURCES:
        digest.update(name.encode("ascii") + b"\0")
        with (directory / name).open("rb") as stream:
            for block in iter(lambda: stream.read(_HASH_CHUNK_BYTES), b""):
                total += len(block)
                if total > _SOURCE_BYTES:
                    raise RuntimeError("packed device integer source metadata exceeds its admitted envelope")
                digest.update(block)
    return digest.hexdigest()


def _artifact_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_HASH_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _backend():
    if getattr(torch.version, "hip", None): return "hip"
    if getattr(torch.version, "cuda", None): return "cuda"
    return None


def _name(backend):
    return "omni_" + backend + "_packed_integer" + (".dll" if sys.platform == "win32" else ".so")


def artifact_present():
    backend = _backend()
    if backend is None or backend in _UNAVAILABLE_BACKENDS: return False
    return _artifact_files_present(backend)


def graph_candidate_geometry(activity, states, width, rows):
    if _backend() != "cuda": return False
    samples = activity.shape[0]
    supported = (1 <= samples <= _CUDA_BATCH_TILE or states is not None
        and 64 <= samples <= 512 and samples % _CUDA_BATCH_TILE == 0)
    return (supported and rows % _ROW_TILE == 0
        and width % _COLUMN_TILE == 0 and 4 <= rows // _ROW_TILE * (width // _COLUMN_TILE) <= 65536)


@lru_cache(maxsize=2)
def _artifact_files_present(backend):
    directory = Path(__file__).parent / "native"
    return (directory / _name(backend)).is_file() and (directory / (backend + "-integer-manifest.json")).is_file()


@lru_cache(maxsize=2)
def _library(backend):
    root = Path(__file__).parent
    directory = root / "native"
    name = _name(backend)
    artifact = directory / name
    pointer = directory / (backend + "-integer-manifest.json")
    if not artifact.is_file() or not pointer.is_file(): return None
    with pointer.open("rb") as stream:
        raw = stream.read(_MANIFEST_BYTES + 1)
    if len(raw) > _MANIFEST_BYTES:
        raise RuntimeError("packed device integer manifest exceeds its admitted metadata envelope")
    try: manifest = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise RuntimeError("packed device integer manifest is invalid") from error
    expected = {"format": "omni-packed-device-integer", "version": 1, "abi": ABI,
        "backend": backend, "platform": sys.platform, "architecture": platform.machine().lower(), "file": name,
        "operations": ["standard16-i8-to-i64"]}
    if type(manifest) is not dict or len(manifest) > 16 or any(type(manifest.get(key)) is not type(value) or manifest.get(key) != value for key, value in expected.items()):
        raise RuntimeError("packed device integer artifact has a foreign ABI/platform/backend")
    optional = {"compiler", "deviceQualificationPerformed", "runtimeToolchainRequired", "kernelDynamicDeviceAllocations", "sharedScratchBytesPerBlock"}
    if (set(manifest) - (set(expected) | optional | {"sourceSha256", "sha256"})
            or any(type(manifest.get(key)) is not str or len(manifest[key]) != 64
                or any(character not in "0123456789abcdef" for character in manifest[key]) for key in ("sourceSha256", "sha256"))
            or "compiler" in manifest and (type(manifest["compiler"]) is not str or len(manifest["compiler"]) > 2048)
            or "deviceQualificationPerformed" in manifest and type(manifest["deviceQualificationPerformed"]) is not bool
            or any(key in manifest and (type(manifest[key]) is not bool or manifest[key] is not False)
                for key in ("runtimeToolchainRequired", "kernelDynamicDeviceAllocations"))
            or "sharedScratchBytesPerBlock" in manifest and (type(manifest["sharedScratchBytesPerBlock"]) is not int
                or manifest["sharedScratchBytesPerBlock"] != (256 if backend == "cuda" else 16))):
        raise RuntimeError("packed device integer manifest has invalid closed metadata")
    if (manifest.get("sourceSha256") != source_identity(root / "kernels")
            or manifest.get("sha256") != _artifact_hash(artifact)):
        raise RuntimeError("packed device integer source/binary integrity failed")
    # Missing driver/runtime dependencies are an unavailable optional native
    # route, not a fake successful device implementation. Tampering above is
    # distinct and never admitted as an ordinary unavailable artifact.
    from .native_device_residency import require_native_module_scope
    scope = require_native_module_scope(_LOADING_SCOPE.get())
    scope.library_loading()
    try: library = ctypes.CDLL(str(artifact))
    except OSError:
        _UNAVAILABLE_BACKENDS.add(backend)
        return None
    library.omni_packed_device_integer_abi.restype = ctypes.c_int
    library.omni_packed_device_integer_backend.restype = ctypes.c_int
    if (library.omni_packed_device_integer_abi() != ABI
            or library.omni_packed_device_integer_backend() != {"cuda": 1, "hip": 2}[backend]):
        raise RuntimeError("packed device integer exported ABI/backend differs from its manifest")
    function = library.omni_packed_device_integer_tile
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 9 + [ctypes.c_void_p] * 3
    function.restype = ctypes.c_int
    from .basic_kernel_bindings import capture_basic_kernel_bindings
    def graph_bindings(symbols):
        if backend != "cuda" or not all(hasattr(library, name) for name in symbols): return None
        create, replay, destroy = (getattr(library, name) for name in symbols)
        create.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_void_p] * 4
        replay.argtypes, destroy.argtypes = [ctypes.c_void_p] * 2, [ctypes.c_void_p]
        create.restype = replay.restype = destroy.restype = ctypes.c_int
        return capture_basic_kernel_bindings(library, symbols)
    # The source/binary checks above bind this exact geometry; an old CUDA
    # sidecar with the narrower launch contract cannot receive these calls.
    return _Kernel(library, capture_basic_kernel_bindings(library, ("omni_packed_device_integer_tile",)),
        _CUDA_BATCH_TILE if backend == "cuda" else _BATCH_TILE,
        graph_bindings(_GRAPH_SYMBOLS), graph_bindings(_SMALL_GRAPH_SYMBOLS))


def maybe_cuda_packed_i8(activity, signs, states, width, rows, *, cancelled, module_owner=None, allow_graph=False):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return None  # The caller keeps its same-device CUDA/ROCm arithmetic.
    if activity.device.type != "cuda" or activity.shape[0] == 0 or width == 0 or rows == 0:
        # The established empty-batch path still validates learned codes even
        # though it produces no values. Do not skip those validation semantics
        # by launching no native tiles and claiming success.
        return None
    if module_owner is None: return None
    from .native_device_residency import require_native_module_scope
    module_owner = require_native_module_scope(module_owner)
    from .optional_packed_kernels import _geometry
    _geometry(activity, signs, states, codec="standard16", width=width, rows=rows)
    if activity.dtype != torch.int8 or width > ((1 << 63) - 1) // (128 * 16):
        raise ValueError("packed device integer needs exact nonwrapping I8 inputs")
    if not activity.is_contiguous():
        return None  # Existing strided same-device arithmetic stays available.
    backend = _backend()
    if backend is None: return None
    token = _LOADING_SCOPE.set(module_owner)
    try:
        try: kernel = _library(backend)
        except Exception as error:
            from .native_device_residency import NativeModuleInitializationRequired
            if isinstance(error, NativeModuleInitializationRequired): return None
            raise
    finally:
        _LOADING_SCOPE.reset(token)
    if kernel is None: return None
    module_owner.loaded(kernel)
    samples = activity.shape[0]
    small = samples <= _CUDA_BATCH_TILE
    bindings = kernel.small_graph_bindings if small else kernel.graph_bindings
    graph_candidate = (allow_graph and bindings is not None
        and graph_candidate_geometry(activity, states, width, rows))
    output = torch.zeros((activity.shape[0], rows), dtype=torch.int64, device=activity.device)
    bank = torch.zeros((_SMALL_GRAPH_BANK_WORDS,), dtype=torch.int64, device=activity.device) if graph_candidate and small else None
    error = bank.view(torch.int32)[:2] if bank is not None else torch.zeros((2 if graph_candidate else 1,),
        dtype=torch.int32, device=activity.device)
    graph = None
    with torch.cuda.device(activity.device):
        stream = ctypes.c_void_p(torch.cuda.current_stream(activity.device).cuda_stream)
        for row in range(0, rows, _ROW_TILE):
            for column in range(0, width, _COLUMN_TILE):
                if cancelled(): raise InterruptedError("packed device integer cancelled at its tile boundary")
                if graph_candidate and row == column == 0:
                    module_owner.require()
                    from .offload import NeuralStateResourcePause
                    from .shared_resource_ledger import SharedQuotaPause
                    try:
                        graph = _CudaProjectionGraph(module_owner, kernel,
                            (activity, signs, states, output, bank if bank is not None else error), small=small)
                    except (NeuralStateResourcePause, SharedQuotaPause) as refusal:
                        if getattr(refusal, "retirement_owner", None) is not None: raise
                        graph = None
                    if graph is not None:
                        module_owner.cuda_graph = graph
                        # CUDA graph resources are not Torch allocator bytes.
                        # The original scope will remeasure after its device fence.
                        module_owner.begin_independent_driver_work()
                        if not graph.create(width, rows, stream): graph = None
                if graph is not None:
                    module_owner.require()
                    reserved = graph.replay(stream)
                    module_owner.launched_on_current_stream()
                    module_owner.cuda_graph_replayed = True
                    if reserved: raise ValueError("reserved packed Standard sign")
                for sample in range(0, samples if graph is None else 0, kernel.sample_tile):
                    module_owner.require()
                    code = _bound_tile(kernel)(activity.data_ptr(), signs.data_ptr(),
                        states.data_ptr() if states is not None else None,
                        activity.shape[0], width, rows, sample, row, column,
                        min(kernel.sample_tile, activity.shape[0] - sample), min(_ROW_TILE, rows - row), min(_COLUMN_TILE, width - column),
                        output.data_ptr(), error.data_ptr(), stream)
                    if code:
                        raise RuntimeError("packed device integer launch failed with status " + str(code))
                    module_owner.launched_on_current_stream()
                if (graph is None or not small) and int(error[0].item() if graph_candidate else error.item()):
                    raise ValueError("reserved packed Standard sign")
        if cancelled(): raise InterruptedError("packed device integer cancelled after its final tile")
    return output
