"""Ordered Mini CUDA compute inside the original measured device transport.

One-shot qualification remains evidence only. The reusable arena can issue
bounded CPU tiles to a whole-work caller, but neither enables dispatch nor
qualifies a speedup. CUDA tiles and device grants never leave the arena.
"""
from __future__ import annotations

from contextlib import closing
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sqlite3
import stat
import sys
import sysconfig
from threading import get_ident
from types import MappingProxyType

from .acceleration import acceleration_enabled
from .mini_littlebit import MiniLayout
from .mini_projection_abi import kernel_layout, kernel_payload
from .mini_littlebit_ops import PackedMiniProjection

_NATIVE = Path(__file__).resolve().with_name("native")
_KERNELS = Path(__file__).resolve().with_name("kernels")
_SOURCES = ("mini_littlebit_cuda_arithmetic.h", "mini_littlebit_cuda_f64.cu", "mini_littlebit_cuda_windows_budget.h")
_FIELDS = {"format", "version", "abi", "backend", "platform", "architecture", "file", "sm", "operations",
           "sourceSha256", "sha256", "compiler", "deviceQualificationPerformed", "kernelDynamicDeviceAllocations"}
_WINDOW_SLACK = 2 * 1024 * 1024
_MAX_WORK = 2_000_000
_MAX_TILES = 512
_PROGRAM_KEY = object()


@dataclass(frozen=True, slots=True)
class MiniCudaAllocation:
    packed_bytes: int
    input_elements: int
    output_elements: int
    scratch_elements: int

    @property
    def device_tensor_bytes(self):
        return self.packed_bytes + 8 * (self.input_elements + self.output_elements + self.scratch_elements) + 4

    @property
    def device_window_bytes(self):
        # Leave allocator headroom inside the measured Main grant, like the
        # existing cooperative transport. This is not measured device usage.
        return self.device_tensor_bytes + _WINDOW_SLACK

    @property
    def host_workspace_bytes(self):
        # Bounded source+manifest hashing and decoding in addition to the
        # actual host reference arrays/boxing and split transfer endpoints.
        return 2 * self.packed_bytes + 256 * (self.input_elements + self.output_elements + self.scratch_elements) + 6 * 65536


def _layout_allocation(layout, batch):
    if type(layout) is not MiniLayout:
        raise TypeError("Mini CUDA requires a canonical packed layout")
    if type(batch) is not int or not 1 <= batch <= 32:
        raise ValueError("Mini CUDA needs an admitted batch between 1 and 32 rows")
    m, n, r, parts = layout.rows, layout.cols, layout.ranks[0], len(layout.ranks)
    if max(m, n) > 65536 or r > 8192:
        raise ValueError("Mini CUDA factor geometry exceeds its device ABI")
    return MiniCudaAllocation(kernel_layout(layout).payload_bytes, batch * n, batch * m, batch * parts * (n + r))


def mini_cuda_allocation(source, batch):
    if type(source) is not PackedMiniProjection:
        raise TypeError("Mini CUDA requires an immutable packed projection")
    request = _layout_allocation(source.layout, batch)
    if len(source.payload) != source.layout.payload_bytes:
        raise ValueError("Mini CUDA packed payload lost its exact extent")
    return request


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _file_facts(path, limit):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, "st_file_attributes", 0) & 0x400
            or not 0 < info.st_size <= limit):
        raise ValueError("Mini CUDA requires bounded plain files with no linked aliases")
    return _stamp(info)


def _read(path, limit, *, preserve=False):
    expected = _file_facts(path, limit)
    digest = hashlib.sha256()
    raw = [] if preserve else None
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as source:
        if _stamp(os.fstat(source.fileno())) != expected:
            raise ValueError("Mini CUDA file identity changed before reading")
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
            if raw is not None:
                raw.append(chunk)
        if _stamp(os.fstat(source.fileno())) != expected or _file_facts(path, limit) != expected:
            raise ValueError("Mini CUDA file changed during verification")
    return digest.hexdigest(), b"".join(raw) if raw is not None else None, expected


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Mini CUDA manifest repeats a field")
    return value


@dataclass(frozen=True, slots=True)
class MiniCudaArtifactFacts:
    binary: Path
    manifest_path: Path
    manifest: MappingProxyType
    binary_stamp: tuple
    manifest_stamp: tuple
    source_stamps: tuple

    def require_current(self):
        if (_file_facts(self.binary, 64 * 1024 * 1024) != self.binary_stamp
                or _file_facts(self.manifest_path, 16 * 1024) != self.manifest_stamp
                or tuple(_file_facts(_KERNELS / name, 65536) for name in _SOURCES) != self.source_stamps):
            raise ValueError("Mini CUDA artifact identity changed before use")


def _read_cuda_manifest(directory, os_name, arch):
    if os_name not in ("linux", "win32") or arch not in ("x86_64", "amd64", "arm64", "aarch64"):
        raise ValueError("Mini CUDA artifact has an unsupported target host")
    directory = Path(directory).absolute()
    if directory.resolve(strict=True) != directory:
        raise ValueError("Mini CUDA artifact directory cannot use linked aliases")
    name = "omni_mini_littlebit_cuda_f64" + (".dll" if os_name == "win32" else ".so")
    binary, manifest_path = directory / name, directory / "mini-cuda-f64-manifest.json"
    _, raw, manifest_stamp = _read(manifest_path, 16 * 1024, preserve=True)
    value = json.loads(raw, object_pairs_hook=_unique)
    if (type(value) is not dict or set(value) != _FIELDS
            or any(type(value[key]) is not int or value[key] != 1 for key in ("version", "abi"))
            or (value["format"], value["backend"], value["platform"], value["architecture"], value["file"])
               != ("omni-mini-cuda-f64-kernel", "cuda", os_name, arch, name)
            or value["operations"] != ["mini-littlebit-ordered-f64"]
            or value["deviceQualificationPerformed"] is not False or value["kernelDynamicDeviceAllocations"] is not False
            or type(value["compiler"]) is not str or not 0 < len(value["compiler"]) <= 2048
            or (value["sm"] is not None and (type(value["sm"]) is not str or not re.fullmatch(r"[1-9][0-9]{1,2}", value["sm"])))
            or any(type(value[key]) is not str or not re.fullmatch(r"[a-f0-9]{64}", value[key])
                   for key in ("sha256", "sourceSha256"))):
        raise ValueError("Mini CUDA artifact has an invalid or unqualified ABI/receipt")
    return binary, manifest_path, value, manifest_stamp


def _worker_cuda_architecture():
    # PE follows the Python process ABI, not the physical Windows host.
    return sysconfig.get_platform().removeprefix("win-").lower() if sys.platform == "win32" else platform.machine().lower()


def inspect_mini_cuda_artifact(directory, *, target_platform=None, target_architecture=None):
    """Side-effect-free artifact receipt check, not a driver load or grant."""
    os_name = sys.platform if target_platform is None else target_platform
    arch = _worker_cuda_architecture() if target_architecture is None else target_architecture
    binary, manifest_path, value, manifest_stamp = _read_cuda_manifest(directory, os_name, arch)
    source_hash, stamps = hashlib.sha256(), []
    for filename in _SOURCES:
        source_hash.update(filename.encode("ascii") + b"\0")
        _, body, stamp = _read(_KERNELS / filename, 65536, preserve=True)
        source_hash.update(body)
        stamps.append(stamp)
    actual, _, binary_stamp = _read(binary, 64 * 1024 * 1024)
    if source_hash.hexdigest() != value["sourceSha256"] or actual != value["sha256"]:
        raise ValueError("Mini CUDA source or binary digest differs from its build receipt")
    receipt = MiniCudaArtifactFacts(binary, manifest_path, MappingProxyType(value), binary_stamp, manifest_stamp, tuple(stamps))
    receipt.require_current()
    return receipt


def mini_cuda_artifact_present():
    """Cheap presence check, not validation or loading."""
    if sys.platform not in ("linux", "win32"):
        return False
    filename = "omni_mini_littlebit_cuda_f64" + (".dll" if sys.platform == "win32" else ".so")
    try:
        _file_facts(_NATIVE / filename, 64 * 1024 * 1024)
        _file_facts(_NATIVE / "mini-cuda-f64-manifest.json", 16 * 1024)
    except (OSError, ValueError):
        return False
    return True


def _cuda_backend_available():
    """Build compatibility only; measured allocator owns runtime discovery."""
    if sys.platform not in ("linux", "win32"):
        return False
    import torch
    return bool(torch.version.cuda) and not torch.version.hip


def mini_cuda_packaged_candidate_present():
    """Bounded host manifest presence only. No driver, device or speed probe."""
    if not mini_cuda_artifact_present():
        return False
    if not _cuda_backend_available():
        from .mini_cuda_direct import direct_artifact

        return direct_artifact() is not None
    try:
        _binary, _path, _manifest, stamp = _read_cuda_manifest(_NATIVE, sys.platform, _worker_cuda_architecture())
        return mini_cuda_artifact_identity()[1] == stamp
    except (OSError, ValueError, TypeError):
        return False


def _require_cuda_scope(scope):
    from .native_device_residency import NativeModuleResidencyUnavailable

    scope.require()
    window = scope.window
    grant = scope.grant
    device, owner = grant.get("execution_device"), grant.get("owner")
    runner = scope.observer.runner
    if (type(device) is not str or not re.fullmatch(r"cuda:[0-9]+", device) or runner.device != device
            or window.native_module_scope is not scope or window.owner is not runner
            or not window.touched or not runner._native_qualifying
            or runner.policy.shared_resource_owner_id != owner):
        raise NativeModuleResidencyUnavailable("Mini CUDA needs the original measured qualification window")
    return device, owner


def _require_current_window(scope, amount):
    from .native_device_residency import NativeModuleResidencyUnavailable

    device, owner = _require_cuda_scope(scope)
    lease, grant = scope.lease, scope.grant
    ledger = lease.ledger
    if ledger.device_grant(owner, device) != grant:
        raise NativeModuleResidencyUnavailable("Mini CUDA lost its exact Main device epoch")
    with ledger._transaction() as db:
        bound = db.execute("""
            SELECT bytes, state, owner, device_id, execution_device, memory_group_id, pid, session, epoch, selection_sha256
            FROM ultra_device_leases WHERE token=?
        """, (lease.token,)).fetchone()
    # The current grant above belongs to Main. A pending storage lifetime
    # row instead records the actual Worker ledger process/session.
    identity = (owner, grant["device_id"], device, grant["memory_group_id"], ledger.pid, ledger.session,
                grant["epoch"], grant["selection_sha256"])
    if (bound is None or type(bound[0]) is not int or bound[0] < amount or tuple(bound[1:]) != ("pending", *identity)):
        raise NativeModuleResidencyUnavailable("Mini CUDA scratch is not covered by the actual operation allocation")
    return device


@dataclass(frozen=True, slots=True)
class MiniCudaWindowTrial:
    bitwise_equal: bool
    artifact_sha256: str
    device_tensor_bytes: int


def _activity_allocation(source, activity):
    import torch

    if (type(activity) is not torch.Tensor or activity.ndim != 2 or activity.device.type != "cpu"
            or activity.dtype != torch.float64 or activity.requires_grad or not activity.is_contiguous()
            or activity.is_neg() or activity.is_conj()):
        raise TypeError("Mini CUDA qualification needs original contiguous CPU binary64 activity")
    request = mini_cuda_allocation(source, activity.shape[0])
    layout = source.layout
    if (layout.cols != activity.shape[1] or request.input_elements != activity.numel()
            or activity.shape[0] * sum(layout.ranks) * (layout.cols + layout.rows) > _MAX_WORK):
        raise ValueError("Mini CUDA qualification exceeds its original bounded work")
    return request


@dataclass(frozen=True, slots=True)
class _CudaProgram:
    artifact: MiniCudaArtifactFacts
    device_id: str
    execution_device: str
    kernel: object
    launch: object
    key: object


class _CudaTileUnrepresentable(ValueError):
    """Known fenced arithmetic refusal; not a driver or custody failure."""


def mini_cuda_artifact_identity():
    """Cheap current source/binary identity, never a checked artifact or grant."""
    name = "omni_mini_littlebit_cuda_f64" + (".dll" if sys.platform == "win32" else ".so")
    return (_file_facts(_NATIVE / name, 64 * 1024 * 1024),
            _file_facts(_NATIVE / "mini-cuda-f64-manifest.json", 16 * 1024),
            tuple(_file_facts(_KERNELS / path, 65536) for path in _SOURCES))


def mini_cuda_program_is_current(program, grant):
    from .native_device_residency import module_warm

    if (type(program) is not _CudaProgram or program.key is not _PROGRAM_KEY
            or (program.device_id, program.execution_device) != (grant["device_id"], grant["execution_device"])
            or not module_warm(program.device_id, kernel=program.kernel)):
        return False
    try:
        program.artifact.require_current()
    except (OSError, ValueError):
        return False
    return True


def _load_cuda_program(scope, artifact):
    artifact.require_current()
    scope.library_loading()
    kernel = ctypes.CDLL(str(artifact.binary))
    artifact.require_current()
    abi = kernel.omni_mini_cuda_f64_abi
    abi.argtypes, abi.restype = [], ctypes.c_int
    if abi() != 1:
        raise ValueError("Mini CUDA loaded library has another ABI")
    launch = kernel.omni_mini_cuda_packed_f64_v1
    p, u, q = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
    launch.argtypes, launch.restype = [p, u, q, q, q, q, q, p, u, p, u, p, u, p, p], ctypes.c_int
    scope.loaded(kernel)
    return _CudaProgram(artifact, scope.grant["device_id"], scope.grant["execution_device"], kernel, launch, _PROGRAM_KEY)


def _launch_cuda_tile(scope, launch, stream, layout, batch, request, packed, incoming, output, work, status, *, allow_arithmetic_refusal=False):
    from .native_device_residency import NativeModuleResidencyUnavailable

    scope.launched_on_current_stream()
    result = launch(packed.data_ptr(), request.packed_bytes, layout.rows, layout.cols, layout.ranks[0],
        layout.ranks[1] if len(layout.ranks) == 2 else 0, batch, incoming.data_ptr(),
        request.input_elements, output.data_ptr(), request.output_elements, work.data_ptr(),
        request.scratch_elements, status.data_ptr(), stream.cuda_stream)
    # A status failure can still leave commands submitted on this stream.
    stream.synchronize()
    if result:
        raise NativeModuleResidencyUnavailable("Mini CUDA rejected the actual private device output")
    bits = status.item()
    if bits:
        if allow_arithmetic_refusal and bits == 2:  # bad_arithmetic, not a malformed packed encoding or driver failure.
            return False
        raise NativeModuleResidencyUnavailable("Mini CUDA rejected the actual private device output")
    return True


def qualify_mini_cuda_projection(runner, source, activity, *, cancelled=None):
    """One explicit candidate trial using the existing measured allocator.

    An eligible selected CUDA host can use this to check actual native parity.
    It does not install a live engine dispatch or change operator mode. A
    retirement failure stays with the caller's runner, never a CPU fallback.
    """
    if not acceleration_enabled() or not mini_cuda_artifact_present() or not _cuda_backend_available():
        return None
    from .cooperative_projection import _GpuRunner
    from .native_device_residency import MODULE_INITIALIZATION_BYTES, NativeModuleResidencyUnavailable, prepare_native_module

    if type(runner) is not _GpuRunner or not re.fullmatch(r"cuda:[0-9]+", runner.device):
        raise NativeModuleResidencyUnavailable("Mini CUDA qualification needs the selected CUDA transport")
    request = _activity_allocation(source, activity)
    with runner.lock:
        runner._retire()
        if (runner.closed or runner._native_qualifying or runner._native_kernel_qualified
                or runner.receipt is not None):
            raise NativeModuleResidencyUnavailable("Mini CUDA requires a dedicated idle qualification runner")
        if cancelled is not None and cancelled():
            raise InterruptedError("Mini CUDA qualification stopped before admission")
        allowed, extra = prepare_native_module(runner, request.device_window_bytes, implementation="mini-packed-f64")
        if not allowed:
            return None
        if extra != MODULE_INITIALIZATION_BYTES or runner.native_module_observer is None:
            raise NativeModuleResidencyUnavailable("Mini CUDA needs its measured cold module envelope")
        original = runner._native_module_initialization
        runner._native_qualifying = True
        runner._native_module_initialization = True
        try:
            def compute(window):
                scope = runner.native_module_observer.scope(window, cancelled)
                return qualify_mini_cuda_window(source, activity, module_owner=scope, cancelled=cancelled)

            return runner.run_owned(request.device_window_bytes + extra, compute, cleanup_files=(__file__,))
        finally:
            runner._native_qualifying = False
            runner._native_module_initialization = original
            # Keep the observer: mapped driver/code residency (or pending
            # retirement) stays charged even though the trial cannot promote.


def qualify_mini_cuda_window(source, activity, *, module_owner, cancelled=None):
    """Run one private exact sample; never return any candidate output."""
    if not acceleration_enabled():
        return None
    from .native_device_residency import require_native_module_scope, NativeModuleResidencyUnavailable

    scope = require_native_module_scope(module_owner)
    import torch

    request = _activity_allocation(source, activity)
    layout = kernel_layout(source.layout)
    device = _require_current_window(scope, request.device_window_bytes)
    if scope.launched or scope.window.values or not _cuda_backend_available() or not torch.cuda.is_available():
        raise NativeModuleResidencyUnavailable("Mini CUDA requires a fresh real CUDA qualification window")

    def stop_boundary():
        if cancelled is not None and cancelled():
            raise InterruptedError("Mini CUDA qualification stopped at its owned boundary")

    owner = scope.observer.runner.policy
    expanded = 2 * request.packed_bytes if source.layout.scale_group != 1 else 0
    with owner.reserve_ram(request.host_workspace_bytes + expanded, "Mini CUDA exact reference and transfer", _optional_coalesced=True):
        stop_boundary()
        artifact = inspect_mini_cuda_artifact(_NATIVE)
        if artifact.manifest["sm"] is not None:
            facts = torch.cuda.get_device_capability(device)
            if artifact.manifest["sm"] != f"{facts[0]}{facts[1]}":
                raise NativeModuleResidencyUnavailable("Mini CUDA artifact was built for a different compute capability")
        snapshot = activity.detach().clone()
        expected = torch.tensor([source.forward(row) for row in snapshot.tolist()], dtype=torch.float64, device="cpu")
        if not bool(torch.isfinite(expected).all()):
            raise ValueError("Mini CUDA cannot qualify nonfinite reference output")
        stop_boundary()
        _require_current_window(scope, request.device_window_bytes)
        artifact.require_current()
        window = scope.window
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            if torch.cuda.is_current_stream_capturing():
                raise NativeModuleResidencyUnavailable("Mini CUDA qualification cannot borrow a captured graph")
            launch = _load_cuda_program(scope, artifact).launch
            # Keep every device endpoint in the actual window through its
            # normal driver fence/retirement, even if launch or Stop fails.
            packed_cpu = torch.frombuffer(bytearray(kernel_payload(source.layout, source.payload)), dtype=torch.uint8)
            packed = window.keep(packed_cpu.to(device=device, copy=True, non_blocking=False))
            incoming = window.keep(snapshot.to(device=device, copy=True, non_blocking=False))
            output = window.keep(torch.empty((activity.shape[0], layout.rows), dtype=torch.float64, device=device))
            work = window.keep(torch.empty(request.scratch_elements, dtype=torch.float64, device=device))
            status = window.keep(torch.empty(1, dtype=torch.int32, device=device))
            stop_boundary()
            _require_current_window(scope, request.device_window_bytes)
            _launch_cuda_tile(scope, launch, stream, layout, activity.shape[0], request, packed, incoming, output, work, status)
            actual = output.to(device="cpu", copy=True, non_blocking=False)
            stream.synchronize()
        stop_boundary()
        _require_current_window(scope, request.device_window_bytes)
        artifact.require_current()
        return MiniCudaWindowTrial(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)),
            artifact.manifest["sha256"], request.device_tensor_bytes)


def _ledger_file_identity(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, "st_file_attributes", 0) & 0x400
            or path.resolve(strict=True) != path):
        raise ValueError("Mini CUDA arena needs its actual owned resource ledger")
    # Ledger contents/mtime can change. Only the original regular file
    # identity may feed the current read-only SQL fence.
    return info.st_dev, info.st_ino


class _CudaTileGrant:
    _FIELDS = ("owner", "device_id", "execution_device", "memory_group_id", "ceiling", "shared_with_ram",
               "epoch", "pid", "session", "selection_sha256")

    def __init__(self, scope, db, path, identity, amount):
        self.scope, self.db, self.path, self.identity, self.amount = scope, db, path, identity, amount

    def check(self):
        from .native_device_residency import NativeModuleResidencyUnavailable

        scope = self.scope
        device, owner = _require_cuda_scope(scope)
        lease, grant = scope.lease, scope.grant
        ledger = lease.ledger
        if (_ledger_file_identity(self.path) != self.identity or ledger.path != self.path or ledger.pid != os.getpid()):
            raise NativeModuleResidencyUnavailable("Mini CUDA arena lost its original Worker resource ledger")
        # One latest autocommit read joins the pending Worker allocation and
        # Main's current RAM/device rows. Wrong physical grants, stale Main
        # epochs, duplicate selections and Worker-token edits fail together.
        with closing(self.db.execute("""SELECT l.bytes,l.state,l.owner,l.device_id,l.execution_device,
                l.memory_group_id,l.pid,l.session,l.epoch,l.selection_sha256,
                d.owner,d.device_id,d.execution_device,d.memory_group_id,d.ceiling,d.shared_with_ram,
                d.epoch,d.pid,d.session,d.selection_sha256
            FROM ultra_device_leases l JOIN active_runtime_devices d
              ON d.owner=l.owner AND d.execution_device=l.execution_device
            JOIN active_runtime_ram r ON r.owner=d.owner AND r.epoch=d.epoch AND r.pid=d.pid AND r.session=d.session
            WHERE l.token=?""", (lease.token,))) as reading:
            rows = reading.fetchmany(2)
        expected = ("pending", owner, grant["device_id"], device, grant["memory_group_id"], ledger.pid,
                    ledger.session, grant["epoch"], grant["selection_sha256"], *(grant[key] for key in self._FIELDS))
        if (len(rows) != 1 or type(rows[0][0]) is not int or rows[0][0] < self.amount
                or rows[0][1:] != expected or _ledger_file_identity(self.path) != self.identity):
            raise NativeModuleResidencyUnavailable("Mini CUDA arena lost its current allocation and Main grant")


class _CudaTileUploadEndpoints:
    """Actual pageable copies, held by the stock pre-clear upload fence.

    The window's upload slot preserves CPU and CUDA storage if a transfer or
    stream fence raises. Nothing claims pinned-host cache or asynchronous DMA.
    """
    def __init__(self, window, policy, amount, maxima, torch):
        from .checkpoint_read_ahead import _known_refusal_or_recover
        from .offload import ResourcePolicy

        reserve = policy.reserve_ram
        payer = getattr(reserve, "__self__", None)
        if (type(payer) is not ResourcePolicy or payer.shared_resource_owner_id != policy.shared_resource_owner_id
                or payer._shared_ledger_instance is not policy.shared_ledger):
            raise ValueError("Mini CUDA uploads require the original CPU owner's RAM payer")
        self.lease, self.submitted, self.uncertain = None, False, True
        self.payload, self.payload_view, self.incoming = None, None, None
        window.pinned_upload = self
        purpose = "Mini CUDA reusable pageable transfer endpoints"
        try:
            self.lease = reserve(amount, purpose, _optional_coalesced=True)
            self.uncertain = False
        except BaseException as error:
            if _known_refusal_or_recover(self, error, payer, amount, purpose, protected=True):
                self.uncertain = False
            raise
        # These are synchronous pageable uploads, not the stock CUDA pinned
        # allocator. Reuse one writable CPU image rather than buffer a new
        # copy of each immutable packed projection in Python.
        self.payload = bytearray(maxima.packed_bytes)
        self.payload_view = torch.frombuffer(self.payload, dtype=torch.uint8)
        self.incoming = torch.empty(maxima.input_elements, dtype=torch.float64, device="cpu")

    def close(self):
        if self.uncertain and self.lease is None:
            raise RuntimeError("Mini CUDA transfer RAM grant acknowledgement remains unknown")
        self.payload_view = self.incoming = self.payload = None
        if self.lease is not None:
            self.lease.release()
            self.lease = None
            self.uncertain = False


class _CudaTileArena:
    def __init__(self, scope, authority, shapes, maxima, artifact, launch, stream, uploads, cancelled, torch):
        self._scope, self._authority, self._shapes = scope, authority, shapes
        self._artifact, self._launch, self._stream, self._uploads = artifact, launch, stream, uploads
        self._cancelled, self._torch, self._thread = cancelled, torch, get_ident()
        self._live, self._failed, self._calls, self._attempts = True, False, 0, 0
        self._fenced_packed_bytes = 0
        device = scope.grant["execution_device"]
        self._banks = tuple(scope.window.keep(torch.empty(size, dtype=dtype, device=device))
            for size, dtype in ((maxima.packed_bytes, torch.uint8), (maxima.input_elements, torch.float64),
                (maxima.output_elements, torch.float64), (maxima.scratch_elements, torch.float64), (1, torch.int32)))

    @property
    def calls(self):
        return self._calls

    def _check(self):
        from .native_device_residency import NativeModuleResidencyUnavailable

        if not self._live or self._failed or self._thread != get_ident() or not acceleration_enabled():
            raise NativeModuleResidencyUnavailable("Mini CUDA tile cannot outlive or reuse a failed allocation")
        if self._cancelled is not None and self._cancelled():
            raise InterruptedError("Mini CUDA tile work stopped at its owned boundary")
        self._authority.check()
        self._artifact.require_current()

    def expire(self):
        self._live = False
        self._fenced_packed_bytes = 0
        # The stock window still holds device buffers and both CPU upload
        # endpoints until the real device fence/retirement settles.
        self._banks, self._uploads = (), None

    def project(self, source, activity):
        """Return one independent CPU F64 tile. No per-tile device allocation."""
        from .native_device_residency import NativeModuleResidencyUnavailable

        try:
            self._check()
            request = _activity_allocation(source, activity)
            layout, batch = source.layout, activity.shape[0]
            if self._shapes.get((layout, batch)) != request or self._attempts >= _MAX_TILES:
                raise ValueError("Mini CUDA tile lies outside its current bounded geometry or work count")
            self._attempts += 1
            packed_abi = kernel_payload(layout, source.payload)
            layout = kernel_layout(layout)
            torch, device, stream = self._torch, self._scope.grant["execution_device"], self._stream
            counts = request.packed_bytes, request.input_elements, request.output_elements, request.scratch_elements, 1
            packed, incoming, output, work, status = tuple(bank.narrow(0, 0, count)
                for bank, count in zip(self._banks, counts, strict=True))
            with torch.cuda.device(device):
                if (torch.cuda.current_stream(device).cuda_stream != stream.cuda_stream
                        or torch.cuda.is_current_stream_capturing()):
                    raise NativeModuleResidencyUnavailable("Mini CUDA arena cannot borrow another CUDA stream or a graph capture")
                uploads = self._uploads
                # Long forwards can consume the same immutable projection in
                # multiple row tiles. The arena already owns the prior CPU
                # image and read-only device payload; require all bytes, not
                # an owner ID or hash, to match the last fenced upload.
                refresh_packed = (self._fenced_packed_bytes != request.packed_bytes
                                  or not uploads.payload.startswith(packed_abi))
                if refresh_packed:
                    self._fenced_packed_bytes = 0  # An attempted replacement retires the old match.
                    with memoryview(uploads.payload) as payload:
                        payload[:request.packed_bytes] = packed_abi
                activity_copy = uploads.incoming.narrow(0, 0, request.input_elements)
                activity_copy.copy_(activity.view(-1))
                uploads.submitted = True  # Intent before the first actual transfer.
                if refresh_packed:
                    packed.copy_(uploads.payload_view.narrow(0, 0, request.packed_bytes), non_blocking=False)
                incoming.copy_(activity_copy, non_blocking=False)
                self._check()
                accepted = _launch_cuda_tile(self._scope, self._launch, stream, layout, batch, request,
                    packed, incoming, output, work, status, allow_arithmetic_refusal=True)
                if not accepted:
                    self._check()
                    raise _CudaTileUnrepresentable("The real fenced CUDA projection cannot represent this tile")
                actual = output.to(device="cpu", copy=True, non_blocking=False).reshape(batch, layout.rows)
                stream.synchronize()
            self._check()
            if (actual.device.type != "cpu" or actual.dtype != torch.float64 or not actual.is_contiguous()
                    or not bool(torch.isfinite(actual).all())):
                raise NativeModuleResidencyUnavailable("Mini CUDA did not return an exact finite CPU tile")
            self._fenced_packed_bytes = request.packed_bytes
            self._calls += 1
            return actual
        except _CudaTileUnrepresentable:
            raise  # A private live forward may compute exactly this one CPU tile, never rerun the forward.
        except BaseException:
            self._failed = True  # Even a caller catching a failure cannot promote a partial arena.
            raise


def _with_mini_cuda_tiles(runner, geometry, body, *, cancelled=None, expected_grant=None, expected_program=None,
                         allow_cpu_result=False):
    """Use one measured CUDA arena for a bounded whole-decode caller.

    Geometry is an explicit tuple of (MiniLayout, CPU batch) pairs. None
    means no native work was dispatched. The caller owns returned CPU
    result lifetimes/whole-work accounting and the actual speed/parity gate.
    """
    if not acceleration_enabled() or not mini_cuda_artifact_present() or not _cuda_backend_available():
        return None
    from .cooperative_projection import _GpuRunner
    from .native_device_residency import (MODULE_INITIALIZATION_BYTES, NativeModuleResidencyUnavailable,
        prepare_native_module, require_native_module_scope)
    import torch

    if type(runner) is not _GpuRunner or not re.fullmatch(r"cuda:[0-9]+", runner.device):
        raise NativeModuleResidencyUnavailable("Mini CUDA arena needs the selected dedicated CUDA transport")
    if (type(geometry) is not tuple or not 1 <= len(geometry) <= _MAX_TILES or not callable(body)
            or cancelled is not None and not callable(cancelled) or type(allow_cpu_result) is not bool):
        raise ValueError("Mini CUDA arena needs an explicit bounded tile set, whole-work body and cancellation policy")
    shapes = {}
    for row in geometry:
        if type(row) is not tuple or len(row) != 2:
            raise ValueError("Mini CUDA arena tile geometry must be a layout and CPU batch pair")
        layout, batch = row
        request = _layout_allocation(layout, batch)
        if batch * sum(layout.ranks) * (layout.rows + layout.cols) > _MAX_WORK:
            raise ValueError("Mini CUDA arena exceeds the original ordered work bound")
        shapes[row] = request
    maxima = MiniCudaAllocation(*(max(getattr(value, key) for value in shapes.values()) for key in
        ("packed_bytes", "input_elements", "output_elements", "scratch_elements")))
    window_bytes = maxima.device_window_bytes
    # Pageable packed and F64 input snapshots, one independent returned CPU
    # tile/finiteness check, interpreter metadata and bounded artifact reads.
    host_bytes = maxima.packed_bytes + 8 * maxima.input_elements + 10 * maxima.output_elements + 8 * 65536 + 1024 * len(shapes)
    if any(layout.scale_group != 1 for layout, _ in shapes):
        host_bytes += 2 * maxima.packed_bytes

    with runner.lock:
        runner._retire()
        if runner.closed or runner._native_qualifying or runner._native_kernel_qualified or runner.receipt is not None:
            raise NativeModuleResidencyUnavailable("Mini CUDA arena needs a dedicated idle qualification runner")
        if cancelled is not None and cancelled():
            raise InterruptedError("Mini CUDA arena stopped before admission")
        current_grant = runner.policy.shared_ledger.device_grant(runner.policy.shared_resource_owner_id, runner.device)
        if expected_grant is not None and current_grant != expected_grant:
            return None
        program = getattr(runner, "_mini_cuda_program", None)
        if not mini_cuda_program_is_current(program, current_grant):
            program = None
        if expected_program is not None and program is not expected_program:
            return None  # An actual live mode may not borrow or warm a replacement program.
        allowed, extra = prepare_native_module(runner, window_bytes, implementation="mini-packed-f64",
            module_kernel=program.kernel if program is not None else None)
        if not allowed:
            return None
        if extra != (MODULE_INITIALIZATION_BYTES if program is None else 0) or runner.native_module_observer is None:
            raise NativeModuleResidencyUnavailable("Mini CUDA arena needs its exact measured warm or cold module envelope")

        def compute(window):
            scope = require_native_module_scope(runner.native_module_observer.scope(window, cancelled))
            device = _require_current_window(scope, window_bytes)
            if (scope.grant != current_grant or scope.launched or window.values or window.pinned_upload is not None
                    or not torch.cuda.is_available()):
                raise NativeModuleResidencyUnavailable("Mini CUDA needs a fresh native arena window")
            uploads = _CudaTileUploadEndpoints(window, runner.policy, host_bytes, maxima, torch)
            artifact = inspect_mini_cuda_artifact(_NATIVE) if program is None else program.artifact
            if artifact.manifest["sm"] is not None:
                major, minor = torch.cuda.get_device_capability(device)
                if artifact.manifest["sm"] != f"{major}{minor}":
                    raise NativeModuleResidencyUnavailable("Mini CUDA arena artifact has a different device capability")
            path = scope.lease.ledger.path
            identity = _ledger_file_identity(path)
            with torch.cuda.device(device), closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True,
                    isolation_level=None, timeout=0.1)) as db:
                authority = _CudaTileGrant(scope, db, path, identity, window_bytes)
                authority.check()
                stream = torch.cuda.current_stream(device)
                if torch.cuda.is_current_stream_capturing():
                    raise NativeModuleResidencyUnavailable("Mini CUDA arena cannot borrow a captured graph")
                if cancelled is not None and cancelled():
                    raise InterruptedError("Mini CUDA arena stopped before module mapping")
                if program is None:
                    loaded = _load_cuda_program(scope, artifact)
                else:
                    if not mini_cuda_program_is_current(program, current_grant):
                        raise NativeModuleResidencyUnavailable("Mini CUDA lost the actual warm program before use")
                    scope.loaded(program.kernel)
                    loaded = program
                runner._mini_cuda_program = loaded
                authority.check()
                arena = _CudaTileArena(scope, authority, shapes, maxima, artifact, loaded.launch, stream, uploads, cancelled, torch)
                try:
                    arena._check()
                    result = body(arena)
                    arena._check()
                    if result is None or not allow_cpu_result and (not arena.calls or not scope.launched):
                        raise NativeModuleResidencyUnavailable("Mini CUDA whole-work body produced no actual native result")
                    return result, dict(scope.grant), loaded
                finally:
                    arena.expire()

        original = runner._native_module_initialization
        runner._native_qualifying = True
        runner._native_module_initialization = bool(extra)
        try:
            # No native result returns until the underlying transport settles
            # its real device fence, allocator and whole-process retirement.
            result, grant, loaded = runner.run_owned(window_bytes + extra, compute, cleanup_files=(__file__,))
            if cancelled is not None and cancelled():
                raise InterruptedError("Mini CUDA arena stopped before delivering its retired CPU result")
            if (not acceleration_enabled() or runner.policy.shared_ledger.device_grant(
                    runner.policy.shared_resource_owner_id, runner.device) != grant
                    or not mini_cuda_program_is_current(loaded, grant)):
                raise NativeModuleResidencyUnavailable("Mini CUDA arena lost its original device grant or artifact before delivery")
            return result
        finally:
            runner._native_qualifying = False
            runner._native_module_initialization = original
