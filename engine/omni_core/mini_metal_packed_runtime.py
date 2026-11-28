"""Exact Mini projection in an already selected Metal allocation.

The decoder's whole-workload qualification owns comparisons and live
selection; only CPU output escapes the device transport.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import closing
import hashlib
import os
from pathlib import Path
import platform
import sqlite3
import stat
import sys
from threading import get_ident

import torch

from .acceleration import acceleration_enabled
from .cooperative_projection import _GpuRunner
from .mini_cuda_packed_runtime import _MAX_WORK, _activity_allocation
from .mini_littlebit import MiniLayout
from .mini_metal_direct import _Arena as _DirectArena, _Program as _DirectProgram, intel_metal_host, native_intel_metal_observation
from .mini_projection_abi import kernel_layout, kernel_payload
from .native_device_residency import (
    MODULE_INITIALIZATION_BYTES, MetalModuleResidency, NativeModuleResidencyUnavailable, module_warm,
    prepare_native_module,
)

_SHADER = Path(__file__).resolve().with_name("kernels") / "mini_littlebit_metal_fp64.metal"
_SOURCE_LIMIT = 64 * 1024
_TILE_SLACK = 2 * 1024 * 1024
_ARENA_LIMIT = 8 * 1024 * 1024
_ARENA_MAX_TILES = 512
_ARENA_DTYPES = (torch.int32, torch.uint8, torch.int64, torch.int64, torch.int64, torch.int64, torch.int32)


@dataclass(frozen=True, slots=True)
class MiniMetalTrial:
    bitwise_equal: bool
    source_sha256: str
    device_tensor_bytes: int


@dataclass(frozen=True, slots=True)
class _Program:
    stamp: tuple
    source_sha256: str
    shader: object
    identity: object = field(default_factory=object)


class _MetalTileUnrepresentable(NativeModuleResidencyUnavailable):
    """An exact output was refused after this individual tile's real fence."""


def _stamp(info):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= _SOURCE_LIMIT:
        raise ValueError("Mini Metal shader is not a bounded plain file")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def shader_present():
    if sys.platform != "darwin":
        return False
    if intel_metal_host():
        if native_intel_metal_observation() is None:
            return False
    elif (platform.machine().lower() not in {"arm64", "aarch64"} or not torch.backends.mps.is_built()
            or not callable(getattr(torch.mps, "compile_shader", None))):
        return False
    try:
        return bool(_stamp(_SHADER.lstat()))
    except (OSError, ValueError):
        return False


def _require_window(scope, bytes_required):
    scope.require()
    observer, window, lease, grant = scope.observer, scope.window, scope.lease, scope.grant
    group, shared = observer.runner.row["memoryGroupId"], bool(observer.runner.row["unifiedMemory"])
    if (type(observer) is not MetalModuleResidency or window.native_module_scope is not scope
            or window.owner is not observer.runner or not window.touched or not observer.runner._native_qualifying
            or grant["execution_device"] != "mps" or grant["memory_group_id"] != group or bool(grant["shared_with_ram"]) != shared
            or observer.runner.direct_mini_metal is None and (group != "ram:system" or not shared)
            or lease.ledger.device_grant(observer.owner, "mps") != grant):
        raise NativeModuleResidencyUnavailable("Mini Metal lost its exact selected device window")
    with lease.ledger._transaction() as db:
        row = db.execute("""SELECT bytes, state, owner, device_id, execution_device, memory_group_id,
                                   pid, session, epoch, selection_sha256 FROM ultra_device_leases WHERE token=?""",
                         (lease.token,)).fetchone()
    identity = (observer.owner, grant["device_id"], "mps", group, lease.ledger.pid, lease.ledger.session,
                grant["epoch"], grant["selection_sha256"])
    if row is None or row[0] < bytes_required or row[1:] != ("pending", *identity):
        raise NativeModuleResidencyUnavailable("Mini Metal needs a pending reservation covering its actual buffers")


def _compute(scope, source, activity, request, device_bytes, window_bytes, stamp, program, cancelled, *, reference):
    def check():
        if cancelled is not None and cancelled():
            raise InterruptedError("Mini Metal qualification stopped")
        _require_window(scope, window_bytes)

    expanded = 2 * request.packed_bytes if source.layout.scale_group != 1 else 0
    direct = scope.observer.runner.direct_mini_metal
    managed = device_bytes if direct is not None and not direct.shared else 0
    with scope.observer.policy.reserve_ram(request.host_workspace_bytes + expanded + managed, "Mini Metal exact reference and transfer", _optional_coalesced=True):
        check()
        snapshot = activity.detach().clone()
        if reference:
            expected = torch.tensor([source.forward(row) for row in snapshot.tolist()], dtype=torch.float64, device="cpu")
            if not bool(torch.isfinite(expected).all()):
                raise ValueError("Mini Metal cannot qualify nonfinite reference output")
        check()
        shader, digest = _load_shader(scope, stamp, program)
        window = scope.window
        layout = kernel_layout(source.layout)
        m, n, rank, parts, batch = layout.rows, layout.cols, layout.ranks[0], len(layout.ranks), snapshot.shape[0]
        payload = kernel_payload(source.layout, source.payload)
        if direct is not None:
            check()
            native = _DirectArena(shader, _arena_counts(source.layout, batch), direct.command_cap)
            try:
                actual = _direct_project(scope, native, (m, n, rank, parts, batch), payload, snapshot)
            finally:
                native.close()
        else:
            u = 2 * (m + n + rank)
            v = u + (m * rank + 7) // 8
            geom = window.keep(torch.tensor([m, n, rank, parts, batch, layout.payload_bytes // parts, u, v],
                                           dtype=torch.int32, device="mps"))
            activity_bits = window.keep(snapshot.view(torch.int64).to(device="mps", copy=True))
            packed = window.keep(torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(device="mps", copy=True))
            scaled = window.keep(torch.empty(batch * parts * n, dtype=torch.int64, device="mps"))
            latent = window.keep(torch.empty(batch * parts * rank, dtype=torch.int64, device="mps"))
            output = window.keep(torch.empty((batch, m), dtype=torch.int64, device="mps"))
            units = window.keep(torch.empty(batch * parts, dtype=torch.int32, device="mps"))
            check()
            scope.launched_on_current_stream()
            shader.mini_scale(scaled, packed, activity_bits, geom, threads=scaled.numel())
            shader.mini_latent_units(units, scaled, geom, threads=units.numel())
            shader.mini_latent(latent, packed, scaled, units, geom, threads=latent.numel())
            shader.mini_project(output, packed, latent, geom, threads=output.numel())
            actual = output.to(device="cpu", copy=True)
            torch.mps.synchronize()
        check()
        if _stamp(_SHADER.lstat()) != stamp:
            raise NativeModuleResidencyUnavailable("Mini Metal shader changed before qualification completed")
        if reference:
            return MiniMetalTrial(torch.equal(actual, expected.view(torch.int64)), digest, device_bytes)
        actual = actual.view(torch.float64)
        if not bool(torch.isfinite(actual).all()):
            raise NativeModuleResidencyUnavailable("Mini Metal rejected nonfinite private projection output")
        return actual


def _load_shader(scope, stamp, program):
    with os.fdopen(os.open(_SHADER, os.O_RDONLY | os.O_NOFOLLOW), "rb") as file:
        if _stamp(os.fstat(file.fileno())) != stamp:
            raise NativeModuleResidencyUnavailable("Mini Metal shader changed before reading")
        code = file.read(_SOURCE_LIMIT + 1)
        if len(code) != stamp[2] or _stamp(os.fstat(file.fileno())) != stamp or _stamp(_SHADER.lstat()) != stamp:
            raise NativeModuleResidencyUnavailable("Mini Metal shader changed during reading")
    digest = hashlib.sha256(code).hexdigest()
    if program is None:
        scope.library_loading()
        direct = scope.observer.runner.direct_mini_metal
        shader = (torch.mps.compile_shader(code.decode("utf-8")) if direct is None
            else _DirectProgram(direct.id, code, direct.command_cap))
        scope.observer.runner._mini_metal_program = _Program(stamp, digest, shader)
    else:
        shader = program.shader
        if program.source_sha256 != digest or not module_warm(scope.grant["device_id"], kernel=shader):
            raise NativeModuleResidencyUnavailable("Mini Metal lost its exact warm shader residency")
    scope.loaded(shader)
    return shader, digest


def _direct_project(scope, native, dims, payload, activity):
    m, _, _, _, batch = dims
    target = torch.empty((batch, m), dtype=torch.int64, device="cpu")
    scope.begin_independent_driver_work()
    actual = native.project(dims, payload, activity, target)
    scope.launched_independently_fenced()
    return actual


def qualify_mini_metal_projection(runner, source, activity, *, cancelled=None):
    return _owned_mini_metal(runner, source, activity, cancelled=cancelled, reference=True)


def _project_mini_metal_tile(runner, source, activity, *, cancelled=None):
    """Private timing/live tile; the decoder gate compares exact F64 bits."""
    return _owned_mini_metal(runner, source, activity, cancelled=cancelled, reference=False)


def _owned_mini_metal(runner, source, activity, *, cancelled, reference):
    if not acceleration_enabled() or not shader_present():
        return None
    if type(runner) is not _GpuRunner or runner.device != "mps":
        raise NativeModuleResidencyUnavailable("Mini Metal qualification needs the selected MPS transport")
    # Same immutable packed shape, contiguous CPU binary64 reference and
    # bounded work as CUDA. Metal replaces CUDA's status with geometry and
    # one exact-integer proof per path row.
    request = _activity_allocation(source, activity)
    metadata_bytes = 32 + 4 * activity.shape[0] * len(source.layout.ranks)
    device_bytes = request.device_tensor_bytes - 4 + metadata_bytes
    window_bytes = request.device_window_bytes - 4 + metadata_bytes

    def operation(scope, stamp, program):
        return _compute(scope, source, activity, request, device_bytes, window_bytes, stamp, program, cancelled,
            reference=reference)

    return _with_metal_window(runner, window_bytes, operation, cancelled)


def _with_metal_window(runner, window_bytes, operation, cancelled, *, expected_grant=None, expected_program=None):
    with runner.lock:
        runner._retire()
        if runner.closed or runner._native_qualifying or runner._native_kernel_qualified or runner.receipt is not None:
            raise NativeModuleResidencyUnavailable("Mini Metal requires a dedicated idle qualification runner")
        if cancelled is not None and cancelled():
            raise InterruptedError("Mini Metal qualification stopped before admission")
        if (expected_grant is not None and runner.policy.shared_ledger.device_grant(
                runner.policy.shared_resource_owner_id, runner.device) != expected_grant):
            return None
        stamp = _stamp(_SHADER.lstat())
        program = getattr(runner, "_mini_metal_program", None)
        if (type(program) is not _Program or program.stamp != stamp
                or not module_warm(runner.row["id"], kernel=program.shader)):
            program = None
        if expected_program is not None and program is not expected_program:
            return None  # A warm win does not authorize a new shader/JIT.
        allowed, extra = prepare_native_module(runner, window_bytes, implementation="mini-metal-f64",
            module_kernel=program.shader if program is not None else None)
        if not allowed:
            return None
        if (extra != (MODULE_INITIALIZATION_BYTES if program is None else 0)
                or runner.native_module_observer is None):
            raise NativeModuleResidencyUnavailable("Mini Metal needs its exact cold or warm module envelope")
        original = runner._native_module_initialization
        runner._native_qualifying = True
        runner._native_module_initialization = bool(extra)
        try:
            def leased(window):
                scope = runner.native_module_observer.scope(window, cancelled)
                if expected_grant is not None and scope.grant != expected_grant:
                    raise NativeModuleResidencyUnavailable("Mini Metal lost its exactly measured Main grant")
                return operation(scope, stamp, program)

            return runner.run_owned(window_bytes + extra, leased, cleanup_files=(__file__,))
        finally:
            runner._native_qualifying = False
            runner._native_module_initialization = original


def _arena_counts(layout, batch):
    if type(layout) is not MiniLayout or type(batch) is not int or not 1 <= batch <= 32:
        raise ValueError("Mini Metal arena needs exact packed layouts and bounded batches")
    m, n, rank, parts = layout.rows, layout.cols, layout.ranks[0], len(layout.ranks)
    if max(m, n) > 65536 or rank > 8192 or batch * sum(layout.ranks) * (m + n) > _MAX_WORK:
        raise ValueError("Mini Metal arena exceeds the packed work bound")
    return (8, kernel_layout(layout).payload_bytes, batch * n, batch * parts * n, batch * parts * rank, batch * m, batch * parts)


class _TileArena:
    def __init__(self, scope, db, shapes, maxima, shader, stamp, window_bytes, cancelled):
        self.scope = scope
        self.db, self.shapes, self.shader, self.stamp = db, shapes, shader, stamp
        self.window_bytes, self.cancelled, self.thread = window_bytes, cancelled, get_ident()
        self.live, self.calls = True, 0
        direct = scope.observer.runner.direct_mini_metal
        self.direct = _DirectArena(shader, maxima, direct.command_cap) if direct is not None else None
        self.banks = () if self.direct is not None else tuple(scope.window.keep(torch.empty(count, dtype=dtype, device="mps"))
            for count, dtype in zip(maxima, _ARENA_DTYPES, strict=True))

    def expire(self):
        self.live = False
        if self.direct is not None: self.direct.close()
        self.banks = ()  # The window still owns the actual tensors through its fence.

    def check(self):
        if not self.live or self.thread != get_ident():
            raise NativeModuleResidencyUnavailable("Mini Metal tile cannot outlive its admission")
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("Mini Metal tile work stopped")
        self.scope.require()
        lease, grant = self.scope.lease, self.scope.grant
        # One read-only current snapshot: no new telemetry or write lock per
        # tile, and a Main epoch or allocation change cuts off new commands.
        row = self.db.execute("""SELECT l.bytes,d.ceiling,r.budget,d.shared_with_ram FROM ultra_device_leases l
            JOIN active_runtime_devices d ON d.owner=l.owner AND d.device_id=l.device_id
              AND d.execution_device=l.execution_device AND d.memory_group_id=l.memory_group_id
              AND d.epoch=l.epoch AND d.selection_sha256=l.selection_sha256
            JOIN active_runtime_ram r ON r.owner=d.owner AND r.epoch=d.epoch AND r.pid=d.pid AND r.session=d.session
            WHERE l.token=? AND l.state='pending' AND l.pid=? AND l.session=? AND d.pid=? AND d.session=?""",
            (lease.token, lease.ledger.pid, lease.ledger.session, grant["pid"], grant["session"])).fetchone()
        if (row is None or row[0] < self.window_bytes or row[1] != grant["ceiling"] or row[2] <= 0
                or row[3] != grant["shared_with_ram"] or row[3] and row[2] < row[1]
                or _stamp(_SHADER.lstat()) != self.stamp):
            raise NativeModuleResidencyUnavailable("Mini Metal lost the current arena allocation or source")

    def project(self, source, activity):
        if not self.live or self.thread != get_ident():
            raise NativeModuleResidencyUnavailable("Mini Metal tile cannot outlive its admission")
        _activity_allocation(source, activity)
        layout, batch = source.layout, activity.shape[0]
        sizes = self.shapes.get((layout, batch))
        if sizes is None or self.calls >= _ARENA_MAX_TILES:
            raise ValueError("Mini Metal tile was not included in the bounded decode allocation")
        self.check()
        self.calls += 1
        m, n, rank, parts = layout.rows, layout.cols, layout.ranks[0], len(layout.ranks)
        packed = kernel_payload(layout, source.payload)
        if self.direct is not None:
            actual = _direct_project(self.scope, self.direct, (m, n, rank, parts, batch), packed, activity).view(torch.float64)
        else:
            geom, payload, incoming, scaled, latent, out, units = tuple(bank.narrow(0, 0, count)
                for bank, count in zip(self.banks, sizes, strict=True))
            u = 2 * (m + n + rank)
            v = u + (m * rank + 7) // 8
            geom.copy_(torch.tensor((m, n, rank, parts, batch, sizes[1] // parts, u, v), dtype=torch.int32, device="cpu"))
            payload.copy_(torch.frombuffer(bytearray(packed), dtype=torch.uint8))
            incoming.copy_(activity.view(torch.int64).reshape(-1))
            self.scope.launched_on_current_stream()
            self.shader.mini_scale(scaled, payload, incoming, geom, threads=sizes[3])
            self.shader.mini_latent_units(units, scaled, geom, threads=sizes[6])
            self.shader.mini_latent(latent, payload, scaled, units, geom, threads=sizes[4])
            self.shader.mini_project(out, payload, latent, geom, threads=sizes[5])
            actual = out.to(device="cpu", copy=True).view(torch.float64).reshape(batch, m)
            torch.mps.synchronize()
        self.check()
        if not bool(torch.isfinite(actual).all()):
            raise _MetalTileUnrepresentable("Mini Metal returned a nonfinite tile")
        return actual


def _with_mini_metal_tiles(runner, geometry, body, *, cancelled=None, expected_grant=None, expected_program=None):
    if not acceleration_enabled() or not shader_present():
        return None
    if type(runner) is not _GpuRunner or runner.device != "mps":
        raise NativeModuleResidencyUnavailable("Mini Metal arena needs the selected MPS transport")
    if type(geometry) is not tuple or not 1 <= len(geometry) <= _ARENA_MAX_TILES:
        raise ValueError("Mini Metal needs an explicit bounded tile set")
    shapes = {(layout, batch): _arena_counts(layout, batch) for layout, batch in geometry}
    maxima = tuple(map(max, zip(*shapes.values(), strict=True)))
    device_bytes = sum(n * width for n, width in zip(maxima, (4, 1, 8, 8, 8, 8, 4), strict=True))
    if device_bytes > _ARENA_LIMIT:
        raise ValueError("Mini Metal reusable tensors exceed the decode allocation limit")
    window_bytes = device_bytes + _TILE_SLACK
    host_bytes = 3 * device_bytes + 6 * _SOURCE_LIMIT
    if runner.direct_mini_metal is not None and not runner.direct_mini_metal.shared:
        host_bytes += device_bytes  # CPU copies of managed transfer buffers.
    if any(layout.scale_group != 1 for layout, _ in shapes):
        host_bytes += 2 * maxima[1]

    def operation(scope, stamp, program):
        _require_window(scope, window_bytes)
        with scope.observer.policy.reserve_ram(host_bytes, "Mini Metal reusable tile transfers", _optional_coalesced=True), \
                closing(sqlite3.connect(scope.lease.ledger.path.as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
            shader, _ = _load_shader(scope, stamp, program)
            arena = _TileArena(scope, db, shapes, maxima, shader, stamp, window_bytes, cancelled)
            try:
                arena.check()
                result = body(arena)
                arena.check()
                return result
            finally:
                arena.expire()

    return _with_metal_window(runner, window_bytes, operation, cancelled,
        expected_grant=expected_grant, expected_program=expected_program)
