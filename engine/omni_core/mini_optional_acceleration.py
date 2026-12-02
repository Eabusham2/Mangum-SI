"""Exact transient NPU/TPU/LPU/XPU projection for a CPU-owned Mini."""
from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
from time import monotonic
from weakref import WeakKeyDictionary

import torch

from .acceleration import acceleration_enabled
from .accelerator_storage import optional_device_snapshot, optional_storage_execution
from .cooperative_projection import _GpuRunner, _sync
from .graph_npu import COMPILATION_RAM_BYTES, close_graph_npu_runtimes, get_graph_npu_runtime
from .mini_connected_load_authority import _ledger_identity, _open_ledger
from .mini_connected_metal_acceleration import _ChatForward, _DeviceProjection, _ROUTING_FORWARD, _forward_hook, _retire_runner
from .mini_cuda_chat_authority import _CudaProjectionBudget
from .mini_optional_projection import MiniOptionalTileUnavailable, graph_digit_product, project_exact_digits
from .mini_projection_preferences import (_GRAPH_PROJECTION, _OPTIONAL_PROJECTION, _ROCM_PROJECTION,
    mini_cpu_policy_can_borrow_projection, mini_regional_projection_grant_matches)
from .offload import ResourcePolicy
from .optional_packed_kernels import _optional_native_dispatch, _sdk_identity
from .shared_resource_ledger import SharedResourceLedger


_HISTORY, _RUNNERS = WeakKeyDictionary(), {}
_DEVICE_BYTES = 2 * 1024 * 1024
_MAX_TILES = 64


def _is_rocm(device, physical_id):
    return (device.startswith("cuda:") and bool(getattr(torch.version, "hip", None))
            and _ROCM_PROJECTION.fullmatch(physical_id) is not None)


def selected_optional_grant(payer):
    if (not acceleration_enabled() or type(payer) is not ResourcePolicy or payer.execution_device != "cpu"
            or not mini_cpu_policy_can_borrow_projection(payer)):
        return None
    owner, worker_pid = payer.shared_resource_owner_id, os.getpid()
    session, main_text = os.environ.get("OMNI_MEMORY_OWNER_SESSION"), os.environ.get("OMNI_MEMORY_OWNER_PID", "")
    path, ledger = os.environ.get("OMNI_SHARED_RESOURCE_LEDGER"), payer._shared_ledger_instance
    if (payer._trusted_memory_actor != owner or os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID") != str(worker_pid)
            or not main_text.isascii() or not main_text.isdecimal() or not 1 <= len(main_text) <= 10
            or not path or type(ledger) is not SharedResourceLedger or ledger.path != Path(path) or ledger.pid != worker_pid):
        return None
    main_pid = int(main_text)
    if not 0 < main_pid < 2**31 or main_pid == worker_pid:
        return None
    try:
        with _open_ledger(ledger.path, _ledger_identity(ledger.path), "ro") as db:
            db.execute("BEGIN")
            grants = ledger._device_grants(db, owner=owner)
            if len(grants) != 1 or not ledger._valid_device_grant(grants[0]):
                return None
            grant = grants[0]
            if not mini_regional_projection_grant_matches(payer, db, grant):
                return None
            device = grant["execution_device"]
            graph = _GRAPH_PROJECTION.fullmatch(device) is not None
            rocm = _is_rocm(device, grant["device_id"])
            if graph and (grant["device_id"] != device or grant["memory_group_id"] != "ram:system"
                    or not grant["shared_with_ram"] or grant["ceiling"] < _DEVICE_BYTES + COMPILATION_RAM_BYTES):
                return None
            if rocm and grant["memory_group_id"] != ("ram:system" if grant["shared_with_ram"] else grant["device_id"]):
                return None
            if not (graph or rocm) and (not optional_storage_execution(device) or not (match := _OPTIONAL_PROJECTION.fullmatch(grant["device_id"]))):
                return None
            backend = device.split(":", 1)[0]
            if (not (graph or rocm) and match[1] != backend or (grant["pid"], grant["session"]) != (main_pid, session)
                    or grant["ceiling"] < _DEVICE_BYTES
                    or backend == "npu" and os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE") != "1"):
                return None
            row = db.execute("SELECT budget FROM active_runtime_ram WHERE owner=? AND epoch=? AND pid=? AND session=?",
                (owner, grant["epoch"], main_pid, session)).fetchone()
            if row is None or type(row[0]) is not int or row[0] <= 0 or grant["shared_with_ram"] and grant["ceiling"] > row[0]:
                return None
            return grant
    except (ValueError, OSError, sqlite3.Error):
        return None


def _runner(payer, grant):
    if selected_optional_grant(payer) != grant:
        return None
    device = grant["execution_device"]
    if _GRAPH_PROJECTION.fullmatch(device):
        return _GraphAdapter(payer, grant)
    try:
        budget = _CudaProjectionBudget(payer, grant)  # Same byte-transport policy, not NVIDIA arithmetic.
        if _is_rocm(device, grant["device_id"]):
            actual, _ = budget.device_resources._entry(device, budget.status(fresh_memory_sample=True), fresh=True)
            if actual.get("miniRocmProjection") is not True or not torch._C._dispatch_has_kernel_for_dispatch_key("aten::mm", "CUDA"):
                return None
        else:
            actual = optional_device_snapshot(torch, device)
        if (not actual["tensorStorageSupported"] or (actual["id"], actual["memoryGroupId"], actual["unifiedMemory"])
                != (grant["device_id"], grant["memory_group_id"], bool(grant["shared_with_ram"]))
                or not 0 < grant["ceiling"] <= actual["totalBytes"]):
            return None
        return _GpuRunner(budget, actual)
    except (RuntimeError, ValueError, TypeError, OSError):
        return None


class _GraphAdapter:
    def __init__(self, payer, grant):
        self.payer, self.grant = payer, grant
        self.device = grant["execution_device"]
        self.policy = _CudaProjectionBudget(payer, grant)

    def close(self):
        # The unladen stateless graph is separately retained under the RCC
        # RAM lease for the enclosing request, not owned by any single tile.
        pass

    def project_window(self, geometry, body, stamp, cancelled):
        cancelled = cancelled or (lambda: False)
        graph = get_graph_npu_runtime(self.device, policy=self.payer, qualify=True, cancelled=cancelled)
        self.policy.require_device(self.device, _DEVICE_BYTES, "Mini integrated NPU digit tiles")
        arena = _OptionalArena(self, None, geometry, stamp, cancelled, self.grant)

        def run(a, b):
            if monotonic() > arena.end:
                raise MiniOptionalTileUnavailable("Mini graph NPU could not finish the bounded tile window")
            try:
                return graph.digit_tile(a, b, cancelled=cancelled)
            except (RuntimeError, ValueError) as error:
                raise MiniOptionalTileUnavailable("Mini graph NPU declined an exact digit tile") from error

        arena.graph_product = lambda a, b: graph_digit_product(a, b, run)
        return body(arena)


class _OptionalArena:
    def __init__(self, runner, window, shapes, fingerprint, cancelled, grant):
        self.runner, self.window, self.shapes, self.fingerprint = runner, window, shapes, fingerprint
        self.cancelled, self.grant = cancelled, grant
        self.end, self.launches, self.tiles = monotonic() + 0.25, 0, 0
        self.graph_product = None

    def product(self, left, right):
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("Mini accelerator projection stopped before dispatch")
        if monotonic() > self.end:
            raise MiniOptionalTileUnavailable("Mini optional accelerator window did not fit the bounded trial")
        device, window = self.runner.device, self.window
        self.launches += 1
        if self.graph_product is not None:
            return self.graph_product(left, right)
        retained = len(window.values)
        try:
            with _optional_native_dispatch(device, strict_composites=True):
                a = window.keep(torch.from_numpy(left).to(device=device, copy=True))
                b = window.keep(torch.from_numpy(right).to(device=device, copy=True))
                actual = window.keep(torch.mm(a, b))
                if actual.dtype != torch.float32 or tuple(actual.shape) != (left.shape[0], right.shape[1]):
                    raise ValueError("Mini accelerator changed the digit tile dtype or layout")
                answer = torch.empty(tuple(actual.shape), dtype=torch.float32, device="cpu")
                answer.copy_(actual, non_blocking=False)
        except (RuntimeError, ValueError, TypeError, OSError) as error:
            if isinstance(error, InterruptedError):
                raise
            # Fence before offering CPU fallback. A failed fence keeps the
            # real tensors and lease until the owning runner retires them.
            _sync(device)
            del window.values[retained:]
            raise MiniOptionalTileUnavailable("Mini accelerator refused the exact registered matrix tile") from error
        _sync(device)
        del window.values[retained:]
        return answer.numpy()

    def project(self, source, activity):
        if (source.layout, activity.shape[0]) not in self.shapes or self.tiles >= _MAX_TILES:
            raise MiniOptionalTileUnavailable("Mini accelerator tile is outside its admitted geometry")
        if self.runner.policy.shared_ledger.device_grant(self.runner.policy.shared_resource_owner_id, self.runner.device) != self.grant:
            raise MiniOptionalTileUnavailable("Mini accelerator lost the selected RCC grant")
        self.tiles += 1
        start = self.launches
        rows = project_exact_digits(source, activity.tolist(), self.product, self.cancelled)
        if self.launches == start:
            raise MiniOptionalTileUnavailable("No exact accelerator digit tiles were eligible")
        if getattr(self.runner, "_mini_optional_program", None) != self.fingerprint:
            self.runner._mini_optional_program = self.fingerprint
        return torch.tensor(rows, dtype=torch.float64, device="cpu")


class _OptionalProjection(_DeviceProjection):
    max_tiles = _MAX_TILES
    unrepresentable = MiniOptionalTileUnavailable


class _OptionalForward:
    backend, label = "accelerator", "accelerator"
    projection = _OptionalProjection
    runner_program = "_mini_optional_program"

    def _grant(self):
        return selected_optional_grant(self.payer)

    def _runner(self):
        return _runner(self.payer, self.grant)

    def _artifact_stamp(self):
        return (_sdk_identity(self.grant["execution_device"]), getattr(torch.version, "hip", None),
            project_exact_digits.__code__, _OptionalArena.product.__code__)

    def _program_current(self, program, stamp):
        return program == stamp

    def _program_id(self, program):
        return program

    def _tiles(self, runner, geometry, body, cancelled, live):
        if self._grant() != self.grant:
            return None
        stamp = self._artifact_stamp()
        if live and self.program != stamp:
            return None
        shapes = frozenset(geometry)
        reserve = max((256 * batch * (layout.rows + layout.cols + sum(layout.ranks))
            for layout, batch in shapes), default=0) + 2 * _DEVICE_BYTES
        if reserve > 32 * 1024 * 1024:
            return None
        with self.payer.reserve_ram(reserve, "Mini exact accelerator digit workspace", _optional_coalesced=True):
            if type(runner) is _GraphAdapter:
                return runner.project_window(shapes, body, stamp, cancelled)
            return runner.run_owned(_DEVICE_BYTES,
                lambda window: body(_OptionalArena(runner, window, shapes, stamp, cancelled, self.grant)),
                cleanup_files=(__file__,))


class _ConnectedOptionalForward(_OptionalForward, _ChatForward):
    histories, runners = _HISTORY, _RUNNERS


def close_optional_runner(decoder):
    _retire_runner(decoder, _RUNNERS)
    _HISTORY.pop(decoder, None)


def close_optional_graph(payer, grant):
    if _GRAPH_PROJECTION.fullmatch(grant["execution_device"]):
        close_graph_npu_runtimes(policy=payer)


@contextmanager
def mini_connected_optional_execution(decoder, source, kernel, *, cancelled=None):
    _retire_runner(decoder, _RUNNERS)
    grant = None if _ROUTING_FORWARD.get() is not None else selected_optional_grant(source.policy)
    if grant is None:
        yield None
        return
    route = _ConnectedOptionalForward(decoder, source.policy, kernel, grant, cancelled)
    with _forward_hook(route):
        try:
            yield route.report
        finally:
            route.used = True
            if route.cached_plan is not None:
                route.cached_plan.done = True
                route.cached_plan = None
            close_optional_graph(source.policy, grant)
