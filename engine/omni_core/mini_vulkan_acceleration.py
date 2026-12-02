"""Whole-pass qualified solo/connected Mini borrowing of a Vulkan GPU."""
from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import sys
from threading import get_ident
from time import monotonic
from weakref import WeakKeyDictionary

import torch

from .acceleration import acceleration_enabled
from .cooperative_projection import ProjectionRetirementPending
from .mini_connected_load_authority import _ledger_identity, _open_ledger
from .mini_connected_metal_acceleration import _ChatForward, _DeviceProjection, _ROUTING_FORWARD, _forward_hook, _retire_runner
from .mini_optional_projection import MiniOptionalTileUnavailable, project_exact_digits
from .mini_projection_preferences import _VULKAN_PROJECTION, mini_cpu_policy_can_borrow_projection, mini_regional_projection_grant_matches
from .mini_vulkan_direct import WINDOW_BYTES, VulkanSession, direct_artifact
from .offload import ResourcePolicy
from .shared_resource_ledger import SharedQuotaPause, SharedResourceLedger


_HISTORY, _RUNNERS = WeakKeyDictionary(), {}
_MAX_TILES = 64


def selected_vulkan_grant(payer):
    if (sys.platform not in ("win32", "linux") or not acceleration_enabled() or type(payer) is not ResourcePolicy
            or payer.execution_device != "cpu" or not mini_cpu_policy_can_borrow_projection(payer)):
        return None
    owner, worker_pid = payer.shared_resource_owner_id, os.getpid()
    session, main_text = os.environ.get("OMNI_MEMORY_OWNER_SESSION"), os.environ.get("OMNI_MEMORY_OWNER_PID", "")
    path, ledger = os.environ.get("OMNI_SHARED_RESOURCE_LEDGER"), payer._shared_ledger_instance
    if (payer._trusted_memory_actor != owner or os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID") != str(worker_pid)
            or not main_text.isascii() or not main_text.isdecimal() or not 1 <= len(main_text) <= 10
            or not session or not path or type(ledger) is not SharedResourceLedger
            or ledger.path != Path(path) or ledger.pid != worker_pid):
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
            if (_VULKAN_PROJECTION.fullmatch(device) is None or grant["device_id"] != device
                    or grant["memory_group_id"] != ("ram:system" if grant["shared_with_ram"] else device)
                    or (grant["pid"], grant["session"]) != (main_pid, session) or grant["ceiling"] < WINDOW_BYTES):
                return None
            row = db.execute("SELECT budget FROM active_runtime_ram WHERE owner=? AND epoch=? AND pid=? AND session=?",
                (owner, grant["epoch"], main_pid, session)).fetchone()
            if row is None or type(row[0]) is not int or row[0] <= 0 or grant["shared_with_ram"] and grant["ceiling"] > row[0]:
                return None
        return grant if direct_artifact() is not None else None
    except (ValueError, OSError, sqlite3.Error):
        return None


def _stop(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini Vulkan projection stopped")


class _Arena:
    def __init__(self, session, shapes, cancelled):
        self.session, self.shapes, self.cancelled = session, shapes, cancelled
        self.tiles = self.launches = 0
        self.end = monotonic() + 0.25

    def check(self):
        _stop(self.cancelled)
        if monotonic() > self.end:
            raise MiniOptionalTileUnavailable("Mini Vulkan exceeded the bounded projection window")

    def product(self, activity, signs, rows):
        self.check()
        result = self.session.project(activity, signs, rows, self.check)
        self.launches += 1
        return result

    def project(self, source, activity):
        self.check()
        if ((source.layout, activity.shape[0]) not in self.shapes or self.tiles >= _MAX_TILES
                or activity.device.type != "cpu" or activity.dtype != torch.float64):
            raise MiniOptionalTileUnavailable("Mini Vulkan tile is outside the admitted CPU geometry")
        session = self.session
        try:
            matches = session.ledger.device_grant(session.owner, session.device) == session.grant
        except SharedQuotaPause:
            matches = False
        if not matches:
            raise MiniOptionalTileUnavailable("Mini Vulkan lost the current Main resource grant")
        self.tiles += 1
        start = self.launches
        rows = project_exact_digits(source, activity.tolist(), None, self.cancelled, packed_product=self.product)
        if self.launches == start:
            raise MiniOptionalTileUnavailable("No exact Mini factor dots ran on Vulkan")
        return torch.tensor(rows, dtype=torch.float64, device="cpu")


class _VulkanProjection(_DeviceProjection):
    max_tiles = _MAX_TILES
    unrepresentable = MiniOptionalTileUnavailable


class VulkanForward:
    """Keep one acknowledged device context across comparison and live tiles."""
    backend, label = "vulkan", "Vulkan"
    projection = _VulkanProjection

    def _grant(self):
        return selected_vulkan_grant(self.payer)

    def _artifact_stamp(self):
        artifact = direct_artifact()
        return None if artifact is None else (artifact.fingerprint, project_exact_digits.__code__, VulkanSession.project.__code__)

    def _program_current(self, program, stamp):
        return program is not None and stamp is not None and program[0] == stamp

    def _program_id(self, program):
        return program

    def close_vulkan(self):
        stopped = sys.exc_info()[1]
        try:
            _retire_runner(self.decoder, self.runners)
        except ProjectionRetirementPending as cleanup:
            if not isinstance(stopped, InterruptedError):
                raise
            stopped.retirement_owner, stopped.cleanup_error = cleanup.retirement_owner, cleanup
            raise stopped from cleanup

    def window(self, geometry, body, cancelled, *, live=False):
        _stop(cancelled)
        if self.thread != get_ident() or self._grant() != self.grant:
            return None
        artifact = direct_artifact()
        stamp = self._artifact_stamp()
        if artifact is None or stamp is None or live and not self._program_current(self.program, stamp):
            return None
        shapes = frozenset(geometry)
        reserve = max((256 * batch * (layout.rows + layout.cols + sum(layout.ranks))
            for layout, batch in shapes), default=0) + 2 * 1024 * 1024
        if not shapes or reserve > 32 * 1024 * 1024:
            return None
        with self.payer.reserve_ram(reserve, "Mini Vulkan exact fixed-point host workspace", _optional_coalesced=True):
            session = self.runners.get(self.decoder)
            if session is None:
                session = VulkanSession(self.payer, self.grant, artifact)
                self.runners[self.decoder] = session
                try:
                    session.open()
                except BaseException:
                    self.close_vulkan()
                    raise
            if not session.ready or session.grant != self.grant or session.artifact is not artifact:
                return None
            program = (stamp, session.observed.identity)
            if live and self.program != program:
                return None  # A distinct driver/heap cannot reuse this choice.
            arena = _Arena(session, shapes, cancelled)
            result = body(arena)
            if arena.launches and self.program != program:
                self.program = program
            return result


class ConnectedVulkanForward(VulkanForward, _ChatForward):
    histories, runners = _HISTORY, _RUNNERS


def solo_vulkan_forward_type():
    from .mini_solo_metal_acceleration import _LiveForward

    class SoloVulkanForward(VulkanForward, _LiveForward):
        pass

    return SoloVulkanForward


def close_connected_vulkan(decoder):
    _retire_runner(decoder, _RUNNERS)
    _HISTORY.pop(decoder, None)


@contextmanager
def mini_connected_vulkan_execution(decoder, source, kernel, *, cancelled=None):
    _retire_runner(decoder, _RUNNERS)
    grant = None if _ROUTING_FORWARD.get() is not None else selected_vulkan_grant(source.policy)
    if grant is None:
        yield None
        return
    route = ConnectedVulkanForward(decoder, source.policy, kernel, grant, cancelled)
    with _forward_hook(route):
        try:
            yield route.report
        finally:
            route.used = True
            if route.cached_plan is not None:
                route.cached_plan.done = True
                route.cached_plan = None
            route.close_vulkan()
