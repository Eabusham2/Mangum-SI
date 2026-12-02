"""Process-private, lease-owned format-9 mount, not full application readiness."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
import os
from pathlib import Path
import re
import stat
import tempfile
import threading

from .brain_lease import BrainOwnerLease
from .mini_connected_layout import is_mini_connected_digest
from .native_core_paging import NativeCorePager
from .offload import ResourcePolicy
from .working_attention_paging import WorkingAttentionPager


_REQUEST = ContextVar("mini_connected_worker_load", default=None)
MOUNT_ONLY = "Connected Mini is a native mount only; this operation needs complete application custody."


def has_mini_connected_stage(storage):
    # A stage (including a linked or incomplete one) is never solo custody.
    return os.path.lexists(storage / "engine" / "mini-connected-sources")


@dataclass(frozen=True)
class MiniConnectedLoadPlan:
    """One original CPU payer and already reviewed pager limits, never RPC data."""

    policy: ResourcePolicy
    root_sha256: str
    cpu_hot_bytes: int
    resident_bytes: int
    scratch_bytes: int
    tile_bytes: int
    page_tokens: int
    resume_checkpoint: tuple[str, str] | None = None
    region_scratch_bytes: tuple[int, ...] = ()
    region_cpu_hot_bytes: tuple[int, ...] = ()
    region_resident_bytes: tuple[int, ...] = ()

    def require(self, storage):
        if not is_mini_connected_digest(self.root_sha256):
            raise ValueError("Connected Mini needs its exact admitted CPU and primary-storage policy")
        if self.resume_checkpoint is not None and (type(self.resume_checkpoint) is not tuple or len(self.resume_checkpoint) != 2
                or type(self.resume_checkpoint[0]) is not str or not re.fullmatch(r"[a-f0-9]{32}", self.resume_checkpoint[0])
                or not is_mini_connected_digest(self.resume_checkpoint[1])):
            raise ValueError("Connected Mini Load needs its exact reviewed cursor and manifest")
        _require_mini_connected_cpu_plan(self, storage, region_scratch_bytes=self.region_scratch_bytes)
        hot = self.region_cpu_hot_bytes
        if (type(hot) is not tuple or hot and (not 2 <= len(hot) <= 256
                or any(type(n) is not int or not 0 < n < (1 << 53) for n in hot) or sum(hot) > self.cpu_hot_bytes)):
            raise ValueError("Connected Mini needs its bounded per-region CPU weight budget")
        resident = self.region_resident_bytes
        if (type(resident) is not tuple or resident and (not 2 <= len(resident) <= 256
                or self.region_scratch_bytes and len(resident) != len(self.region_scratch_bytes)
                or any(type(n) is not int or not 0 < n < (1 << 53) for n in resident) or sum(resident) > self.resident_bytes)):
            raise ValueError("Connected Mini needs its bounded per-region resident context budget")
        lengths = {len(values) for values in (hot, resident, self.region_scratch_bytes) if values}
        if len(lengths) > 1:
            raise ValueError("Connected Mini needs matching ordered regional resource maps")


def _require_mini_connected_cpu_plan(plan, storage, *, region_scratch_bytes=()):
    payer = plan.policy
    if (type(payer) is not ResourcePolicy or payer.probe_path.resolve() != storage / "engine"
            or payer.shared_resource_owner_id != storage.name or payer.execution_device != "cpu"
            or payer.include_accelerator_memory or payer.shared_storage_pool_bytes <= 0
            or any(type(n) is not int or not 0 < n < (1 << 53) for n in (
                plan.cpu_hot_bytes, plan.resident_bytes, plan.tile_bytes, plan.page_tokens))
            or type(plan.scratch_bytes) is not int or not 0 <= plan.scratch_bytes <= payer.shared_storage_pool_bytes):
        raise ValueError("Connected Mini needs its exact admitted CPU and primary-storage policy")
    # Only a Load plan selects a regional scratch map. Merge assembles into
    # its reviewed primary-storage owner, never an external retained KV pool.
    scratch = region_scratch_bytes
    mapped = bool(scratch)
    if (type(scratch) is not tuple or mapped and (not 2 <= len(scratch) <= 256 or plan.scratch_bytes != 0
            or any(type(n) is not int or n < 0 or n % 4096 for n in scratch)
            or not 0 < sum(scratch) <= payer.shared_storage_pool_bytes)):
        raise ValueError("Connected Mini needs exact non-overlapping retained KV region caps")
    settings = None if payer.device_resources is None else payer.device_resources.settings
    training = getattr(payer, "_mini_training_spill_budget", None) is not None
    if (mapped != payer._retained_kv_drive_placement or mapped and settings is None
            or settings is not None and (settings["allowStorageSpill"] != (mapped or training)
                or bool(settings["storageDirectories"]) and not (mapped or training) or not mapped and not training and settings["autoIncreaseStorage"]
                or (settings.get("regionalExecution") or {}).get("enabled")
                or any(row["enabled"] and row["deviceId"] != "ram:system"
                    and not ((mapped or training) and row["deviceId"].startswith("storage:")) for row in settings["allocations"]))):
        raise ValueError("Connected Mini requires its admitted CPU payer and exact retained KV placement")


@dataclass
class _Request:
    worker: object
    storage: Path
    plan: MiniConnectedLoadPlan
    thread: int
    lease: BrainOwnerLease | None = None


@contextmanager
def admit_mini_connected_load(worker, storage, plan):
    """Borrow a caller's actual preadmitted plan for one original Worker load."""
    storage = Path(storage).absolute()
    if (getattr(worker, "worker_role", None) != "neural" or type(plan) is not MiniConnectedLoadPlan
            or storage != storage.resolve(strict=True) or _REQUEST.get() is not None):
        raise ValueError("Connected Mini needs one exact neural Worker and its admitted CPU plan")
    plan.require(storage)
    request = _Request(worker, storage, plan, threading.get_ident())
    token = _REQUEST.set(request)
    try:
        yield
    finally:
        _REQUEST.reset(token)


def borrow_mini_connected_load(worker, storage, lease):
    request = _REQUEST.get()
    if request is None:
        return None
    if (request.worker is not worker or request.storage != storage or request.thread != threading.get_ident()
            or request.lease is not None or type(lease) is not BrainOwnerLease or lease.storage_path != storage
            or worker._brain_leases.get(storage.name) is not lease):
        raise ValueError("Connected Mini cannot borrow a different Worker, storage or original lease")
    lease.assert_exclusive()
    request.lease = lease
    return request


class _Mount:
    def __init__(self, request):
        self.request = request
        self.retirements = []
        self.checkpoint = None
        self.application_stores = None
        self.retiring = False
        self.root_sha256 = request.plan.root_sha256

    def require_owner(self):
        request = self.request
        if request.worker._brain_leases.get(request.storage.name) is not request.lease:
            raise RuntimeError("Connected Mini lost its original Worker lease")
        request.lease.assert_exclusive()

    def summary(self):
        self.require_owner()
        if self.retiring:
            raise RuntimeError("Connected Mini is still in retirement")
        selected = self.checkpoint
        storage = self.request.storage
        return {"brainId": storage.name, "storagePath": str(storage), "enginePath": str(storage / "engine"),
            "connectedMini": {"formatVersion": 9, "architectureSha256": selected.selected_root["architectureSha256"],
                "selectedRootSha256": self.root_sha256, "executionDevice": "cpu",
                "regionCount": len(selected.decoder.regions), "mountOnly": True}}

    def require_checkpoint_authority(self, worker, brain, operation_id, *, _suspension=None, _source_cleanup=None):
        from .mini_connected_layout import validate_mini_connected_architecture
        from .mini_connected_sources import _MANIFEST, _record
        from .unlearning_fence import require_snapshot_source_fence

        request, checkpoint, stores = self.request, self.checkpoint, self.application_stores
        if (self.retiring or checkpoint is None or request.worker is not worker
                or worker.brains.get(request.storage.name) is not brain or brain._mini_connected_mount is not self
                or brain.decoder is not checkpoint.decoder or brain.resource_policy is not request.plan.policy
                or stores is None or brain.conversation is not stores.conversation_ledger or brain.replay is not stores.replay
                or brain.paged_working_memory is not stores.paged_working_memory):
            raise ValueError("Connected Mini checkpoint needs its original live Worker mount")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", operation_id):
            raise ValueError("checkpoint operation_id is invalid")
        self.require_owner()
        request.plan.require(request.storage)
        if _suspension is not None:
            self._require_frozen_suspension(worker, brain, *_suspension)
        elif brain.working_attention_pager.status()["livePages"]:
            raise ValueError("Connected Mini checkpoint requires retired joint working activity")
        engine = request.storage / "engine"
        with _record(engine, "brain.json", request.plan.policy) as (current, stamp):
            if stamp != self.root_sha256 or current != checkpoint.selected_root:
                raise ValueError("The mounted Connected Mini Root changed before checkpoint staging")
            if _source_cleanup is None:
                require_snapshot_source_fence(request.storage.name, current, engine, policy=request.plan.policy)
            else:
                from .unlearning_private import require_private_source_cleanup
                if _suspension is not None or "connectedExecution" in current:
                    raise ValueError("Connected Mini cleanup cannot replace an original retained execution")
                require_private_source_cleanup(brain, _source_cleanup)
        with _record(engine / "mini-connected-sources", _MANIFEST, request.plan.policy) as (source, _):
            architecture = validate_mini_connected_architecture(source)
        return architecture

    def _require_frozen_suspension(self, worker, brain, turn_id, session):
        with worker._steering_lock:
            if (worker._chat_steering.get((brain.brain_id, turn_id)) is not session or not session.claimed
                    or not session.generation_open or not session.suspension_freezing):
                raise ValueError("Connected Mini suspension needs its actual frozen generation owner")

    def commit_suspended_generation(self, worker, brain, store, context, cursor, *, phase, worker_state,
                                    journal, continuation, session, cancelled=None):
        """Persist the actual selected token boundary while its cutover remains private."""
        from .execution_checkpoint import ExecutionCheckpointStore
        from .mini_connected_execution_selection import FIELD, mini_connected_execution_replacement, require_mini_connected_cursor_type
        from .mini_connected_suspended_capture import PAUSE_RECEIPT, _FRAME_FIELD, _SuspendedNeuralFrame, effect_free_mini_capture_frontier

        turn_id = context.get("turn_id")
        if (type(turn_id) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", turn_id)
                or type(store) is not ExecutionCheckpointStore or store.engine != brain.engine_path
                or store.brain_id != brain.brain_id
                or context.get("before_parameters") is not journal or worker_state.get("brainId") != brain.brain_id
                or worker_state.get("turnId") != turn_id
                or continuation.get("phase") != phase):
            raise ValueError("Connected Mini cannot seal an unrelated or unsupported continuation")
        require_mini_connected_cursor_type(cursor, phase)
        frame = vars(cursor).pop(_FRAME_FIELD, None)
        if frame is not None and (type(frame) is not _SuspendedNeuralFrame or phase != "single-pass"):
            raise ValueError("Connected Mini neural visual capture requires the original ordinary text boundary")
        self._require_frozen_suspension(worker, brain, turn_id, session)
        replaces = mini_connected_execution_replacement(brain, turn_id, context.get("input_sha256"))
        if frame is not None and (replaces != (None if frame.resumed is None else frame.resumed.selector)
                or frame.resumed is not None and not effect_free_mini_capture_frontier(worker_state, continuation)):
            raise ValueError("Connected Mini re-pause cannot replace a different Resume or an active tool boundary")
        clock = brain._owned_activity_clock()
        previously_paused, previous_root, record = clock.paused, self.root_sha256, None
        clock.pause()
        stage_cancelled = cancelled

        def stage(selected):
            nonlocal record
            self._require_frozen_suspension(worker, brain, turn_id, session)
            if record is not None:
                raise RuntimeError("Connected Mini cannot stage the original suspended cursor twice")
            record = store.stage_mini_connected_generation(brain, context, cursor, phase=phase, worker_state=worker_state,
                journal=journal, continuation=continuation, selected=selected, cancelled=stage_cancelled)
            return record

        def publish(stopped):
            nonlocal stage_cancelled
            stage_cancelled = stopped
            self._commit_checkpoint(worker, brain, turn_id, cancelled=stopped, _suspension=(turn_id, session),
                _stage_execution=stage, _replace_execution=replaces)

        try:
            if frame is None:
                publish(cancelled)
            else:
                observation, capture = frame.commit(cursor, context, session, publish, cancelled)
            if record is None or self.checkpoint.selected_root[FIELD]["checkpointId"] != record["checkpointId"]:
                self.retiring = True
                raise RuntimeError("Connected Mini did not acknowledge the exact suspended token frontier")
            self.checkpoint = replace(self.checkpoint, suspended_clock=(record["minimumContextTokens"],
                record["binding"]["attentionEpoch"], clock.snapshot()))
            if frame is not None:
                # Only the original Chat reply also quotes this exact packet.
                # Nothing new is written into the already sealed cursor.
                vars(cursor)[PAUSE_RECEIPT] = frame.acknowledge(record, observation, capture)
            return record
        except BaseException as error:
            if frame is not None:
                if self.root_sha256 != previous_root:
                    self.retiring = True
                try:
                    frame.abandon(error)
                except BaseException as delivery:
                    self.retiring = True
                    raise error from delivery
            raise
        finally:
            if not previously_paused and self.root_sha256 == previous_root and not self.retiring:
                clock.resume()

    def commit_checkpoint(self, worker, brain, operation_id, *, cancelled=None):
        return self._commit_checkpoint(worker, brain, operation_id, cancelled=cancelled)

    def commit_fresh_attention(self, worker, brain, boundary, *, cancelled=None, _source_cleanup=None):
        if (brain.fresh_attention_boundary is not boundary or type(boundary) is not dict
                or "connectedExecution" in self.checkpoint.selected_root):
            raise ValueError("Connected Mini Fresh Attention requires its own quiet original mounted boundary")
        return self._commit_checkpoint(worker, brain, boundary["operationId"], cancelled=cancelled,
            _fresh_attention_boundary=boundary, _source_cleanup=_source_cleanup)

    def commit_completed_turn(self, worker, brain, trace, turn_receipt, *, cancelled=None):
        from .mini_connected_execution_selection import mini_connected_execution_replacement, mini_connected_recovery_completion

        if (not brain.traces or brain.traces[-1] is not trace or type(turn_receipt) is not dict
                or not any(receipt is turn_receipt for receipt in brain.completed_chat_turns)):
            raise ValueError("Connected Mini completion needs its exact committed turn rows")
        replaces = mini_connected_execution_replacement(brain, turn_receipt["turnId"], turn_receipt["inputSha256"])
        settled_marker = None
        if replaces is not None:
            final = brain.traces[-2] if len(brain.traces) > 1 else None
            sealed = mini_connected_recovery_completion(brain, turn_receipt, final, attention_epoch=trace["attention_epoch"])
            if sealed is not None:
                brain.traces.append(sealed)
                if sealed["recovery"].get("settledReadOnlyTools") is True:
                    settled_marker = sealed
        try:
            return self._commit_checkpoint(worker, brain, trace["id"], cancelled=cancelled, _replace_execution=replaces,
                _settled_recovery_marker=settled_marker)
        except BaseException:
            if settled_marker is not None:
                self.retiring = True  # Scratch proof must not enter an unrelated later Root.
            raise

    def _commit_checkpoint(self, worker, brain, operation_id, *, cancelled=None, _suspension=None, _stage_execution=None,
                           _replace_execution=None, _fresh_attention_boundary=None, _source_cleanup=None, _settled_recovery_marker=None):
        from .brain import _iso_now
        from .mini_connected_application import MiniConnectedPublicationUncertain, commit_mini_connected_checkpoint
        from .mini_connected_application_state import write_mini_connected_controller_state
        from .mini_connected_replay_queue import write_mini_connected_replay_queue

        if (_suspension is None) != (_stage_execution is None):
            raise ValueError("Connected Mini suspension must pair its live owner with its exact cursor writer")
        architecture = self.require_checkpoint_authority(worker, brain, operation_id, _suspension=_suspension, _source_cleanup=_source_cleanup)
        request, checkpoint, stores = self.request, self.checkpoint, self.application_stores

        def require_cleanup_current():
            from .unlearning_private import require_private_source_cleanup
            fence = require_private_source_cleanup(brain, _source_cleanup)
            if (brain.unlearningSourceFence is not _source_cleanup or fence["state"] != "committing"
                    or fence["nativeClean"] or _fresh_attention_boundary is not brain.fresh_attention_boundary):
                raise ValueError("Connected Mini cleanup lost its original authorized Root publication")

        def stopped():
            return worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

        if stopped():
            raise InterruptedError("Connected Mini checkpoint was cancelled before conversation staging")
        # As in an ordinary AdaptiveBrain save, turn buffers enter the real
        # ledger before sealing its snapshot. They never change the old Root.
        if _settled_recovery_marker is None:
            stores.conversation_ledger.backfill(brain.messages, brain.traces)
        else:
            if (_replace_execution is None or _suspension is not None or not brain.traces or brain.traces[-1] is not _settled_recovery_marker
                    or _settled_recovery_marker.get("kind") != "mini-connected-effect-free-resume"
                    or _settled_recovery_marker.get("recovery", {}).get("settledReadOnlyTools") is not True):
                raise ValueError("Connected Mini cannot attach a settled utility marker to another checkpoint")
            stores.conversation_ledger.backfill(brain.messages, brain.traces[:-1])
            # The verified terminal proof is the actual ledger head, even
            # when an ordinary observed row's timestamp sorts later.
            stores.conversation_ledger._append_rows((("trace", _settled_recovery_marker),), require_new=True)
            head = stores.conversation_ledger.connection.execute("SELECT entry_key FROM entries ORDER BY sequence DESC LIMIT 1").fetchone()
            if head != ("trace:" + _settled_recovery_marker["id"],):
                raise RuntimeError("Connected Mini settled utility marker did not become the exact conversation head")
        write_mini_connected_controller_state(brain, stores, cancelled=stopped)
        write_mini_connected_replay_queue(brain, stores)
        try:
            committed = commit_mini_connected_checkpoint(request.storage, architecture, checkpoint.links, checkpoint.decoder,
                expected_root_sha256=self.root_sha256, cancelled=stopped,
                application_stores=stores, _growth_operation_id=operation_id, _stage_execution=_stage_execution,
                _replace_execution=_replace_execution, _fresh_attention_boundary=_fresh_attention_boundary,
                _source_cleanup=(_source_cleanup, require_cleanup_current) if _source_cleanup is not None else None)
        except MiniConnectedPublicationUncertain:
            self.retiring = True
            raise
        self.root_sha256 = committed.root_sha256
        self.checkpoint = replace(checkpoint, selected_root=committed.root, suspended_clock=None)
        self.require_owner()
        return {"format": "omni-neural-checkpoint", "formatVersion": 5, "brainId": request.storage.name,
            "operationId": operation_id, "committed": True, "snapshotCreated": False, "createdAt": _iso_now(),
            "metadataSha256": committed.root_sha256, "connectedMini": {
                "architectureSha256": committed.root["architectureSha256"],
                "selectedLinkBank": committed.root["selectedLinkBank"], "selectedRegions": committed.root["selectedRegions"],
                "applicationState": committed.root["applicationState"]}}

    def close(self):
        if not self.retirements:
            return
        self.require_owner()
        self.retiring = True
        while self.retirements:
            self.retirements[-1]()
            self.retirements.pop()
        self.checkpoint = None
        self.application_stores = None


def _retire_empty_scratch(scratch, identity):
    try:
        info = scratch.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != identity:
        raise RuntimeError("Connected Mini cannot retire a replaced live scratch directory")
    for directory, _dirs, _files in os.walk(scratch, topdown=False, followlinks=False):
        path = Path(directory)
        if not path.is_symlink():
            path.rmdir()  # The real pagers must already have retired their exact files.


def _retire_weights(weights):
    if weights.close()["osHeldResidue"]:
        raise RuntimeError("Connected Mini native weight pager still owns unsettled spill files")


def load_leased_mini_connected(cls, storage, expected_brain_id, runtime_config, request):
    from .mini_connected_application import _FORMAT, open_mini_connected_checkpoint
    from .mini_connected_application_state import open_mini_connected_application_stores
    from .mini_connected_cortex import bind_mini_connected_cortex
    from .mini_connected_layout import validate_mini_connected_architecture
    from .mini_connected_sources import _MANIFEST, _record
    from .unlearning_fence import require_snapshot_source_fence

    if request is None or request is not _REQUEST.get() or request.lease is None:
        raise ValueError("Connected Mini Load requires its original Worker lease and an admitted CPU plan")
    if (runtime_config is not None or expected_brain_id != request.storage.name
            or Path(storage).absolute() != request.storage or request.thread != threading.get_ident()):
        raise ValueError("Connected Mini Load cannot change its admitted CPU policy or selected identity")
    mount = _Mount(request)
    mount.require_owner()
    storage, plan = request.storage, request.plan
    plan.require(storage)
    engine = storage / "engine"
    payer = plan.policy
    cancelled = request.worker._cooperative_cancel.is_set
    try:
        with payer.active_operation("connected-mini-load"):
            with _record(engine, "brain.json", payer) as (selected, root_sha):
                if selected.get("format") != _FORMAT or root_sha != plan.root_sha256:
                    raise ValueError("Connected Mini Load plan selected another saved Root")
                require_snapshot_source_fence(storage.name, selected, engine, policy=payer)
            # The existing decoder divides its second set of budgets across
            # regional owners. They share the original payer, not parent grants.
            with payer.reserve_ram(2 * (plan.cpu_hot_bytes + plan.resident_bytes) + plan.tile_bytes,
                                   "Connected Mini reviewed pager admission"):
                pass
            payer.require_disk(0, "Connected Mini approved primary storage")
            scratch = Path(tempfile.mkdtemp(prefix=".mini-connected-live-", dir=engine))
            scratch_stat = scratch.lstat()
            scratch_id = (scratch_stat.st_dev, scratch_stat.st_ino)
            mount.retirements.append(lambda: _retire_empty_scratch(scratch, scratch_id))
            weights = NativeCorePager(scratch / "weights", cpu_hot_bytes=plan.cpu_hot_bytes,
                accelerator_hot_bytes=0, resource_policy=payer, reserve_disk=payer.require_disk)
            mount.retirements.append(lambda: _retire_weights(weights))
            working = WorkingAttentionPager(scratch / "context", resident_budget_bytes=plan.resident_bytes,
                scratch_budget_bytes=plan.scratch_bytes, device_tile_budget_bytes=plan.tile_bytes,
                page_tokens=plan.page_tokens, resource_policy=payer)
            mount.retirements.append(working.close)
            opened = open_mini_connected_checkpoint(storage, weights, working, scratch / "regions", cancelled=cancelled,
                _resume_checkpoint=plan.resume_checkpoint, _region_scratch_bytes=plan.region_scratch_bytes,
                _region_cpu_hot_bytes=plan.region_cpu_hot_bytes, _region_resident_bytes=plan.region_resident_bytes)
            checkpoint = opened.__enter__()
            mount.retirements.append(lambda: opened.__exit__(None, None, None))
            with _record(engine / "mini-connected-sources", _MANIFEST, payer) as (source, _):
                descriptor = validate_mini_connected_architecture(source)
            if descriptor["sha256"] != checkpoint.selected_root["architectureSha256"]:
                raise ValueError("Connected Mini controller requires its original selected architecture")
            cortex = bind_mini_connected_cortex(checkpoint.decoder, checkpoint.links, descriptor)
            application = open_mini_connected_application_stores(storage, checkpoint.selected_root,
                scratch / "application", payer, cancelled=cancelled)
            stores = application.__enter__()
            mount.retirements.append(lambda: application.__exit__(None, None, None))
            # Runtime resource authority is the preadmitted target, not the
            # first retained region's historical CPU or storage preferences.
            config = replace(checkpoint.decoder.config, name=storage.name, device="cpu",
                hardware_tier=descriptor["hardwareTier"], router_neurons=sum(cortex.current_router_widths()),
                ram_reserve_bytes=payer.configured_ram_reserve, disk_reserve_bytes=payer.configured_disk_reserve,
                system_ram_share_percent=payer.configured_system_ram_share_percent,
                storage_bytes_per_second=payer.storage_bytes_per_second, storage_pool_bytes=payer.shared_storage_pool_bytes,
                working_attention_scratch_budget_bytes=plan.scratch_bytes,
                device_resource_settings=None if payer.device_resources is None else deepcopy(payer.device_resources.settings))
            brain = cls.__new__(cls)
            mount.checkpoint, mount.application_stores = checkpoint, stores
            brain._mini_connected_mount = mount
            brain.brain_id, brain.storage_path, brain.engine_path = storage.name, storage, engine
            brain.resource_policy, brain.decoder = payer, checkpoint.decoder
            brain.core_pager, brain.working_attention_pager = weights, working
            brain._attach_mini_connected_controller(config, cortex, scratch, stores)
            from .mini_connected_decoder import bind_mini_connected_depth_controller
            bind_mini_connected_depth_controller(brain, mount)
            if checkpoint.suspended_clock is not None:
                from .activity_clock import ActivityClock
                minimum, epoch, clock = checkpoint.suspended_clock
                if minimum > brain.config.max_seq_len or epoch != brain._attention_epoch():
                    raise ValueError("Connected Mini cannot mount the cursor outside its exact context or attention boundary")
                brain.activity_clock = ActivityClock.from_state(clock)
            from .mini_connected_working_clock import restore_mini_connected_working_clock
            restore_mini_connected_working_clock(brain)
            from .mini_connected_resident_working import restore_mini_connected_resident_working
            restore_mini_connected_resident_working(brain, stores, cancelled=cancelled)
            from .mini_connected_lifecycle_runtime import restore_regional_lifecycles
            restore_regional_lifecycles(brain, stores, descriptor, cancelled=cancelled)
            with _record(engine, "brain.json", payer) as (reopened, root_sha):
                if root_sha != plan.root_sha256 or reopened != checkpoint.selected_root:
                    raise ValueError("Connected Mini selected Root changed before Worker adoption")
                require_snapshot_source_fence(storage.name, reopened, engine, policy=payer)
            if cancelled():
                raise InterruptedError("Connected Mini Worker load was cancelled before adoption")
            mount.require_owner()
    except BaseException as error:
        try:
            mount.close()
        except BaseException as cleanup:
            error.mini_connected_retirement = mount
            error.mini_connected_cleanup_error = cleanup
        raise

    return brain
