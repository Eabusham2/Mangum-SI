"""Exact logical native16 updates for the existing Standard regional subtree.

The existing collective controller accumulates repeated causal uses before one
seeded update. Its derivative/beforeimage journal is RAM-first, or one explicitly
admitted selected-drive file with a held RAM journal window. No weights are
cloned into another model and no process RNG is advanced or restored.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import threading
from types import SimpleNamespace

import torch

from .offload import NeuralStateResourcePause
from .packed_collective import PackedCollectiveController
from .packed_collective_hooks import current_packed_derivative_sink, packed_derivative_sink
from .parameter_diagnostics import native_parameter_read_only
from .standard_regional import StandardRegionalRevisiting, standard_regional_for
from .standard_regional_tensor_read import (StandardRegionalTensorReader, standard_source_read_fence,
    standard_runtime_source_bindings, standard_runtime_source_fence)
from .standard_image_source_read import issue_automatic_image_receipt


_ACTIVE = ContextVar("omni_standard_regional_learning", default=None)
_CALLBACK = ContextVar("omni_standard_regional_backward_callback", default=None)
_CLEANUP = "_standard_regional_learning_cleanup"
_MEDIA_SOURCE_DIGEST = StandardRegionalRevisiting.source_digest
_MEDIA_READER_DIGEST = StandardRegionalTensorReader.digest


def _actual_publication(value):
    from .standard_regional_feedback import StandardFeedbackPublication
    from .standard_action_outcome import StandardOutcomePublication
    if type(value) is StandardOutcomePublication:
        value.require()
        return True
    return type(value) is StandardFeedbackPublication


def source_identity(texts, *, policy=None):
    """Hash already-owned source strings incrementally, never store answers."""
    digest = hashlib.sha256(b"omni-standard-source-wave-v2")
    with policy.reserve_ram(524288, "Standard bounded source-wave identity") if policy is not None else nullcontext():
        for text in texts:
            if type(text) is not str: raise ValueError("Standard source identity needs its original text records")
            digest.update(len(text).to_bytes(8, "little"))
            for start in range(0, len(text), 65536): digest.update(text[start:start + 65536].encode("utf-8"))
    return digest.hexdigest()


def window_source_identity(brain, ids, cue):
    """Seal an already-owned literal token window and its actual neural cue."""
    runtime = standard_regional_for(brain.decoder)
    if runtime is None:
        from .standard_connected_learning import learning_binding
        connected = learning_binding(brain)
        if connected is not None: runtime = connected.runtimes[0]
    if runtime is None or type(ids) not in (tuple, list) or not ids:
        raise ValueError("Standard literal learning needs its exact token window")
    digest = hashlib.sha256(b"omni-standard-literal-window-v2")
    with brain.resource_policy.reserve_ram(524288, "Standard bounded literal learning source identity"):
        digest.update(len(ids).to_bytes(8, "little"))
        for value in ids:
            if type(value) is not int or not 0 <= value < 1 << 63:
                raise ValueError("Standard literal source contains an invalid token")
            digest.update(value.to_bytes(8, "little"))
        digest.update(runtime.source_digest(cue).encode("ascii"))
    return digest.hexdigest()


class StandardRegionalBackwardBinding:
    """Opaque forward-issued authority for one live same-source derivative."""
    def __init__(self, step, owner):
        step.require_compute_entry()
        if not step.owns_derivative_owner(owner) or step.controller is None or not step.controller.step_id:
            raise ValueError("Standard derivative callback has no active original projection wave")
        self.step, self.owner = step, owner
        self._seal = self._identity()

    def _identity(self):
        step = self.step
        return (step, self.owner, step._epoch, step._source, step._step,
            step._before, step.controller, None if step.controller is None else step.controller.step_id)

    def require(self, owner):
        step = self.step
        step._check()
        if (owner is not self.owner or self._identity() != self._seal or not step.owns_derivative_owner(owner)
                or step._admitting or step._closing or step.cleanup_pending or step.committed or step.finished_without_update):
            raise RuntimeError("Standard backward callback lost its exact original live source/wave")

    @contextmanager
    def activate(self, owner):
        step = self.step
        with step._callback_lock:
            self.require(owner)
            if _ACTIVE.get() not in (None, step) or _CALLBACK.get() is not None:
                raise RuntimeError("Standard backward callback cannot enter another active neural wave")
            sink = current_packed_derivative_sink()
            if sink is not None and sink is not step:
                raise RuntimeError("Standard backward callback cannot replace another derivative authority")
            active, callback = _ACTIVE.set(step), _CALLBACK.set(self)
            from .packed_collective_hooks import packed_row_owner
            try:
                with packed_derivative_sink(step), packed_row_owner(owner): yield
            finally:
                _CALLBACK.reset(callback); _ACTIVE.reset(active)


class _GuardedCursor:
    def __init__(self, cursor, access, controller):
        self._cursor, self._access, self._controller = cursor, access, controller
    def fetchone(self):
        with self._access.step._callback_lock:
            self._access.require("sql", self._controller)
            return self._cursor.fetchone()
    def __iter__(self): return self
    def __next__(self):
        value = self.fetchone()
        if value is None: raise StopIteration
        return value


class _GuardedConnection:
    """One existing SQLite journal, serialized under its issued wave owner."""
    def __init__(self, connection, access, controller):
        self._connection, self._access, self._controller = connection, access, controller
    def _call(self, action, method, *arguments):
        with self._access.step._callback_lock:
            self._access.require(action, self._controller)
            return getattr(self._connection, method)(*arguments)
    def execute(self, *arguments):
        return _GuardedCursor(self._call("sql", "execute", *arguments), self._access, self._controller)
    def executescript(self, script):
        return _GuardedCursor(self._call("sql", "executescript", script), self._access, self._controller)
    def commit(self): return self._call("sql", "commit")
    def close(self): return self._call("close", "close")


class StandardRegionalControllerAccess:
    """Private capability; no general shared-thread controller option exists."""
    def __init__(self, step):
        step._check()
        if (_ACTIVE.get() is not step or not step._admitting or _CALLBACK.get() is not None
                or threading.get_ident() != step._host_thread):
            raise RuntimeError("Standard controller access needs its exact initial host admission")
        self.step, self._controller = step, None
        self._seal = (step._epoch, step._source, step._step, step._raw_policy, step._decoder)

    def require(self, action, controller, owner=None):
        step = self.step
        if (self._controller is not controller or step.controller is not controller
                or step._controller_access is not self or self._seal !=
                    (step._epoch, step._source, step._step, step._raw_policy, step._decoder)):
            raise RuntimeError("Standard journal lost its exact original controller/wave")
        if action == "close":
            if not step._closing or threading.get_ident() != step._host_thread or step._closed:
                raise RuntimeError("Standard journal close has no original retirement authority")
            return
        step._check()
        if _ACTIVE.get() is not step or step._closing or step.cleanup_pending:
            raise RuntimeError("Standard journal access has no live original wave scope")
        callback = _CALLBACK.get()
        if callback is None:
            if threading.get_ident() != step._host_thread:
                raise RuntimeError("Standard journal worker has no issued forward callback")
        else:
            if type(callback) is not StandardRegionalBackwardBinding or callback.step is not step:
                raise RuntimeError("Standard journal worker has another callback authority")
            callback.require(callback.owner if owner is None else owner)
        if action in ("begin", "commit", "rollback", "finalize") and callback is not None:
            raise RuntimeError("a Standard derivative worker cannot publish or replace its logical wave")
        if action in ("stage", "stage-tile") and (step._admitting or step.committed or step.finished_without_update):
            raise RuntimeError("Standard journal cannot accept derivatives during resource admission")

    def open(self, controller, path):
        step = self.step
        if (self._controller is not None or step.controller is not controller or step._controller_access is not self
                or controller.owners != step.owners or controller.context.distributed
                or controller.context.device != torch.device(step.brain.device)
                or path != (":memory:" if step.path is None else str(step.path))):
            raise RuntimeError("Standard journal cannot bind another controller, source or backing")
        self._controller = controller
        self.require("initialize", controller)
        return _GuardedConnection(sqlite3.connect(path, check_same_thread=False), self, controller)


class StandardRegionalLearningStep:
    def __init__(self, brain, source_sha256, *, selected_participant=None):
        from .model import PackedAdaptiveBitLinear
        from .connected_execution_owner import current_standard_source, require_not_borrowed_standard_learner
        require_not_borrowed_standard_learner(brain)
        if current_standard_source(brain.decoder) is not None:
            raise ValueError("original borrowed Standard view cannot replace current Root learning authority")
        runtime = standard_regional_for(brain.decoder)
        self._connected = None
        if runtime is None:
            from .standard_connected_learning import learning_binding
            self._connected = learning_binding(brain, selection=selected_participant)
            if self._connected is not None: runtime = self._connected.runtimes[0]
        elif selected_participant is not None:
            raise ValueError("original connected participant credit cannot target a standalone regional learner")
        if (runtime is None or type(source_sha256) is not str or re.fullmatch("[a-f0-9]{64}", source_sha256) is None
                or runtime.working_pager is None or runtime.working_pager.resource_policy is not brain.resource_policy
                or type(brain.counters.get("training_steps", 0)) is not int or brain.counters.get("training_steps", 0) < 0):
            raise ValueError("Standard learning requires its actual same-brain source, pager and counter boundary")
        self.runtimes = (runtime,) if self._connected is None else self._connected.runtimes
        if any(owner.working_pager is None or owner.working_pager.resource_policy is not brain.resource_policy
                for owner in self.runtimes):
            raise ValueError("Standard logical root must use the same real pager/policy for every retained leaf")
        if any(owner._learning_wave is not None for owner in self.runtimes): raise RuntimeError("Standard regional learning already has an exact owner")
        self.brain, self.runtime, self.policy = brain, runtime, brain.resource_policy
        self.owners = {"decoder.standard_regional." + name: node for name, node in runtime.named_modules()
            if type(node) is PackedAdaptiveBitLinear}
        if self._connected is not None: self.owners = self._connected.owners()
        if not self.owners or len({id(value) for value in self.owners.values()}) != len(self.owners):
            raise ValueError("Standard local learning has an ambiguous native16 owner closure")
        self._names = {id(value): name for name, value in self.owners.items()}
        self.best_pick = bool(getattr(brain.config, "best_work_enabled", False))
        self.gradient_scale, self.committed, self.cleanup_pending = 1., False, False
        self._normalization_scale, self._replay_scale, self._replay_scope = 1., 1., None
        self.publication_owner, self.finished_without_update = None, False
        self.controller = self.ram = self.spill = self.path = self.file_identity = None
        self._descriptor = None
        self._controller_access = None
        self._admitting = self._writing = self._closing = self._closed = False
        self._source = source_sha256
        self._step = int(brain.counters.get("training_steps", 0))
        self._raw_policy = brain.resource_policy
        self._decoder = brain.decoder
        self._epoch, self._host_thread, self._callback_lock = object(), threading.get_ident(), threading.RLock()
        self._config, self._brain_id = brain.config, brain.brain_id
        self._modules = tuple((name, node) for name, node in runtime.named_modules())
        if self._connected is not None: self._modules = self._connected.modules()
        self._readonly = None
        self._disk_limit, self._ram_limit = 0, 0
        from .standard_regional_replay import bind_current_replay
        bind_current_replay(self)
        for owner in self.runtimes: owner._learning_wave = self

    def _check(self):
        from .model import PackedAdaptiveBitLinear
        expected_owners = ({"decoder.standard_regional." + name: node for name, node in self.runtime.named_modules()
            if type(node) is PackedAdaptiveBitLinear} if self._connected is None else self._connected.require(self.brain).owners())
        if (self._closed or self.brain.decoder is not self._decoder
                or self._connected is None and standard_regional_for(self._decoder) is not self.runtime
                or self.brain.resource_policy is not self._raw_policy or any(owner._learning_wave is not self for owner in self.runtimes)
                or self.brain.config is not self._config or self.brain.brain_id != self._brain_id
                or bool(getattr(self.brain.config, "best_work_enabled", False)) != self.best_pick
                or type(self.brain.counters.get("training_steps", 0)) is not int
                or self.brain.counters.get("training_steps", 0) != self._step
                or expected_owners != self.owners):
            raise RuntimeError("Standard logical learning lost its exact original owner closure")
        if self._replay_scope is not None: self._replay_scope.require_step(self)

    def require_compute_entry(self):
        self._check()
        if (_ACTIVE.get() is not self or _CALLBACK.get() is not None or threading.get_ident() != self._host_thread
                or self._admitting or self._closing or self.cleanup_pending or self.committed or self.finished_without_update):
            raise NeuralStateResourcePause("Standard retained learning resources must settle before another neural operation",
                {"paused": True, "recoverable": True, "sourcePreserved": True, "regionalLearningCleanupPending": self.cleanup_pending})

    def require_publication_entry(self, owner):
        self._check()
        if (not _actual_publication(owner) or self.publication_owner is not owner or owner.step is not self
                or _ACTIVE.get() is not self or _CALLBACK.get() is not None or threading.get_ident() != self._host_thread
                or self._admitting or self._closing or self.cleanup_pending or not self.committed):
            raise RuntimeError("Standard selector verification has no exact original publication scope")

    def require_derivative_entry(self, owner):
        self._check()
        callback = _CALLBACK.get()
        if (_ACTIVE.get() is not self or self._admitting or self._closing or self.cleanup_pending
                or self.committed or self.finished_without_update):
            raise RuntimeError("Standard derivative has no live original logical-wave scope")
        if callback is None:
            if threading.get_ident() != self._host_thread:
                raise RuntimeError("Standard derivative worker has no issued forward binding")
        elif type(callback) is not StandardRegionalBackwardBinding or callback.step is not self:
            raise RuntimeError("Standard derivative worker has another callback authority")
        else:
            callback.require(owner)

    def capture_backward_binding(self, owner):
        return StandardRegionalBackwardBinding(self, owner) if self.owns_derivative_owner(owner) else None

    def owns_derivative_owner(self, owner): return self._names.get(id(owner)) is not None

    def _deny_write(self, module):
        return any(node is module for _name, node in self._modules) and (not self._writing or self._admitting)

    def _source_bindings(self):
        """Existing views only: no residency move, page read or dense copy."""
        return (standard_runtime_source_bindings(self.runtime) if self._connected is None else self._connected.source_bindings())

    @contextmanager
    def _admission_source_fence(self):
        with (standard_runtime_source_fence(self.runtime) if self._connected is None else self._connected.source_fence()): yield

    def set_gradient_scale(self, value):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError("Standard logical derivative scale must be a finite source-window normalization")
        self._normalization_scale = float(value)
        self.gradient_scale = self._replay_scale * self._normalization_scale

    def _reserve(self, *, ram_bytes=0, disk_bytes=0):
        self._check()
        if type(ram_bytes) is not int or type(disk_bytes) is not int or min(ram_bytes, disk_bytes) < 0:
            raise ValueError("Standard derivative admission needs bounded byte requests")
        if ram_bytes > self._ram_limit or disk_bytes > self._disk_limit:
            raise NeuralStateResourcePause("Standard derivative tile exceeds its held logical-wave envelope",
                {"paused": True, "recoverable": True, "sourcePreserved": True})
        if self.path is not None:
            current = self.path.lstat()
            if stat.S_ISLNK(current.st_mode) or (current.st_dev, current.st_ino) != self.file_identity:
                raise RuntimeError("Standard derivative journal lost its exact admitted file")
            if current.st_size > self._disk_limit:
                raise NeuralStateResourcePause("Standard derivative journal reached its held disk allowance",
                    {"paused": True, "recoverable": True, "sourcePreserved": True})
            previous, self._admitting = self._admitting, True
            try:
                with self._admission_source_fence():
                    if callable(getattr(self.spill, "owns_path", None)) and not self.spill.owns_path(self.path):
                        raise RuntimeError("Standard derivative journal lost its selected-drive grant")
                    from .drive_pool import PlacedSpillLease
                    if type(self.spill) is PlacedSpillLease:
                        usage = self.spill.manager.disk_usage(self.spill.grant["path"])
                        reserve = max(self.policy.configured_disk_reserve, self.policy._adaptive_disk_reserve(int(usage.total)))
                        if int(usage.free) - disk_bytes < reserve:
                            raise NeuralStateResourcePause("Standard derivative write awaits its original selected drive reserve",
                                {"paused": True, "recoverable": True, "sourcePreserved": True,
                                 "diskFreeBytes": int(usage.free), "diskReserveBytes": reserve,
                                 "selectedDrivePool": self.spill.grant["pool_id"]})
                    else:
                        self.policy.require_disk(disk_bytes, "Standard held derivative journal next bounded write")
            finally: self._admitting = previous

    def prepare(self):
        with self._callback_lock:
            self._prepare_journal()

    def _prepare_journal(self):
        self._check()
        logical, packed, maximum, blocks, parallel = 0, 0, 0, 0, 0
        for owner in self.owners.values():
            logical += owner.in_features * owner.out_features + (owner.out_features if owner.has_bias else 0)
            packed += owner.out_features * ((owner.in_features + 3) // 4 + owner.in_features + 1) + 20
            maximum = max(maximum, 64 * owner.in_features * 32, owner.out_features * 32)
            blocks += (owner.out_features + 31) // 32 + int(owner.has_bias)
            # The stable contacts are actual records, not a full floating matrix.
            parallel += len(owner.parallel_connections)
        metadata = 1048576 + len(self.owners) * 32768
        journal = math.ceil((1048576 + 3 * (4 * logical + packed + blocks * 8192 + parallel * 2048)) / 65536) * 65536
        full_ram, bounded_ram = metadata + journal + maximum, metadata + maximum
        self._admitting = True
        try:
            try:
                with self._admission_source_fence():
                    self.ram = self.policy.reserve_ram(full_ram, "Standard exact logical derivative and RAM beforeimage journal")
                self._ram_limit, self._disk_limit, database = full_ram, journal, ":memory:"
            except NeuralStateResourcePause as ram_error:
                settings = getattr(getattr(self.policy, "device_resources", None), "settings", None)
                if settings is None: settings = getattr(self.brain.config, "device_resource_settings", None)
                if settings is not None and settings.get("allowStorageSpill") is not True: raise ram_error
                with self._admission_source_fence():
                    self.ram = self.policy.reserve_ram(bounded_ram, "Standard exact bounded derivative and SQLite memory journal window")
                self._ram_limit, self._disk_limit = bounded_ram, journal
                with self._admission_source_fence():
                    self.spill = self.policy.allocate_spill_file(journal, "Standard logical derivative/beforeimage journal", ".packed-rollback")
                    if self.spill is not None: self.path = Path(self.spill.path)
                placed = self.spill
                if placed is not None:
                    self._descriptor = placed.open()
                    current = os.fstat(self._descriptor)
                    self.file_identity = (current.st_dev, current.st_ino)
                else:
                    directory = Path(self.brain._live_paging_cache_directory)
                    directory.mkdir(parents=True, exist_ok=True)
                    with self._admission_source_fence():
                        self.spill = self.policy.reserve_spill(journal, "Standard exact derivative/beforeimage journal")
                    self._descriptor, name = tempfile.mkstemp(prefix="standard-learning-", suffix=".packed-rollback", dir=directory)
                    self.path = Path(name)
                    current = os.fstat(self._descriptor)
                    self.file_identity = (current.st_dev, current.st_ino)
                    with self._admission_source_fence(): self.spill.bind_path(self.path)
                os.close(self._descriptor); self._descriptor = None
                database = str(self.path)
            directory = Path(self.brain._live_paging_cache_directory) if self.path is None else self.path.parent
            context = SimpleNamespace(device=torch.device(self.brain.device), backend=None, distributed=False,
                is_rank_zero=True, world_size=1, rank=0)
            self._controller_access = StandardRegionalControllerAccess(self)
            self.controller = object.__new__(PackedCollectiveController)
            PackedCollectiveController.__init__(self.controller, self.owners, context, directory, self._apply,
                reserve=self._reserve, database_path=database, journal_mode="MEMORY", standard_access=self._controller_access)
            if self.spill is not None:
                current = self.path.stat()
                physical = current.st_blocks * 512 if hasattr(current, "st_blocks") else current.st_size
                with self._admission_source_fence():
                    self.spill.commit(path=self.path, promised_bytes=max(0, journal - physical), retain_open_backing=True)
            self._before = self.controller.identity()
            step = hashlib.sha256(json.dumps(["omni-standard-local-learning-v2", self.brain.brain_id,
                self._step, self._source, self._before], separators=(",", ":")).encode()).hexdigest()
            self.controller.begin(step)
        finally: self._admitting = False

    def stage(self, owner, *args):
        with self._callback_lock:
            self.require_derivative_entry(owner)
            if not self.owns_derivative_owner(owner): return None
            return self.controller.stage(owner, *args)

    def stage_tile(self, owner, *args):
        with self._callback_lock:
            self.require_derivative_entry(owner)
            if not self.owns_derivative_owner(owner): return None
            return self.controller.stage_tile(owner, *args)

    def _apply(self, *arguments):
        from .model import _apply_packed_gradient_rows
        previous, self._writing = self._writing, True
        try:
            values = list(arguments)
            values[3] = values[3] * self.gradient_scale
            return _apply_packed_gradient_rows(*values)
        finally: self._writing = previous

    def commit(self):
        with self._callback_lock:
            self.require_compute_entry()
            if self.controller.identity() != self._before:
                raise RuntimeError("Standard regional learned source changed before its combined update")
            self._writing = True
            try:
                self.controller.commit(retain_rollback=True)
                self.committed = True
            finally: self._writing = False

    def finish_without_update(self):
        with self._callback_lock:
            self.require_compute_entry()
            if any(self.controller.database.execute("SELECT 1 FROM " + name + " LIMIT 1").fetchone() is not None
                    for name in ("derivatives", "column_derivatives", "rollback", "column_rollback")):
                raise RuntimeError("Standard source retry cannot discard actual pending derivatives")
            self.controller.finalize()
            self.finished_without_update = True

    @contextmanager
    def retry_feedback_publication(self, owner):
        with self._callback_lock:
            if (not _actual_publication(owner) or self.publication_owner is not owner
                    or owner.step is not self or self._closed or _ACTIVE.get() is not None or _CALLBACK.get() is not None
                    or threading.get_ident() != self._host_thread):
                raise RuntimeError("Standard publication retry lost its exact original private owner")
            self._check()
            self.cleanup_pending = False
            token = _ACTIVE.set(self)
            try: yield
            finally:
                _ACTIVE.reset(token)
                self.cleanup_pending = self.publication_owner is not None and not self.publication_owner.settled

    def rollback(self):
        with self._callback_lock:
            if self.controller is None or not getattr(self.controller, "step_id", ""): return
            self._writing = True
            try:
                self.controller.rollback()
                self.committed = False
            finally: self._writing = False

    def close(self):
        with self._callback_lock:
            if self._closed: return
            if self.publication_owner is not None and not self.publication_owner.settled:
                raise RuntimeError("Standard feedback retains its beforeimages until the actual selector fate resolves")
            if self._connected is None:
                with self._admission_source_fence(): self._close_resources()
            else:
                # Connected close first deactivates its source bindings. That
                # correctly revokes compute, not the SAME step's already-held
                # journal/RAM cleanup. Use only its captured actual runtimes;
                # controller close still needs the exact private close phase.
                from contextlib import ExitStack
                with ExitStack() as sources:
                    for runtime in self.runtimes: sources.enter_context(standard_runtime_source_fence(runtime))
                    self._close_resources()

    def _close_resources(self):
        self._closing = True
        try:
            if self._descriptor is not None:
                os.close(self._descriptor); self._descriptor = None
            if self.path is not None and self.path.exists():
                current = self.path.lstat()
                if stat.S_ISLNK(current.st_mode) or (current.st_dev, current.st_ino) != self.file_identity:
                    raise RuntimeError("Standard derivative cleanup cannot close another file")
            if self.controller is not None:
                self.controller.close(); self.controller = None
            if self.spill is not None:
                if self.path is not None and self.path.exists():
                    current = self.path.lstat()
                    if stat.S_ISLNK(current.st_mode) or (current.st_dev, current.st_ino) != self.file_identity:
                        raise RuntimeError("Standard derivative cleanup cannot unlink another file")
                    self.path.unlink()
                self.spill.backing_closed(); self.spill = None
            if self.ram is not None: self.ram.release(); self.ram = None
            self._closed = True
            self.cleanup_pending = False
            for owner in self.runtimes:
                if owner._learning_wave is self: owner._learning_wave = None
        finally: self._closing = False


def retry_standard_learning_cleanup(brain):
    pending = brain.__dict__.get(_CLEANUP, [])
    while pending:
        pending[0].close(); pending.pop(0)
    brain.__dict__.pop(_CLEANUP, None)


@contextmanager
def standard_regional_media_learning_batch(brain, target, *, fingerprint, kind, window, step,
        _qualify_bulk_image=None, _private_cpu_target=None):
    runtime = standard_regional_for(brain.decoder)
    if runtime is None:
        from .standard_connected_learning import learning_binding
        connected = learning_binding(brain)
        if connected is not None: runtime = connected.runtimes[0]
    if (runtime is None or not isinstance(target, torch.Tensor) or type(fingerprint) is not str
            or not 0 < len(fingerprint) <= 4096 or "\0" in fingerprint or kind not in ("image", "audio", "video")
            or type(window) is not int or window < 1 or type(step) is not int or step < 0):
        raise ValueError("Standard media learning needs its actual target and source-window boundary")
    # Hold the original source before the first readback/admission callback,
    # through the existing modality loss. Nothing decodes or replaces media.
    with standard_source_read_fence((target,)):
        # Only an actual image receipt can use the measured frozen profile;
        # a forced literal/explicit proof path remains available internally.
        receipt = None
        if ((_qualify_bulk_image is None or _qualify_bulk_image is True) and kind == "image"
                and (target.device.type == "mps" or _qualify_bulk_image is None and target is _private_cpu_target)
                and type(runtime) is StandardRegionalRevisiting and not runtime._closed
                and getattr(runtime.source_digest, "__func__", None) is _MEDIA_SOURCE_DIGEST):
            reader = runtime._source_reader
            if (type(reader) is StandardRegionalTensorReader
                    and getattr(reader.digest, "__func__", None) is _MEDIA_READER_DIGEST):
                qualifier = True if _qualify_bulk_image is True else issue_automatic_image_receipt(
                    runtime, reader, target, _private_cpu_target=_private_cpu_target)
                if qualifier is not False: receipt = reader.digest(target, _qualify_bulk_image=qualifier)
        if receipt is None: receipt = runtime.source_digest(target)
        source = source_identity((fingerprint, kind, str(window), str(step), receipt),
            policy=brain.resource_policy)
        with standard_regional_learning_batch(brain, source_sha256=source) as owned:
            yield owned


@contextmanager
def standard_regional_learning_batch(brain, *, source_sha256, _selected_participant=None):
    runtime = standard_regional_for(brain.decoder)
    if runtime is None:
        from .standard_connected_learning import has_standard_learning_owners
        if not has_standard_learning_owners(brain.decoder):
            yield None
            return
    retry_standard_learning_cleanup(brain)
    outer = current_packed_derivative_sink()
    if outer is not None:
        from .model import PackedAdaptiveBitLinear
        from .standard_connected_learning import learning_binding
        connected = learning_binding(brain, selection=_selected_participant) if runtime is None else None
        owners = (runtime.modules() if connected is None else connected.owners().values())
        if type(outer) is not PackedCollectiveController or any(id(node) not in outer.names
                for node in owners if type(node) is PackedAdaptiveBitLinear):
            raise RuntimeError("Standard learning cannot nest in an opaque or incomplete derivative owner")
        if not outer.step_id:
            raise RuntimeError("Standard learning cannot use a collective outside its exact active logical step")
        # Keep the existing whole-model derivative authority and normalization.
        # The typed same-owner computation scope supplies only the existing
        # Best Pick mode; it never creates or commits a nested learner journal.
        scope = StandardRegionalLearningStep(brain, source_sha256, selected_participant=_selected_participant)
        token = _ACTIVE.set(scope)
        try:
            yield None
        finally:
            _ACTIVE.reset(token)
            scope.close()
        return
    step = StandardRegionalLearningStep(brain, source_sha256, selected_participant=_selected_participant)
    token = _ACTIVE.set(step)
    operation = None
    try:
        with native_parameter_read_only(owner_predicate=step._deny_write), packed_derivative_sink(step):
            step.prepare()
            try:
                yield step
                if not step.committed and not step.finished_without_update: step.commit()
            except BaseException:
                if not step.committed: step.rollback()
                raise
    except BaseException as error:
        operation = error
        raise
    finally:
        _ACTIVE.reset(token)
        if step.publication_owner is not None and not step.publication_owner.settled:
            step.cleanup_pending = True
            pending = brain.__dict__.setdefault(_CLEANUP, [])
            if step.publication_owner not in pending: pending.append(step.publication_owner)
        else:
            try: step.close()
            except BaseException as cleanup_error:
                step.cleanup_pending = True
                pending = brain.__dict__.setdefault(_CLEANUP, [])
                if step not in pending: pending.append(step)
                if not step.committed:
                    cleanup_error.operation_error = operation
                    cleanup_error.retirement_owner = step
                    raise
                # Neural commit is complete. Retain its exact cleanup owner and
                # report that fact; do not replay finished source to retire RAM.


__all__ = ["StandardRegionalLearningStep", "standard_regional_learning_batch", "source_identity", "window_source_identity",
    "standard_regional_media_learning_batch", "retry_standard_learning_cleanup"]
