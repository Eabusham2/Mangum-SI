"""The SAME Basic host's non-neural beforeimage and SQLite recovery.

An actual parent owns this participant before its first quota callback. A
snapshot binds that SAME participant, never a later, rebased host image.
Learned trits, native RNG and module state belong to their existing owners.
Operational EventLog databases are deliberately outside this rollback.

An admission callback that changes raw host data before capture is quarantined
as recovery-required. It is not called a rollback, an accepted source or a
reason to silently take a fresh baseline.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import fields as dataclass_fields
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import threading
import uuid
import weakref

import torch

from .activity_clock import ActivityClock
from .conversation_ledger import NeuralConversationLedger
from .config import OmniConfig
from .memory_lifecycle import OrganicMemoryLifecycle
from .offload import (DurableReplayBuffer, PagedWorkingMemory, ResourcePolicy,
    NeuralStateResourcePause, _PolicyResourceLease)
from .recent_token_activity import RecentTokenActivity
from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError, _Fence, _tensor_binding
from .basic_substrate import _Admission
from .shared_resource_ledger import SharedAllocationLease


_KEY = object()
_HOSTS, _CUSTODY = weakref.WeakSet(), set()
_ORIGINS, _BY_BRAIN = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_CALLBACKS = weakref.WeakKeyDictionary()
_FIELD, _SQL_FIELD = "_basic_host_phase", "_basic_host_sql_boundary"
_SQL_GUARDS = weakref.WeakKeyDictionary()
_ACTIVITY_LEASES = weakref.WeakKeyDictionary()
_UNSTARTED_RETIREMENTS = weakref.WeakKeyDictionary()
_NAMESPACE_FRAMES = weakref.WeakKeyDictionary()
_NAMESPACE_HOSTS = weakref.WeakKeyDictionary()
_NAMESPACE_ORIGINS = weakref.WeakKeyDictionary()
_NAMESPACE_ISSUED, _NAMESPACE_CUSTODY = weakref.WeakSet(), set()
_NAMESPACE_REFERENCES_WITHDRAWN = weakref.WeakSet()
_SQL_NAMESPACES = weakref.WeakKeyDictionary()
_RESTORED_ACTIVITY_RECEIPTS = weakref.WeakKeyDictionary()
_SLOW_HOST_IMAGES, _SLOW_HOST_CLOSED = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_SLOW_HOST_ORIGINS, _SLOW_HOST_DATA = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_SLOW_HOST_ADMISSIONS = weakref.WeakKeyDictionary()
_SLOW_HOST_CUSTODY = set()
_SLOW_HOST_CAPTURED = weakref.WeakSet()
_SLOW_COUNTERS = ("training_steps", "metaplastic_updates", "action_retention_checks",
    "action_retention_replays", "action_retention_failures")
_RAM, _SPILL = ResourcePolicy.reserve_ram, ResourcePolicy.reserve_spill
# Relevant closed source fields from the existing complete-host schema.
# Ultra identity/refinement/RNG fields do not belong to a plain Basic host.
_FIELDS = ("created_at", "updated_at", "training_sources", "ingestion_checkpoints",
    "ingestion_joint_generation", "distributed_training_seal", "completed_ingestions", "completed_chat_turns",
    "accepted_chat_inputs", "app_observation_frontier", "sparse_transfer_head", "completed_chat_slow_learning",
    "pending_chat_slow_learning", "current_context", "recent_token_context", "fresh_attention_boundary", "unlearningSourceFence",
    "counters", "modality_training", "installed_modality_packs", "supplementary_capability_receipts",
    "ground_up_training_manifest", "geometry_holdout_registration", "nap_development_registration", "nap_state", "novelty_streak", "growth_pause",
    "resource_pause", "last_activity_decay", "last_idle_cycle_at", "last_idle_visible_action_at",
    "_whole_brain_catalog_lineage", "_fresh_attention_paged_clear_pending", "mutable_state_manifest",
    "_completed_idle_speech", "_completed_idle_handoffs", "_basic_query_memory", "_basic_ttt_memory",
    "_basic_shared_ttt", "messages", "traces", "connected_runtime_adoption",
    "connected_pending_ingestions", "connected_executions")
_CACHES = ("_starter_action_language_cache", "_starter_action_internal_cache", "_starter_action_target_cache")
_MAX = (1 << 53) - 1


class BasicHostRecoveryRequired(BasicOwnerCleanupPending):
    def __init__(self, owner, cause):
        super().__init__(owner, cause)
        self.recovery_owner, self.operation_error = owner, cause


def _clone(value, depth=0):
    if depth > 128: raise ValueError("Basic host metadata exceeds its closed nesting depth")
    if value is None or type(value) in (str, bool, int): return value
    if type(value) is float:
        if not math.isfinite(value): raise ValueError("Basic host metadata is nonfinite")
        return value
    if type(value) is dict:
        if any(type(key) is not str for key in value): raise TypeError("Basic host metadata keys must be text")
        return {key: _clone(item, depth + 1) for key, item in value.items()}
    if type(value) is list: return [_clone(item, depth + 1) for item in value]
    if type(value) is tuple: return tuple(_clone(item, depth + 1) for item in value)
    raise TypeError("Basic host beforeimage contains an undeclared metadata type")


def _json_parts(value):
    return json.JSONEncoder(ensure_ascii=False, allow_nan=False, sort_keys=True,
        separators=(",", ":")).iterencode(value)


def _validate_metadata(value, depth=0):
    if depth > 128: raise ValueError("Basic host metadata nesting is too deep")
    if value is None or type(value) in (str, bool, int): return
    if type(value) is float and math.isfinite(value): return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str: raise TypeError("Basic host metadata keys must be text")
            _validate_metadata(item, depth + 1)
        return
    if type(value) in (tuple, list):
        for item in value: _validate_metadata(item, depth + 1)
        return
    raise TypeError("Basic host metadata requires its explicit closed JSON adapter")


def _metadata_sha(value):
    _validate_metadata(value)
    digest = hashlib.sha256()
    for part in _json_parts(value): digest.update(part.encode("utf-8"))
    return digest.digest()


def _metadata_bytes(value):
    _validate_metadata(value)
    return sum(len(part.encode("utf-8")) for part in _json_parts(value))


def _tensor_sha(value):
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or not value.is_contiguous()
            or value.layout != torch.strided):
        raise TypeError("Basic host activity beforeimages require actual contiguous CPU activity")
    alias = value.detach().reshape(-1).view(torch.uint8)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii")); digest.update(str(tuple(value.shape)).encode("ascii"))
    for start in range(0, alias.numel(), 65536): digest.update(alias[start:start + 65536].numpy().tobytes())
    return digest.digest()


def _regular_file(path):
    path = Path(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or path.is_symlink(): raise ValueError("Basic host SQL needs an existing regular file")
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    digest = hashlib.sha256()
    try:
        if identity(os.fstat(descriptor)) != identity(before): raise BasicSourceIntegrityError("host SQL source changed before open")
        while True:
            block = os.read(descriptor, 65536)
            if not block: break
            digest.update(block)
        if identity(os.fstat(descriptor)) != identity(before) or identity(path.lstat()) != identity(before):
            raise BasicSourceIntegrityError("host SQL source changed during bounded hashing")
    finally: os.close(descriptor)
    return identity(before), digest.digest()


def _database_files(path):
    return tuple((suffix, _regular_file(Path(str(path) + suffix))) for suffix in ("", "-wal", "-journal")
        if Path(str(path) + suffix).exists())


def _connect(path, readonly=False):
    path = Path(path)
    result = (sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0., isolation_level=None)
        if readonly else sqlite3.connect(str(path), timeout=0., isolation_level=None))
    if readonly: result.execute("PRAGMA query_only=ON")
    result.execute("PRAGMA cache_size=-256"); result.execute("PRAGMA mmap_size=0"); result.execute("PRAGMA busy_timeout=0")
    return result


def require_basic_host_phase(value, domain=None):
    original = _ORIGINS.get(value) if type(value) is BasicHostPhase else None
    if type(value) is not BasicHostPhase or value not in _HOSTS or original is None:
        raise TypeError("Basic host beforeimage has no actual private parent/snapshot issuer")
    actual, brain, parent, thread, policy, stores, clock, lifecycle, recent, config = original
    if (value.domain is not actual or domain is not None and domain is not actual or value.brain is not brain
            or value.parent is not parent or threading.get_ident() != thread or value.policy is not policy
            or value.sql is not stores or value.clock is not clock or value.lifecycle is not lifecycle
            or value.recent is not recent or value.config is not config):
        raise BasicSourceIntegrityError("Basic host lost its original actual host/domain/owner closure")
    if _BY_BRAIN.get(brain) is not value:
        snapshot = value.snapshot
        if not value.closed or not _known_cleanup(value, snapshot):
            raise BasicSourceIntegrityError("Basic host lost its actual live/known-fate cleanup receiver")
    return value


def _known_cleanup(host, snapshot):
    from .basic_batch_snapshot import _SNAPSHOTS, _RETIREMENTS
    if snapshot is None:
        from .basic_outer_fate import _OWNERS, _BY_DOMAIN, _sha
        receipt = _UNSTARTED_RETIREMENTS.get(host)
        if receipt is None: return False
        parent, before_sha, thread = receipt
        path = parent.engine_path / "brain.json"
        return (parent in _OWNERS and host.parent is parent and parent._host is host and parent.snapshot is None
            and not parent._closed and not parent._unknown and parent._fate is None and parent._before_sha == before_sha
            and _BY_DOMAIN.get(host.domain) is parent and parent.domain is host.domain
            and thread == threading.get_ident() and (_sha(path) if path.is_file() else None) == before_sha)
    if (snapshot not in _SNAPSHOTS or snapshot is not host.snapshot or snapshot._host is not host
            or snapshot.domain is not host.domain or snapshot.source_token is not host.source_token
            or snapshot.outer_owner is not host.parent or snapshot._fate not in ("accepted", "aborted")):
        return False
    if snapshot.phase == "closing" and not snapshot._closed: return True
    receipt = snapshot._retirement
    return (snapshot.phase == "closed" and snapshot._closed and receipt in _RETIREMENTS
        and receipt.source is snapshot and receipt.token is snapshot.source_token)


def prepare_basic_host_parent(parent):
    from .basic_outer_fate import BasicOuterOwner, _OWNERS, _BY_BRAIN as parents, _BY_DOMAIN
    if (type(parent) is not BasicOuterOwner or parent not in _OWNERS or parents.get(parent.brain) is not parent
            or _BY_DOMAIN.get(parent.domain) is not parent or parent.snapshot is not None or parent._closed
            or parent.thread != threading.get_ident()):
        raise TypeError("Basic host source needs its actual already-retained original parent")
    if getattr(parent, "_host", None) is not None: return require_basic_host_phase(parent._host, parent.domain)
    value = BasicHostPhase(_KEY, parent.domain, parent.brain, parent=parent)
    parent._host = value  # Before this participant's FIRST quota callback.
    value.capture()
    return value


def prepare_basic_host_phase(snapshot):
    from .basic_batch_snapshot import require_basic_batch_snapshot
    from .basic_native_factory import _COMPONENT_ORIGINS, basic_brain_binding
    require_basic_batch_snapshot(snapshot, snapshot.domain)
    if _COMPONENT_ORIGINS.get(snapshot.domain, (None,))[0] != "brain-v1": return None
    if snapshot.outer_owner is not None:
        value = require_basic_host_phase(snapshot.outer_owner._host, snapshot.domain)
    else:
        return prepare_basic_host_namespace_phase(snapshot)
    if value.snapshot not in (None, snapshot): raise RuntimeError("Basic host cannot bind a later different snapshot")
    value.snapshot, value.source_token = snapshot, snapshot.source_token
    snapshot._host = value
    return value


def basic_host_projection_entry(owner):
    """Only new native Sources, never ordinary cleanup or metadata reads."""
    from .basic_native_factory import _OWNER_DOMAINS, _COMPONENT_ORIGINS, basic_brain_binding, require_basic_host_ready
    domain = _OWNER_DOMAINS.get(owner)
    if domain is None or _COMPONENT_ORIGINS.get(domain, (None,))[0] != "brain-v1": return
    require_basic_host_ready(domain)
    brain, _plan = basic_brain_binding(domain)
    host = _BY_BRAIN.get(brain) or _CALLBACKS.get(brain)
    if host is not None:
        require_basic_host_phase(host, domain)
        if host._guard_depth or host._busy or host._closing or host.phase == "capturing":
            raise RuntimeError("Basic host callback cannot start another native Source")
    frame = _NAMESPACE_FRAMES.get(domain._namespace)
    if frame is not None:
        frame.require_identity()
        if frame._callback_busy or frame._closing:
            raise RuntimeError("Basic namespace host cleanup cannot start another native Source")


def basic_host_sql_connection(owner):
    value = _SQL_GUARDS.get(owner)
    require_basic_host_phase(value)
    if (owner.__dict__.get(_SQL_FIELD) is not value or not value._guard_depth
            or not any(actual is owner for _kind, actual in value.sql)):
        raise TypeError("Basic SQL read protection needs its actual current host boundary")
    return _connect(owner.path, readonly=True)


class _Spill:
    """Retain unknown admission fate; never manufacture a release token."""
    def __init__(self, host, amount, purpose):
        self.host, self.amount, self.purpose, self.lease = host, amount, purpose, None
        self.pending, self.error = True, None
    def acquire(self):
        try:
            result = self.host.policy.reserve_spill(self.amount, self.purpose)
            if (type(result) is not _PolicyResourceLease or type(result._lease) is not SharedAllocationLease
                    or result._lease.ledger is not self.host.policy.shared_ledger or result._lease.kind != "spill"):
                raise TypeError("Basic host spill returned a foreign actual grant")
            self.lease, self.pending = result, False
        except BaseException as error:
            self.error = error
            trace = error.__traceback__
            while trace is not None:
                frame, values = trace.tb_frame, trace.tb_frame.f_locals
                if frame.f_code is _SPILL.__code__ and values.get("self") is self.host.policy:
                    raw = values.get("lease")
                    if type(raw) is SharedAllocationLease and raw.ledger is self.host.policy.shared_ledger and raw.kind == "spill":
                        self.lease, self.pending = raw, False
                    elif type(error) is NeuralStateResourcePause and "ledger" not in values and "lease" not in values:
                        self.pending = False  # Actual require_disk refused BEFORE a ledger effect.
                trace = trace.tb_next
            raise
        return self
    def close(self):
        if self.pending: raise BasicHostRecoveryRequired(self.host, self.error or RuntimeError("host spill return fate is unknown"))
        if self.lease is not None: self.lease.release(); self.lease = None


class _SqlBefore:
    def __init__(self, host, kind, owner, ordinal):
        self.host, self.kind, self.owner = host, kind, owner
        self.path = host.directory / (str(ordinal) + "-" + kind + ".sqlite3")
        self.reader, self.writer, self.backup, self.lease, self.seal = None, None, None, None, None
        self.journals, self.restored = [], False
        self.public_connection = owner.connection if kind == "conversation" else None
    def open_original(self):
        self.reader = _connect(self.owner.path, readonly=True)
        self.reader.execute("BEGIN"); self.reader.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
    def capture(self):
        page_size = int(self.reader.execute("PRAGMA page_size").fetchone()[0])
        pages = int(self.reader.execute("PRAGMA page_count").fetchone()[0])
        if not 512 <= page_size <= 65536 or not 1 <= pages <= _MAX // page_size:
            raise ValueError("Basic host SQL beforeimage has invalid finite geometry")
        self.lease = _Spill(self.host, page_size * pages + 65536, "Basic actual host SQL beforeimage")
        with self.host.callback(): self.lease.acquire()
        self.lease.lease.bind_path(self.path)
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        os.close(descriptor)
        destination = _connect(self.path)
        try:
            self.reader.backup(destination, pages=16)
            if destination.execute("PRAGMA quick_check").fetchone()[0] != "ok": raise ValueError("Basic host SQL copy is corrupt")
        finally: destination.close()
        self.lease.lease.commit(path=self.path); self.seal = _regular_file(self.path)
        self.reader.close(); self.reader = None
        self.backup, self.writer = _connect(self.path, readonly=True), _connect(self.owner.path)
        for suffix, amount in (("-journal", page_size * pages + 262144), ("-wal", page_size * pages + 262144), ("-shm", 65536)):
            lease = _Spill(self.host, amount, "Basic prepaid host SQL restoration journal")
            self.journals.append(lease)
            with self.host.callback(): lease.acquire()
            lease.lease.bind_path(Path(str(self.owner.path) + suffix))
    def restore(self):
        if self.restored: return
        self._restore()
        self.restored = True
    def restore_namespace(self, frame):
        if (_SQL_NAMESPACES.get(self) is not frame or frame not in _NAMESPACE_ISSUED
                or frame.phase != "restoring" or not frame._restoring):
            raise TypeError("Basic SQL namespace restoration has no actual first-image issuer")
        frame.require_identity()
        self._restore()
    def _restore(self):
        if self.seal is None or _regular_file(self.path) != self.seal:
            raise BasicSourceIntegrityError("Basic host SQL recovery lost its exact immutable source")
        if self.kind == "conversation" and self.owner.connection is not self.public_connection:
            raise BasicSourceIntegrityError("Basic host recovery cannot replace another live conversation connection")
        if self.writer.in_transaction: self.writer.execute("ROLLBACK")
        self.backup.backup(self.writer, pages=16)
        if self.writer.execute("PRAGMA quick_check").fetchone()[0] != "ok" or _regular_file(self.path) != self.seal:
            raise BasicSourceIntegrityError("Basic host SQL restore did not retain its original valid source")
    def _callback(self):
        frame = _SQL_NAMESPACES.get(self)
        return self.host.callback() if frame is None else frame.callback()
    def close(self, *, discard):
        frame = _SQL_NAMESPACES.get(self)
        with nullcontext() if frame is None else frame.sql_connections_closing(self):
            for name in ("reader", "backup", "writer"):
                connection = getattr(self, name)
                if connection is not None: connection.close(); setattr(self, name, None)
        while self.journals:
            with self._callback(): self.journals[-1].close()
            self.journals.pop()
        if discard and self.seal is not None and self.path.exists():
            if _regular_file(self.path) != self.seal: raise BasicSourceIntegrityError("Basic private SQL cleanup source changed")
            self.path.unlink()
        if self.lease is not None:
            with self._callback(): self.lease.close()
            self.lease = None


class BasicHostPhase:
    def __init__(self, key, domain, brain, *, parent):
        if key is not _KEY: raise TypeError("Basic host phases have no caller/JSON constructor")
        from .basic_native_factory import basic_brain_binding
        actual, _plan = basic_brain_binding(domain)
        if actual is not brain or brain.resource_policy is not domain.policy or _BY_BRAIN.get(brain) is not None:
            raise TypeError("Basic host capture needs its actual same-domain application host")
        self.domain, self.brain, self.parent, self.policy = domain, brain, parent, domain.policy
        self.thread, self.snapshot, self.source_token = threading.get_ident(), None, None
        self.clock, self.lifecycle, self.recent, self.config = brain.activity_clock, brain.memory_lifecycle, brain.recent_token_activity, brain.config
        if type(self.clock) is not ActivityClock or type(self.lifecycle) is not OrganicMemoryLifecycle or type(self.recent) is not RecentTokenActivity:
            raise TypeError("Basic host activity owners differ from the actual closed host schema")
        self.sql = (("replay", brain.replay), ("working", brain.paged_working_memory), ("conversation", brain.conversation))
        for (kind, owner), expected in zip(self.sql, (DurableReplayBuffer, PagedWorkingMemory, NeuralConversationLedger)):
            if type(owner) is not expected or owner.path.is_symlink() or not owner.path.is_file() or Path(brain.engine_path).resolve() not in owner.path.resolve().parents:
                raise TypeError("Basic host histories require their actual existing private engine stores")
            if kind != "conversation" and owner.policy is not self.policy: raise TypeError("Basic host SQL belongs to another policy")
        if brain.conversation.connection.in_transaction: raise RuntimeError("Basic host conversation has an unfinished transaction")
        self.phase, self.closed, self.restored, self.quarantined = "capturing", False, False, False
        self._guard_depth, self._busy, self._closing = 0, False, False
        self._ram, self._fence, self._query_only, self._sql_index = None, None, None, 0
        self.before_fields = self.before_tensors = self.before_lifecycle = self.before_recent = self.before_config = None
        self.before_clock = self.before_baseline = None
        self._transferred, self._restore_actor, self._cleanup_signature = False, None, None
        self._displaced_activity = None
        self._captured, self._before_seal = False, None
        self.sql_before, self.directory = [], None
        _HOSTS.add(self); _CUSTODY.add(self); _BY_BRAIN[brain] = self
        _ORIGINS[self] = domain, brain, parent, self.thread, self.policy, self.sql, self.clock, self.lifecycle, self.recent, self.config
        brain.__dict__[_FIELD] = self
        self._source_signature = None
        if parent is not None: parent._host = self
        self._source_signature = self._signature()

    def _field_values(self):
        values = {name: self.brain.__dict__[name] for name in _FIELDS
            if name != "nap_state" and name in self.brain.__dict__}
        if self.brain.decoder.__dict__.get("_nap_memory_present", False):
            from .nap_state import capture_nap_state
            state = capture_nap_state(self.brain)
            if state is None:
                raise BasicSourceIntegrityError("Basic Nap marker lost its actual receiving-memory controls")
            values["nap_state"] = state
        return values
    def _activity_owners(self):
        # Recent dialogue is legitimately replaced by clear/restore. Original
        # actors above remain the OLD targets, not the current live signature.
        brain = self.brain
        owners = brain.activity_clock, brain.memory_lifecycle, brain.recent_token_activity, brain.config
        if any(type(value) is not expected for value, expected in zip(owners,
                (ActivityClock, OrganicMemoryLifecycle, RecentTokenActivity, OmniConfig))):
            raise BasicSourceIntegrityError("Basic live host activity has an undeclared current owner")
        return owners
    def _lifecycle_values(self, lifecycle=None):
        if lifecycle is None: lifecycle = self._activity_owners()[1]
        return {item.name: getattr(lifecycle, item.name) for item in dataclass_fields(lifecycle)
            if item.init and item.name != "afterimage_vectors"}
    def _tensors(self):
        return (self.brain.liquid_state, *self.brain.working_memory, *self._activity_owners()[1].afterimage_vectors,
            *(getattr(self.brain, name) for name in _CACHES if getattr(self.brain, name, None) is not None))
    def _signature(self, *, identities=True):
        clock, lifecycle, recent, config = self._activity_owners()
        recent._validate_alignment(self.brain.recent_token_context)
        metadata = [self._field_values(), self.brain.workspace_items, self._lifecycle_values(lifecycle), recent.spans,
            config.__dict__, self.brain.paged_working_memory._activity_baseline]
        tensors = tuple((_tensor_binding(value) if identities else (str(value.dtype), tuple(value.shape)), _tensor_sha(value)) for value in self._tensors())
        clock = clock._elapsed, clock._paused, clock._anchor, clock._clock
        current_sql = self.brain.replay, self.brain.paged_working_memory, self.brain.conversation
        if any(current is not owner for current, (_kind, owner) in zip(current_sql, self.sql)):
            raise BasicSourceIntegrityError("Basic host changed an actual live history owner")
        sql = tuple((kind, id(owner), str(owner.path), id(owner.connection) if kind == "conversation" else None,
            _database_files(owner.path)) for kind, owner in self.sql)
        return ((tuple(id(value) for value in (lifecycle, recent, config, self.brain.activity_clock)) if identities else None,
            _metadata_sha(metadata)), tensors, clock, sql)
    def require(self, *, verify_bytes=False):
        require_basic_host_phase(self, self.domain)
        if self.closed: return self.require_cleanup_current(verify_bytes=verify_bytes)
        if self.quarantined: raise BasicHostRecoveryRequired(self, self._quarantine_cause)
        if self.brain.__dict__.get(_FIELD) is not self:
            raise BasicSourceIntegrityError("Basic host lost its actual operation/worker guard")
        if verify_bytes and self.phase == "capturing":
            if self._source_signature is None:
                if self._ram is not None or self.sql_before or self.directory is not None:
                    self._quarantine(BasicSourceIntegrityError("Basic host has effects without an original source header"))
                # The actual parent may retire an initial header rejection;
                # this is structural cleanup, not a readable source image.
            elif self._signature() != self._source_signature:
                self._quarantine(BasicSourceIntegrityError("Basic host changed before its admitted beforeimage was captured"))
        if verify_bytes and self._captured and not self.restored and self.phase != "closing": self._require_beforeimage()
        return self
    def _quarantine(self, cause):
        self.quarantined, self._quarantine_cause = True, cause
        from .basic_native_factory import retain_basic_host_recovery
        retain_basic_host_recovery(self.domain, self, cause)
        raise BasicHostRecoveryRequired(self, cause) from cause
    def _install_guards(self):
        for kind, owner in self.sql:
            if kind != "conversation":
                if owner.__dict__.get(_SQL_FIELD) not in (None, self): raise RuntimeError("another Basic SQL boundary is active")
                _SQL_GUARDS[owner] = self; owner.__dict__[_SQL_FIELD] = self
        connection = self.brain.conversation.connection
        if self._query_only is None:
            self._query_only = int(connection.execute("PRAGMA query_only").fetchone()[0])
            connection.execute("PRAGMA query_only=ON")
    def _remove_guards(self):
        for kind, owner in self.sql:
            if kind != "conversation" and owner.__dict__.get(_SQL_FIELD) is self:
                owner.__dict__.pop(_SQL_FIELD); _SQL_GUARDS.pop(owner, None)
        if self._query_only is not None:
            self.brain.conversation.connection.execute("PRAGMA query_only=" + str(self._query_only)); self._query_only = None
    @contextmanager
    def callback(self):
        self.require()
        if self._busy or _CALLBACKS.get(self.brain) not in (None, self):
            raise RuntimeError("Basic host admission/settlement cannot reenter")
        self._busy = True; self._guard_depth += 1
        _CALLBACKS[self.brain] = self
        fence = None
        try:
            self._install_guards()
            signature = self._signature()
            before = () if self.before_tensors is None else (self.before_tensors[0], *self.before_tensors[1],
                *self.before_tensors[2], *(value for value in self.before_tensors[3].values() if value is not None))
            fence = _Fence((*self._tensors(), *before)); fence.enter()
            try: yield
            except BaseException as cause:
                try: changed = self._signature() != signature
                except BaseException: changed = True
                if changed: self._quarantine(cause)
                raise
            try: changed = self._signature() != signature
            except BaseException as cause: self._quarantine(cause)
            if changed: self._quarantine(BasicSourceIntegrityError("Basic host changed inside an original quota/cleanup callback"))
        finally:
            if fence is not None: fence.close()
            self._guard_depth -= 1; self._busy = False
            if _CALLBACKS.get(self.brain) is self: _CALLBACKS.pop(self.brain)
            if not self.quarantined: self._remove_guards()
    def capture(self):
        self.require(verify_bytes=True)
        if self.before_fields is not None: raise RuntimeError("Basic host beforeimage cannot be recaptured/rebased")
        metadata = [self._field_values(), self.brain.workspace_items, self._lifecycle_values(), self.recent.spans,
            self.config.__dict__, self.brain.paged_working_memory._activity_baseline]
        amount = 5 * _metadata_bytes(metadata) + 2 * sum(value.numel() * value.element_size() for value in self._tensors()) + 4 * 1024 * 1024
        self._ram = _Admission(self.policy)
        try:
            with self.callback(): self._ram.reserve(amount, "Basic actual host metadata/activity beforeimage")
            self.require(verify_bytes=True)
            self.before_fields = _clone(self._field_values())
            self.absent = frozenset(name for name in _FIELDS if name not in self.before_fields)
            self.before_tensors = (self.brain.liquid_state.clone(), [value.clone() for value in self.brain.working_memory],
                [value.clone() for value in self.lifecycle.afterimage_vectors],
                {name: None if getattr(self.brain, name, None) is None else getattr(self.brain, name).clone() for name in _CACHES})
            self.before_workspace, self.before_lifecycle = _clone(self.brain.workspace_items), _clone(self._lifecycle_values())
            self.before_recent, self.before_config = _clone(self.recent.spans), _clone(self.config.__dict__)
            self.before_clock = self.clock._elapsed, self.clock._paused, self.clock._anchor, self.clock._clock
            self.before_baseline = _clone(self.brain.paged_working_memory._activity_baseline)
            self._before_seal = self._beforeimage_seal()
            expected = (self._source_signature[0][1], tuple(item[1] for item in self._source_signature[1]), self._source_signature[2])
            if self._before_seal != expected:
                self._quarantine(BasicSourceIntegrityError("Basic host CPU copy differs from its actual original source bytes"))
            self.require(verify_bytes=True)
            parent = Path(self.brain._live_paging_cache_directory).resolve()
            self.directory = parent / ("basic-host-" + uuid.uuid4().hex)
            self.directory.mkdir(mode=0o700)
            for index, (kind, owner) in enumerate(self.sql):
                backup = _SqlBefore(self, kind, owner, index); self.sql_before.append(backup); backup.open_original()
            # Only our own SQLite reader setup may normalize WAL sidecars here;
            # no admission/user callback occurs before this new physical seal.
            previous = self._source_signature
            current = self._signature()
            if current[:3] != previous[:3]: self._quarantine(BasicSourceIntegrityError("Basic host metadata changed during actual SQL reader setup"))
            self._source_signature = current
            for backup in self.sql_before: backup.capture()
            self.require(verify_bytes=True)
            self.phase, self._captured = "active", True
        except BasicHostRecoveryRequired: raise
        except BaseException as cause:
            if self._signature() != self._source_signature: self._quarantine(cause)
            raise

    def _beforeimage_seal(self):
        if self.before_tensors is None: return None
        values = (self.before_tensors[0], *self.before_tensors[1], *self.before_tensors[2],
            *(value for value in self.before_tensors[3].values() if value is not None))
        return (_metadata_sha([self.before_fields, self.before_workspace, self.before_lifecycle,
            self.before_recent, self.before_config, self.before_baseline]), tuple(_tensor_sha(value) for value in values),
            self.before_clock)

    def _require_beforeimage(self):
        if self._before_seal is None or self._beforeimage_seal() != self._before_seal:
            self._quarantine(BasicSourceIntegrityError("Basic host immutable beforeimage changed"))

    def _publish_image(self, image, *, preserved_fields=()):
        """Same host publication; the two actual restoration issuers call it."""
        target = self.brain.__dict__
        for name in image.absent:
            if name not in preserved_fields: target.pop(name, None)
        for name, value in image.before_fields.items():
            if name not in preserved_fields and name != "nap_state": target[name] = value
        if "nap_state" not in preserved_fields:
            nap_before = image.before_fields.get("nap_state")
            if nap_before is not None or self.brain.decoder.__dict__.get("_nap_memory_present", False):
                from .nap_state import restore_nap_state
                restored_nap = restore_nap_state(self.brain, nap_before)
                if restored_nap is None:
                    self.brain.decoder.__dict__.pop("_nap_memory_present", None)
            # This source is derived from real owned level controls, never a
            # second mutable mirror in the host's generic attribute bag.
            target.pop("nap_state", None)
        liquid, working, afterimages, caches = image.before_tensors
        if "liquid_state" not in preserved_fields: target["liquid_state"] = liquid
        target["working_memory"], target["workspace_items"] = working, image.before_workspace
        self.lifecycle.__dict__.update(image.before_lifecycle)
        self.lifecycle.afterimage_vectors = afterimages
        self.lifecycle._legacy_clean_memory = self.lifecycle._legacy_clean_assemblies = self.lifecycle._legacy_clean_neurons = None
        self.lifecycle._legacy_clean_count = 0
        target["memory_lifecycle"] = self.lifecycle
        self.recent.spans = image.before_recent; target["recent_token_activity"] = self.recent
        self.config.__dict__.clear(); self.config.__dict__.update(image.before_config); target["config"] = self.config
        self.clock._elapsed, self.clock._paused, self.clock._anchor, self.clock._clock = image.before_clock
        target["activity_clock"] = self.clock
        self.brain.paged_working_memory._activity_baseline = image.before_baseline
        for name, value in caches.items(): target[name] = value

    def restore(self, actor):
        from .basic_batch_snapshot import _RESTORES
        require_basic_host_phase(self, self.domain)
        if (actor not in _RESTORES or self.snapshot is None or actor.source is not self.snapshot
                or self.snapshot._host is not self or self.snapshot._restoration is not actor
                or self.snapshot.source_token is not self.source_token or self.snapshot._fate is not None
                or self.snapshot.phase != "restoring" or not self._captured or self.closed):
            raise BasicHostRecoveryRequired(self, RuntimeError("Basic host OLD recovery lacks its actual complete beforeimage/Root actor"))
        if self.restored: return self.require_restored(actor)
        self._require_beforeimage()
        self._restore_actor, self.phase = actor, "restoring"
        self._guard_depth += 1; self._install_guards()
        try:
            # No allocation, quota callback or public operation occurs in this
            # same-host field publication. Reuse the already admitted copies.
            self._publish_image(self)
            while self._sql_index < len(self.sql_before):
                self.sql_before[self._sql_index].restore(); self._sql_index += 1
            self.restored = True
            # These copied CPU activities are now the actual live host. Their
            # real admission transfers rather than disappearing at cleanup.
            previous = _ACTIVITY_LEASES.get(self.brain)
            _ACTIVITY_LEASES[self.brain] = self.domain, self._ram
            self._transferred = True
            if previous is not None and previous[1] is not self._ram: self._displaced_activity = previous[1]
            self._restored_signature = self._signature(identities=False)
            self.quarantined = False
            from .basic_native_factory import acknowledge_basic_host_recovery
            acknowledge_basic_host_recovery(self.domain, self, actor)
        except BaseException as cause:
            from .basic_native_factory import retain_basic_host_recovery
            self.quarantined, self._quarantine_cause = True, cause
            retain_basic_host_recovery(self.domain, self, cause)
            raise BasicHostRecoveryRequired(self, cause) from cause
        finally:
            self._guard_depth -= 1
            if self.restored and not self.quarantined: self._remove_guards()
        return self

    def require_restored(self, actor):
        from .basic_batch_snapshot import _RESTORES
        require_basic_host_phase(self, self.domain)
        if (actor not in _RESTORES or self._restore_actor is not actor or not self.restored
                or actor.source is not self.snapshot or self.snapshot._host is not self
                or self.snapshot._restoration is not actor or self._sql_index != len(self.sql_before)
                or not self._captured or self._signature(identities=False) != self._restored_signature):
            raise BasicHostRecoveryRequired(self, RuntimeError("Basic host has no exact actual completed OLD restoration"))
        return self

    def close_unstarted(self, parent):
        from .basic_outer_fate import BasicOuterOwner, _OWNERS
        require_basic_host_phase(self, self.domain)
        if (type(parent) is not BasicOuterOwner or parent not in _OWNERS or self.parent is not parent
                or parent.snapshot is not None or self.snapshot is not None or parent._unknown or parent._fate is not None):
            raise RuntimeError("Basic host preflight cleanup lacks its actual known-old unstarted parent")
        if self.quarantined: raise BasicHostRecoveryRequired(self, self._quarantine_cause)
        _UNSTARTED_RETIREMENTS[self] = parent, parent._before_sha, self.thread
        if self._source_signature is None and self._ram is None and not self.sql_before and self.directory is None:
            # A closed-schema/header rejection preceded every admission and
            # owned mutation. It is not an unknown capture callback outcome.
            self.closed, self.phase = True, "closed"
            if self.brain.__dict__.get(_FIELD) is self: self.brain.__dict__.pop(_FIELD)
            _BY_BRAIN.pop(self.brain, None); _CUSTODY.discard(self)
            return
        if self._signature() != self._source_signature:
            self._quarantine(BasicSourceIntegrityError("unstarted Basic host changed before its actual cleanup"))
        self._close(known_unstarted=True)

    def close(self):
        if self.closed: return
        require_basic_host_phase(self, self.domain)
        if (self.snapshot is None or self.snapshot._host is not self or self.snapshot.source_token is not self.source_token
                or self.snapshot._fate not in ("accepted", "aborted")):
            raise BasicHostRecoveryRequired(self, RuntimeError("Basic host beforeimage awaits its actual enclosing fate"))
        if self.quarantined or self.snapshot._fate == "aborted" and not self.restored:
            raise BasicHostRecoveryRequired(self, getattr(self, "_quarantine_cause", RuntimeError("Basic host OLD fields/SQL remain unrestored")))
        self._close(known_unstarted=False)

    def _close(self, *, known_unstarted):
        if self.closed: return
        if self._closing or self._busy: raise RuntimeError("Basic host cleanup cannot reenter its own actual callback")
        self._closing = True
        try:
            self.phase = "closing"
            self._cleanup_signature = self._signature()
            source_fields = self._cleanup_signature[:3]
            frame = _NAMESPACE_HOSTS.get(self)
            if frame is not None: frame.require_snapshot_release(self)
            else:
                while self.sql_before:
                    self.sql_before[-1].close(discard=known_unstarted or self.snapshot._fate == "accepted")
                    self.sql_before.pop()
            if self._signature()[:3] != source_fields:
                self._quarantine(BasicSourceIntegrityError("Basic host fields changed during actual SQL cleanup"))
            # Withdraw original beforeimage references before retiring their
            # quota. On OLD, the actual restored host owns these same values.
            self.before_fields = self.before_tensors = self.before_lifecycle = self.before_recent = self.before_config = None
            self.before_workspace = self.before_clock = self.before_baseline = self._before_seal = None
            if self._displaced_activity is not None:
                with self.callback(): self._displaced_activity.close()
                self._displaced_activity = None
            if self._ram is not None:
                if not self._transferred:
                    with self.callback(): self._ram.close()
                self._ram = None
            self._remove_guards()
            self.phase, self.closed = "closed", True
            self._cleanup_signature = self._signature()
            if self.brain.__dict__.get(_FIELD) is self: self.brain.__dict__.pop(_FIELD)
            _CUSTODY.discard(self); _BY_BRAIN.pop(self.brain, None)
        except BaseException as cause: raise BasicHostRecoveryRequired(self, cause) from cause
        finally: self._closing = False

    def require_cleanup_current(self, *, verify_bytes=False):
        original = _ORIGINS.get(self)
        if (self not in _HOSTS or original is None or self.domain is not original[0] or self.brain is not original[1]
                or not self.closed or not _known_cleanup(self, self.snapshot)
                or self.thread != threading.get_ident()):
            raise RuntimeError("Basic host closed cleanup has no same-snapshot known-fate actor")
        if verify_bytes and self._signature() != self._cleanup_signature:
            from .basic_native_factory import retain_basic_host_recovery
            cause = BasicSourceIntegrityError("actual Basic host changed during final quota cleanup")
            retain_basic_host_recovery(self.domain, self, cause)
            raise BasicHostRecoveryRequired(self, cause)
        return self

    @contextmanager
    def cleanup_callback(self):
        self.require_cleanup_current(verify_bytes=True)
        with self.callback(): yield
        self.require_cleanup_current(verify_bytes=True)


class BasicHostNamespace:
    """First real private-phase image, retained until its actual namespace exit.

    A per-step OLD image can become live mutable activity. This separately
    admitted CPU image therefore must not alias it. Its SQL source is the
    FIRST phase's immutable backup, not a later rebased or invented commit.
    """
    def __init__(self, key, namespace, host):
        if key is not _KEY: raise TypeError("Basic host namespace has no public issuer")
        from .basic_training_namespace import require_basic_private_namespace
        require_basic_private_namespace(namespace, host.domain)
        if namespace.brain is not host.brain or not host._captured or host.closed:
            raise TypeError("Basic host namespace requires its first actual captured phase")
        self.namespace, self.host, self.domain = namespace, host, host.domain
        self.original_domain, self.brain, self.thread = namespace.original, host.brain, host.thread
        self.sql, self._brain_fields = host.sql_before, namespace._brain_fields
        self.phase, self.restored, self.closed = "capturing", False, False
        self._callback_busy = self._closing = self._restoring = False
        self._ram, self._transferred, self._displaced_activity, self._sql_index = None, False, None, 0
        self.before_fields = self.before_tensors = self.before_lifecycle = self.before_recent = self.before_config = None
        self.before_workspace = self.before_clock = self.before_baseline = self._before_seal = None
        self._initial_signature = host._signature(identities=False)[:3]
        self._restored_signature = None
        _NAMESPACE_ISSUED.add(self); _NAMESPACE_CUSTODY.add(self)
        _NAMESPACE_FRAMES[namespace], _NAMESPACE_HOSTS[host] = self, self
        _NAMESPACE_ORIGINS[self] = namespace, host, host.domain, namespace.original, host.brain, host.thread, self.sql, self._brain_fields
        # Strong custody precedes the only new real RAM admission. No Step,
        # neural source, RNG or database is constructed by this participant.
        self._ram = _Admission(host.policy)
        values = (host.before_tensors[0], *host.before_tensors[1], *host.before_tensors[2],
            *(value for value in host.before_tensors[3].values() if value is not None))
        metadata = [host.before_fields, host.before_workspace, host.before_lifecycle,
            host.before_recent, host.before_config, host.before_baseline]
        with host.callback():
            self._ram.reserve(5 * _metadata_bytes(metadata) + 2 * sum(value.numel() * value.element_size() for value in values)
                + 65536, "Basic first private host namespace beforeimage")
        host._require_beforeimage()
        for name in ("before_fields", "before_workspace", "before_lifecycle", "before_recent", "before_config", "before_baseline"):
            setattr(self, name, _clone(getattr(host, name)))
        self.absent, self.before_clock = host.absent, host.before_clock
        liquid, working, afterimages, caches = host.before_tensors
        self.before_tensors = liquid.clone(), [value.clone() for value in working], [value.clone() for value in afterimages], {
            name: None if value is None else value.clone() for name, value in caches.items()}
        host._require_beforeimage()
        if host._signature(identities=False)[:3] != self._initial_signature:
            host._quarantine(BasicSourceIntegrityError("first private host changed while preserving its actual namespace image"))
        self._before_seal = BasicHostPhase._beforeimage_seal(self)
        if self._before_seal != host._before_seal:
            host._quarantine(BasicSourceIntegrityError("Basic private namespace clone differs from its actual first beforeimage"))
        for backup in self.sql: _SQL_NAMESPACES[backup] = self
        self.phase = "held"

    def require_identity(self):
        from .basic_training_namespace import _ISSUED, _BINDINGS
        origin = _NAMESPACE_ORIGINS.get(self)
        namespace = self.namespace
        binding = _BINDINGS.get(namespace)
        if (type(self) is not BasicHostNamespace or self not in _NAMESPACE_ISSUED or origin is None
                or _NAMESPACE_FRAMES.get(namespace) is not self or _NAMESPACE_HOSTS.get(self.host) is not self
                or namespace not in _ISSUED or binding is None
                or self.namespace is not origin[0] or self.host is not origin[1] or self.domain is not origin[2]
                or self.original_domain is not origin[3] or self.brain is not origin[4] or self.thread != origin[5]
                or self.sql is not origin[6] or self._brain_fields is not origin[7]
                or namespace.original is not self.original_domain or namespace.private_domain is not self.domain
                or binding[0] is not self.original_domain or binding[1] is not self.host.policy or binding[4] is not self.brain
                or namespace.brain is not self.brain or self.host.snapshot.private_namespace is not namespace
                or self.host.snapshot._host is not self.host or self.thread != threading.get_ident()):
            raise BasicSourceIntegrityError("Basic first host image lost its actual namespace/source issuer")
        return self

    def require_snapshot_release(self, host):
        self.require_identity()
        if (host is not self.host or host.snapshot._fate not in ("accepted", "aborted")
                or host.snapshot.private_namespace is not self.namespace or self.closed):
            raise BasicHostRecoveryRequired(self, RuntimeError("first Basic host SQL image has no actual private disposal fate"))
        # Also covers known pre-effect refusal of this namespace RAM clone;
        # no private step can begin until this constructor actually returns.
        for backup in self.sql: _SQL_NAMESPACES[backup] = self
        return self

    def _require_image(self):
        if self._before_seal is None or BasicHostPhase._beforeimage_seal(self) != self._before_seal:
            raise BasicHostRecoveryRequired(self, BasicSourceIntegrityError("Basic first namespace host beforeimage changed"))

    def restore(self):
        from .basic_training_namespace import require_basic_namespace_retirement
        self.require_identity(); require_basic_namespace_retirement(self.namespace, restored=True)
        if not self.host.closed or not _known_cleanup(self.host, self.host.snapshot) or _BY_BRAIN.get(self.brain) is not None:
            raise BasicHostRecoveryRequired(self, RuntimeError("Basic namespace host still belongs to a live original phase"))
        if self.restored: return self.require_restored()
        if self._restoring or self._callback_busy or self._closing:
            raise RuntimeError("Basic namespace host restoration cannot reenter")
        self._restoring, self.phase = True, "restoring"
        self.host._guard_depth += 1
        try:
            self.host._install_guards()
            if self._before_seal is None:
                # Capture refusal happened before private execution. It may
                # retire only unchanged actual state, never recapture it.
                if self.host._signature(identities=False)[:3] != self._initial_signature:
                    raise BasicSourceIntegrityError("uncaptured private namespace host changed before known-old retirement")
            else:
                self._require_image()
                preserved = tuple(name for name, _value in self._brain_fields)
                self.host._publish_image(self, preserved_fields=preserved)
                if self.host._signature(identities=False)[:3] != self._initial_signature:
                    raise BasicSourceIntegrityError("Basic namespace did not restore its exact original host values")
            while self._sql_index < len(self.sql):
                self.sql[self._sql_index].restore_namespace(self); self._sql_index += 1
            self.restored, self.phase = True, "restored"
            if self._before_seal is not None:
                previous = _ACTIVITY_LEASES.get(self.brain)
                _ACTIVITY_LEASES[self.brain] = self.original_domain, self._ram
                self._transferred = True
                if previous is not None and previous[1] is not self._ram: self._displaced_activity = previous[1]
            self._restored_signature = self.host._signature()
        except BaseException as cause:
            raise BasicHostRecoveryRequired(self, cause) from cause
        finally:
            self.host._guard_depth -= 1; self._restoring = False
            if self.restored: self.host._remove_guards()
        return self

    def require_restored(self):
        self.require_identity()
        if not self.restored or self._sql_index != len(self.sql) or self.host._signature() != self._restored_signature:
            raise BasicHostRecoveryRequired(self, RuntimeError("Basic namespace lacks exact completed host/SQL restoration"))
        return self

    @contextmanager
    def sql_connections_closing(self, backup):
        """Only our actual SQLite close may normalize its own WAL sidecars."""
        from .basic_training_namespace import require_basic_namespace_retirement
        self.require_identity(); require_basic_namespace_retirement(self.namespace, restored=True)
        self.require_restored()
        if not self._closing or self._callback_busy or _SQL_NAMESPACES.get(backup) is not self or backup not in self.sql:
            raise TypeError("Basic SQL close has no actual namespace retirement source")
        before = self.host._signature()
        yield
        current = self.host._signature()
        if current[:3] != before[:3]:
            raise BasicHostRecoveryRequired(self, BasicSourceIntegrityError("Basic host fields changed during actual SQLite connection close"))
        self._restored_signature = current

    @contextmanager
    def callback(self, *, tensor_fence=True):
        from .basic_training_namespace import require_basic_namespace_retirement
        self.require_identity(); require_basic_namespace_retirement(self.namespace, restored=True)
        if not self.restored or self._callback_busy or self._restoring:
            raise RuntimeError("Basic namespace host cleanup cannot reenter or precede actual restoration")
        self.require_restored()
        self._callback_busy = True; self.host._guard_depth += 1
        fence = None
        try:
            self.host._install_guards()
            signature = self.host._signature()
            if tensor_fence:
                fence = _Fence(self.host._tensors()); fence.enter()
            try: yield
            except BaseException as cause:
                if self.host._signature() != signature: raise BasicHostRecoveryRequired(self, cause) from cause
                raise
            if self.host._signature() != signature:
                raise BasicHostRecoveryRequired(self, BasicSourceIntegrityError("Basic namespace host changed inside quota cleanup"))
        finally:
            if fence is not None: fence.close()
            self.host._guard_depth -= 1; self._callback_busy = False
            self.host._remove_guards()

    def close(self):
        if self.closed: return
        from .basic_training_namespace import require_basic_namespace_retirement
        self.require_identity(); require_basic_namespace_retirement(self.namespace, restored=True)
        self.require_restored()
        if self._closing or self._callback_busy or self._restoring:
            raise RuntimeError("Basic namespace host image retirement cannot reenter")
        self._closing = True
        try:
            while self.sql:
                backup = self.sql[-1]
                backup.close(discard=self.host.snapshot._fate == "accepted")
                self.sql.pop(); _SQL_NAMESPACES.pop(backup, None)
                self._sql_index -= 1
                # Retiring our backup may normalize only physical SQL files.
                self._restored_signature = self.host._signature()
            self.before_fields = self.before_tensors = self.before_lifecycle = self.before_recent = self.before_config = None
            self.before_workspace = self.before_clock = self.before_baseline = self._before_seal = None
            if self._displaced_activity is not None:
                with self.callback(): self._displaced_activity.close()
                self._displaced_activity = None
            if self._ram is not None:
                if not self._transferred:
                    with self.callback(): self._ram.close()
                self._ram = None
            self.closed, self.phase = True, "closed"
            _NAMESPACE_CUSTODY.discard(self)
        except BaseException as cause:
            raise BasicHostRecoveryRequired(self, cause) from cause
        finally: self._closing = False


def prepare_basic_host_namespace_phase(snapshot):
    from .basic_training_namespace import require_basic_private_namespace
    from .basic_native_factory import basic_brain_binding
    namespace = require_basic_private_namespace(snapshot.private_namespace, snapshot.domain)
    brain, _plan = basic_brain_binding(snapshot.domain)
    if namespace.brain is not brain or snapshot.outer_owner is not None:
        raise TypeError("private Basic host has another actual namespace/application host")
    value = BasicHostPhase(_KEY, snapshot.domain, brain, parent=None)
    value.snapshot, value.source_token = snapshot, snapshot.source_token
    snapshot._host = value
    value.capture()
    frame = _NAMESPACE_FRAMES.get(namespace)
    if frame is None: BasicHostNamespace(_KEY, namespace, value)
    else:
        frame.require_identity()
        if frame.closed or frame.restored: raise RuntimeError("Basic private execution resumed after namespace retirement")
    return value


def restore_basic_host_namespace(namespace):
    value = _NAMESPACE_FRAMES.get(namespace)
    if value is not None: value.restore()


def withdraw_basic_host_namespace_references(namespace):
    """Real Basic7 COW close: drop private output refs, keep FIRST image/SQL.

    No new beforeimage or Root fate is issued here. The original actual
    namespace host image remains admitted/immutable and restores only after
    original canonical fields are rebound by the normal retirement path.
    """
    from .basic_training_namespace import require_basic_namespace_retirement
    require_basic_namespace_retirement(namespace)
    from .basic_connected_rng import basic_connected_rng_bank
    if basic_connected_rng_bank(namespace.original) is None:
        raise TypeError("Basic regional host withdrawal is only the actual connected namespace")
    value = _NAMESPACE_FRAMES.get(namespace)
    if value is None: return  # No real private phase ran; no private host output exists.
    value.require_identity()
    if (value.closed or value.restored or value._closing or value._restoring or value._callback_busy
            or not value.host.closed or not _known_cleanup(value.host, value.host.snapshot)
            or _BY_BRAIN.get(value.brain) is not None):
        raise BasicHostRecoveryRequired(value, RuntimeError("Basic private host outputs still belong to their actual phase/fate"))
    if value._before_seal is None:
        if value.host._signature(identities=False)[:3] != value._initial_signature:
            raise BasicHostRecoveryRequired(value, RuntimeError("uncaptured private host changed before namespace retirement"))
        return  # Capture refused before any private execution; never rebaseline it.
    value._require_image()
    lifecycle = value.host._activity_owners()[1]
    target = value.brain.__dict__
    if value in _NAMESPACE_REFERENCES_WITHDRAWN:
        if (target.get("liquid_state") is not None or target.get("working_memory") or lifecycle.afterimage_vectors
                or any(target.get(name) is not None for name in _CACHES)):
            raise BasicHostRecoveryRequired(value, RuntimeError("withdrawn private host output references changed during cleanup"))
        return
    # No strong copy of the outgoing tensors survives this function. The
    # only retained original tensors are the already-issued immutable FIRST
    # image and the namespace's explicit original field participants.
    working, afterimages = [], []
    target["liquid_state"] = None; target["working_memory"] = working
    lifecycle.afterimage_vectors = afterimages
    for name in _CACHES: target[name] = None
    _NAMESPACE_REFERENCES_WITHDRAWN.add(value)


@contextmanager
def basic_host_namespace_cleanup(namespace):
    value = _NAMESPACE_FRAMES.get(namespace)
    if value is None: yield
    else:
        # Existing namespace/substrate Torch modes retire in their original
        # LIFO order inside this boundary. Fingerprints, SQL protection and
        # exclusive Source-entry checks still enclose the real callbacks.
        with value.callback(tensor_fence=False): yield


def close_basic_host_namespace(namespace):
    value = _NAMESPACE_FRAMES.get(namespace)
    if value is not None:
        value.close()
        _NAMESPACE_FRAMES.pop(namespace); _NAMESPACE_HOSTS.pop(value.host)


def _restored_activity_source(source, brain, admission):
    from .basic_brain_restore import require_basic_brain_restore_source
    from .basic_connected_brain import BasicConnectedBrainPlan, require_basic_connected_host_source
    from .basic_native_factory import basic_brain_binding
    from .basic_tables import _RAM_OWNERS, _RAM_PENDING
    domain = source.domain
    if type(source) is BasicConnectedBrainPlan:
        require_basic_connected_host_source(source, domain)
    else:
        require_basic_brain_restore_source(source, domain)
    actual, _plan = basic_brain_binding(domain)
    if (actual is not brain or source.brain is not brain or source.policy is not domain.policy
            or source.host_admission is not admission or type(admission) is not _Admission
            or admission not in _RAM_OWNERS or admission in _RAM_PENDING or admission.policy is not domain.policy
            or type(admission.lease) is not _PolicyResourceLease
            or type(admission.lease._lease) is not SharedAllocationLease
            or admission.lease._lease.kind != "ram" or admission.lease._lease.ledger is not domain.policy.shared_ledger):
        raise TypeError("Basic restored host activity needs its actual successful same-policy Source admission")
    values = source.host_values
    if type(values) is not dict or type(source.host_specs) is not tuple:
        raise TypeError("Basic restored host activity lost its exact selected plastic reader inventory")
    expected = set()
    for name, dtype, shape, byte_count in source.host_specs:
        value = values.get(name)
        if (name in expected or type(value) is not torch.Tensor or value.device.type != "cpu"
                or value.dtype != dtype or tuple(value.shape) != shape
                or value.numel() * value.element_size() != byte_count):
            raise BasicSourceIntegrityError("Basic restored host activity differs from its actual selected tensor specs")
        expected.add(name)
    if set(values) != expected:
        raise BasicSourceIntegrityError("Basic restored host activity acquired an undeclared CPU tensor")
    def same_view(actual, expected):
        return (type(actual) is torch.Tensor and _tensor_binding(actual)[1:] == _tensor_binding(expected)[1:])
    direct = {"state.liquid": "liquid_state", "state.starter_action_language_features": _CACHES[0],
        "state.starter_action_internal_features": _CACHES[1], "state.starter_action_targets": _CACHES[2]}
    for name, field in direct.items():
        value, actual = values.get(name), brain.__dict__.get(field)
        if value is not None and not same_view(actual, value) or value is None and actual is not None:
            raise BasicSourceIntegrityError("Basic restored CPU activity is not the actual live host destination: " + field)
    for name, actual, limit in (("state.working_memory", brain.working_memory, brain.config.working_memory_slots),
            ("memory_lifecycle.afterimage_vectors", brain.memory_lifecycle.afterimage_vectors, None)):
        value = values.get(name)
        if type(source) is BasicConnectedBrainPlan and not source.loading:
            from .basic_connected_brain import require_basic_connected_runtime_host_tensor
            if type(actual) is not list or limit is not None and len(actual) > limit:
                raise BasicSourceIntegrityError("Basic fresh connected host rows exceed their actual reviewed window")
            for row in actual: require_basic_connected_runtime_host_tensor(source, row)
            continue
        if type(actual) is not list or value is not None and value.ndim != 2:
            raise BasicSourceIntegrityError("Basic restored CPU row activity changed its exact live destination schema")
        count = 0 if value is None else int(value.shape[0]) if limit is None else min(int(value.shape[0]), limit)
        start = 0 if value is None else int(value.shape[0]) - count
        if len(actual) != count or any(not same_view(row, value[start + index]) for index, row in enumerate(actual)):
            raise BasicSourceIntegrityError("Basic restored CPU row activity is not the actual loaded host storage")
    retained = tuple(values.values())
    if type(source) is BasicConnectedBrainPlan and not source.loading:
        retained += tuple(brain.working_memory) + tuple(brain.memory_lifecycle.afterimage_vectors)
    return domain, retained


def require_basic_restored_host_activity(source, brain, admission):
    """Actual Source-return custody only; not a saved transferred boolean."""
    from .basic_brain_restore import BasicBrainRestoreSource, _SOURCES, _HOST_TRANSFER_ATTEMPTS
    from .basic_connected_brain import BasicConnectedBrainPlan, require_basic_connected_host_transfer_attempt
    issued = type(source) is BasicBrainRestoreSource and source in _SOURCES and source in _HOST_TRANSFER_ATTEMPTS
    if type(source) is BasicConnectedBrainPlan:
        require_basic_connected_host_transfer_attempt(source)
        issued = True
    receipt = _RESTORED_ACTIVITY_RECEIPTS.get(source)
    if (not issued
            or receipt is None or receipt[0] is not brain or source.brain is not brain
            or source.domain is not receipt[1] or receipt[2] is not admission or source.host_admission is not admission
            or source.policy is not receipt[1].policy or admission.policy is not source.policy
            or source.thread != threading.get_ident() or _ACTIVITY_LEASES.get(brain) != (receipt[1], admission)
            or receipt[3] is not None):
        raise RuntimeError("Basic restored host activity has no exact completed live-custody handoff")
    # Cleanup-only receipt: successful initial retain already verified every
    # live source/host byte. Domain.close may since have retired controls, so
    # this grants no fresh model/source read and does not inspect them again.
    return admission


def retain_basic_restored_host_activity(source, brain, admission):
    """Transfer the Source's ALREADY admitted CPU host bytes; never reserve."""
    domain, values = _restored_activity_source(source, brain, admission)
    if _BY_BRAIN.get(brain) is not None:
        raise RuntimeError("Basic restored host activity cannot replace a live operation beforeimage")
    receipt = _RESTORED_ACTIVITY_RECEIPTS.get(source)
    if receipt is None:
        previous = _ACTIVITY_LEASES.get(brain)
        if previous is not None and previous[0] is not domain:
            raise RuntimeError("Basic restored host activity cannot retire another live domain's CPU ownership")
        previous_admission = None if previous is None or previous[1] is admission else previous[1]
        receipt = brain, domain, admission, previous_admission
        _RESTORED_ACTIVITY_RECEIPTS[source] = receipt
        _ACTIVITY_LEASES[brain] = domain, admission
    elif receipt[:3] != (brain, domain, admission):
        raise BasicSourceIntegrityError("Basic restored host Source changed its actual admission handoff")
    if receipt[3] is not None:
        fence = _Fence(values); fence.enter()
        try:
            _restored_activity_source(source, brain, admission)
            receipt[3].close()
            _restored_activity_source(source, brain, admission)
        finally: fence.close()
        _RESTORED_ACTIVITY_RECEIPTS[source] = brain, domain, admission, None
    return require_basic_restored_host_activity(source, brain, admission)


def withdraw_basic_host_references(brain, domain):
    """Actual irrevocable Domain.close only; keep RAM grants until its ACK.

    Fresh working/liquid outputs also own native storage leases. Their host
    aliases must leave BEFORE those actual canonical owners can retire. No
    tensor copies or early quota releases may keep/hide those same storages.
    """
    import inspect
    from .basic_native_factory import BasicNativeDomain, basic_brain_cleanup_domain
    if (type(domain) is not BasicNativeDomain or basic_brain_cleanup_domain(brain) is not domain
            or domain._phase != "closing" or not domain._busy or domain._batch_snapshot is not None
            or domain._learning_step is not None or domain._namespace is not None
            or threading.get_ident() != domain._thread):
        raise RuntimeError("Basic host references retire only after its actual domain close preflight")
    frame = inspect.currentframe()
    try:
        caller = None if frame is None else frame.f_back
        if (caller is None or caller.f_code is not BasicNativeDomain.close.__code__
                or caller.f_locals.get("self") is not domain):
            raise RuntimeError("Basic host withdrawal belongs only to its actual Domain.close continuation")
    finally: del frame
    target = brain.__dict__
    if "liquid_state" in target: target["liquid_state"] = None
    if "working_memory" in target: target["working_memory"] = []
    lifecycle = target.get("memory_lifecycle")
    if lifecycle is not None: lifecycle.afterimage_vectors = []
    for name in _CACHES:
        if name in target: target[name] = None


def _slow_host_values(brain):
    """Only metadata actually changed by the existing Basic slow helpers."""
    counters = brain.__dict__.get("counters")
    if type(counters) is not dict: raise TypeError("Basic slow host counters lost their actual dictionary")
    selected = {}
    for name in _SLOW_COUNTERS:
        if name in counters:
            value = counters[name]
            if type(value) is not int or value < 0:
                raise ValueError("Basic slow counters must retain exact nonnegative integer values")
            selected[name] = value
    values = {"counters": selected, "fields": {}}
    for name in ("novelty_streak", "growth_pause"):
        if name in brain.__dict__: values["fields"][name] = brain.__dict__[name]
    novelty = values["fields"].get("novelty_streak", 0)
    if type(novelty) is not int or novelty < 0: raise ValueError("Basic slow novelty streak is not an exact counter")
    pause = values["fields"].get("growth_pause")
    if pause is not None and type(pause) is not dict:
        raise TypeError("Basic slow growth pause requires its existing plain metadata form")
    _validate_metadata(values)
    return values


class _BasicSlowHostImage:
    """Bounded DATA savepoint; never a Root/Step/slow-restore issuer."""
    def __init__(self, key, actor):
        if key is not _KEY: raise TypeError("Basic slow host images have no caller/JSON issuer")
        self.actor, self.brain, self.snapshot, self.step = actor, actor.brain, actor.snapshot, actor.step
        self.domain, self.policy, self.token, self.thread = actor.domain, actor.policy, actor.snapshot.source_token, threading.get_ident()
        self.counters, self.original_fields, self.before, self.digest = None, None, None, None
        self.admission, self.closed, self._closing = None, False, False
        _SLOW_HOST_ORIGINS[self] = (weakref.ref(actor), weakref.ref(self.brain), weakref.ref(self.snapshot),
            weakref.ref(self.step), weakref.ref(self.domain), weakref.ref(self.policy), self.token, self.thread)
        _SLOW_HOST_IMAGES[actor] = self; _SLOW_HOST_CUSTODY.add(self)

    def require(self, *, verify_before=True):
        from .basic_slow_subphase import require_basic_slow_subphase
        actor = require_basic_slow_subphase(self.actor, step=self.step, snapshot=self.snapshot)
        origin = _SLOW_HOST_ORIGINS.get(self)
        if (type(self) is not _BasicSlowHostImage or origin is None or _SLOW_HOST_IMAGES.get(actor) is not self
                or actor.host is not self or actor.brain is not self.brain or actor.domain is not self.domain
                or actor.policy is not self.policy or self.snapshot.source_token is not self.token
                or actor is not origin[0]() or self.brain is not origin[1]() or self.snapshot is not origin[2]()
                or self.step is not origin[3]() or self.domain is not origin[4]() or self.policy is not origin[5]()
                or self.token is not origin[6] or self.thread != origin[7]
                or threading.get_ident() != self.thread or self.closed):
            raise BasicSourceIntegrityError("Basic slow metadata lost its actual original subphase/Step source")
        original = _SLOW_HOST_DATA.get(self)
        if original is not None:
            if self.counters is not original[1] or self.original_fields is not original[2]:
                raise BasicSourceIntegrityError("Basic slow metadata changed its original private destination aliases")
            if verify_before and (self.before is not original[3] or self.before is not None
                    and (self.digest != original[0] or _metadata_sha(self.before) != original[0])):
                raise BasicSourceIntegrityError("Basic pre-slow metadata beforeimage changed")
        elif self.before is not None or self.admission is not None:
            raise BasicSourceIntegrityError("Basic slow metadata has effects without its original private source")
        if self.admission is not _SLOW_HOST_ADMISSIONS.get(self):
            raise BasicSourceIntegrityError("Basic slow metadata lost its actual original RAM admission")
        return self

    def live_signature(self):
        values = _slow_host_values(self.brain)
        fields = values["fields"]
        return (id(self.brain.__dict__["counters"]),
            tuple((name, id(self.brain.__dict__[name])) for name in fields), _metadata_sha(values))

    @contextmanager
    def callback(self):
        self.require()
        if self.step._admitting: raise RuntimeError("Basic slow metadata admission cannot reenter a callback")
        signature = self.live_signature()
        host = require_basic_host_phase(self.snapshot._host, self.domain)
        scope = host.cleanup_callback() if host.closed else self.snapshot._activity_callback()
        self.step._admitting = True
        try:
            with scope: yield
        finally:
            self.step._admitting = False
            self.require()
            if self.live_signature() != signature:
                raise BasicSourceIntegrityError("Basic slow metadata changed inside actual quota/cleanup admission")

    def capture(self):
        from .basic_slow_subphase import require_basic_slow_capture
        require_basic_slow_capture(self.actor, self.snapshot); self.require()
        if self.admission is not None or self.before is not None:
            raise RuntimeError("Basic pre-slow host metadata cannot be recaptured/rebased")
        values = _slow_host_values(self.brain)
        signature = self.live_signature()
        self.counters = self.brain.__dict__["counters"]
        self.original_fields = tuple((name, self.brain.__dict__[name]) for name in values["fields"])
        _SLOW_HOST_DATA[self] = (signature[2], self.counters, self.original_fields, None)
        amount = _safe_slow_host_bytes(_metadata_bytes(values))
        self.admission = _Admission(self.policy)  # Strong actual actor custody before its FIRST reserve.
        _SLOW_HOST_ADMISSIONS[self] = self.admission
        with self.callback(): self.admission.reserve(amount, "Basic actual pre-slow host metadata")
        require_basic_slow_capture(self.actor, self.snapshot)
        if self.live_signature() != signature:
            raise BasicSourceIntegrityError("Basic pre-slow host changed before its admitted copy")
        self.before = _clone(values)
        self.digest = _metadata_sha(self.before)
        if self.digest != signature[2] or self.live_signature() != signature:
            raise BasicSourceIntegrityError("Basic admitted pre-slow metadata differs from its original source")
        _SLOW_HOST_DATA[self] = (signature[2], self.counters, self.original_fields, self.before)
        self.require()
        _SLOW_HOST_CAPTURED.add(self)
        return self

    def restore(self):
        from .basic_slow_subphase import require_basic_slow_restore
        require_basic_slow_restore(self.actor, self.snapshot); self.require()
        if self not in _SLOW_HOST_CAPTURED or self.before is None or self.brain.__dict__.get("counters") is not self.counters:
            raise BasicSourceIntegrityError("Basic slow rejection lost its original host destination")
        # Only the genuine rejecting actor reaches this body. A Root OLD
        # caller must instead discard the capture, never write preSlow over S0.
        for name in _SLOW_COUNTERS:
            if name in self.before["counters"]: self.counters[name] = self.before["counters"][name]
            else: self.counters.pop(name, None)
        original = dict(self.original_fields)
        for name in ("novelty_streak", "growth_pause"):
            if name not in self.before["fields"]:
                self.brain.__dict__.pop(name, None)
                continue
            copied = _clone(self.before["fields"][name])
            destination = original[name]
            if type(destination) is dict:
                destination.clear(); destination.update(copied)
                self.brain.__dict__[name] = destination
            else: self.brain.__dict__[name] = copied
        if _metadata_sha(_slow_host_values(self.brain)) != self.digest:
            raise BasicSourceIntegrityError("Basic rejected slow host failed original readback")
        require_basic_slow_restore(self.actor, self.snapshot); self.require()

    def close(self):
        from .basic_slow_subphase import require_basic_slow_close
        require_basic_slow_close(self.actor)
        if self.closed: return
        self.require(verify_before=False)  # Known-fate cleanup issues no image/read/restore grant.
        if self._closing: raise RuntimeError("Basic slow host cleanup cannot reenter itself")
        self._closing = True
        try:
            # Drop only owned beforeimage allocations BEFORE quota retirement;
            # actual destination aliases remain held until the real close ACK.
            self.before = self.digest = None
            original = _SLOW_HOST_DATA.get(self)
            if original is not None: _SLOW_HOST_DATA[self] = (*original[:3], None)
            if self.admission is not None:
                with self.callback(): self.admission.close()
                self.admission = None
                _SLOW_HOST_ADMISSIONS.pop(self, None)
            require_basic_slow_close(self.actor)
            _SLOW_HOST_CLOSED[self.actor] = (weakref.ref(self), weakref.ref(self.snapshot), self.token, self.thread)
            _SLOW_HOST_IMAGES.pop(self.actor, None)
            _SLOW_HOST_DATA.pop(self, None); _SLOW_HOST_ORIGINS.pop(self, None)
            _SLOW_HOST_CAPTURED.discard(self)
            self.counters = self.original_fields = None
            self.closed = True; _SLOW_HOST_CUSTODY.discard(self)
        finally: self._closing = False


def _safe_slow_host_bytes(size):
    # A few declared counters and the current growth-pause metadata, not a
    # full host copy. Counting is streaming and precedes every owned clone.
    amount = 65536 + 8 * size
    if type(size) is not int or size < 0 or amount > _MAX:
        raise ValueError("Basic pre-slow host metadata exceeds exact admitted byte geometry")
    return amount


def capture_basic_slow_host(actor):
    from .basic_slow_subphase import require_basic_slow_capture
    require_basic_slow_capture(actor, actor.snapshot)
    if actor.host is not None:
        value = _SLOW_HOST_IMAGES.get(actor)
        if value is not actor.host: raise TypeError("Basic slow host capture has a foreign actual receiver")
        if value not in _SLOW_HOST_CAPTURED:
            raise BasicOwnerCleanupPending(actor, RuntimeError("Basic pre-slow host capture has no completed original RETURN"))
        return value.require()
    value = object.__new__(_BasicSlowHostImage)
    actor.host = value  # Original typed Source retains it before ANY fallible admission.
    value.__init__(_KEY, actor)
    return value.capture()


def restore_basic_slow_host(actor):
    from .basic_slow_subphase import require_basic_slow_restore
    require_basic_slow_restore(actor, actor.snapshot)
    value = _SLOW_HOST_IMAGES.get(actor)
    if value is None or actor.host is not value: raise TypeError("Basic slow restore has no original admitted host metadata")
    value.restore()


def close_basic_slow_host(actor):
    from .basic_slow_subphase import require_basic_slow_close
    require_basic_slow_close(actor)
    receipt = _SLOW_HOST_CLOSED.get(actor)
    if receipt is not None:
        if (receipt[0]() is not actor.host or receipt[1]() is not actor.snapshot
                or receipt[2] is not actor.snapshot.source_token or receipt[3] != threading.get_ident()):
            raise BasicSourceIntegrityError("Basic slow host cleanup lost its exact original RETURN receipt")
        return
    value = _SLOW_HOST_IMAGES.get(actor)
    if value is None or actor.host is not value: raise TypeError("Basic slow close lost its original host capture")
    value.close()


def clear_basic_host_activity(brain, domain):
    """Actual closed-domain cleanup only; never a live unloader/rollback."""
    from .basic_native_factory import basic_brain_binding
    actual, _plan = basic_brain_binding(domain)
    if actual is not brain or domain._phase != "closed":
        raise RuntimeError("Basic restored host activity retires only after its genuine domain close ACK")
    from .basic_connected_brain import retire_basic_connected_host_metadata, acknowledge_basic_connected_host_closed
    retire_basic_connected_host_metadata(brain, domain)
    entry = _ACTIVITY_LEASES.get(brain)
    if entry is None: return
    if entry[0] is not domain: raise BasicSourceIntegrityError("Basic host activity belongs to another actual domain")
    brain.liquid_state = None; brain.working_memory = []; brain.workspace_items = []
    brain.memory_lifecycle.afterimage_vectors = []; brain.memory_lifecycle.afterimage_items = []
    for name in _CACHES: brain.__dict__[name] = None
    entry[1].close()
    acknowledge_basic_connected_host_closed(brain, domain, entry[1])
    _ACTIVITY_LEASES.pop(brain, None)


__all__ = ["BasicHostPhase", "BasicHostRecoveryRequired", "prepare_basic_host_parent", "prepare_basic_host_phase",
    "require_basic_host_phase", "basic_host_sql_connection", "clear_basic_host_activity", "basic_host_projection_entry",
    "prepare_basic_host_namespace_phase", "restore_basic_host_namespace", "basic_host_namespace_cleanup", "close_basic_host_namespace",
    "withdraw_basic_host_namespace_references",
    "retain_basic_restored_host_activity", "require_basic_restored_host_activity", "withdraw_basic_host_references"]

