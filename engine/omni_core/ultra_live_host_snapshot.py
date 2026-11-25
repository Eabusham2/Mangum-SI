"""Prepaid CPU host/history rollback for the SAME native continuation owners.

This is a participant in the existing all-domain slow transaction, not a brain
loader. Learned owners and memory roots belong to their existing participants.
Only closed host fields, private construction state, accepted activity and the
actual replay/working/conversation databases are retained here. Operational
event rows remain failed-attempt audit evidence and are never truncated.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sqlite3
import threading

import torch

from .activity_clock import ActivityClock
from .conversation_ledger import NeuralConversationLedger
from .offload import DurableReplayBuffer, PagedWorkingMemory
from .recent_token_activity import RecentTokenActivity
from .ultra_host_activity_state import (_CACHES, _FENCE as HOST_FENCE, _controls, _lifecycle,
    _tensor, _generator, _tensor_digest, canonical, metadata_bound)
from .ultra_native_brain_host import UltraNativeBrainHost, MODULE_NAMES
from .ultra_state_store import _safe_ancestors, _regular
from .ultra_temporal import ResourceHooks
from .ultra_working_continuation import (UltraWorkingContinuation, UltraWorkingSource,
    _activity_signature, _pairs, accepted_working_tensor_leaves, _activity_tensor_leaves)


_KEY = object()
_FIELD = "_ultra_live_host_snapshot"
_SQL_FENCE = "_ultra_complete_sqlite_boundary"
_ACCEPTED_FIELDS = ("activity", "recent_spans", "revision", "epoch", "_completed", "_lease", "_requests")
_WORKING_GUARD = "prepaid-live-host-settlement"
_CAPTURE_GUARD = "prepaid-live-host-accepted-capture"
_EXTRA_FIELDS = ("messages", "traces", "connected_runtime_adoption", "connected_pending_ingestions", "connected_executions")


class UltraLiveHostRecoveryRequired(RuntimeError):
    def __init__(self, owner, cause=None):
        self.retirement_owner, self.recovery_owner, self.operation_error = owner, owner, cause
        self.committed, self.fields_rewound = owner.restored or owner.accepted, owner.fields_rewound
        super().__init__("native live host retains prepaid " + ("SQL-only recovery" if owner.fields_rewound else "source rollback"))


def _clone(value):
    from .ultra_complete_state import _copy
    return _copy(value)


def _file(path):
    before = path.lstat(); _regular(before)
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    digest = hashlib.sha256()
    try:
        if identity(os.fstat(descriptor)) != identity(before): raise ValueError("live SQL source changed before open")
        while True:
            data = os.read(descriptor, 8192)
            if not data: break
            digest.update(data)
        if identity(os.fstat(descriptor)) != identity(before) or identity(path.lstat()) != identity(before):
            raise ValueError("live SQL source changed while hashing its bounded beforeimage")
    finally: os.close(descriptor)
    return identity(before), digest.digest()


def _database_files(path):
    return tuple((suffix, _file(Path(str(path) + suffix))) for suffix in ("", "-wal", "-journal")
        if Path(str(path) + suffix).exists())


def _connect(path, *, readonly=False):
    if readonly:
        connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.0, isolation_level=None)
        connection.execute("PRAGMA query_only=ON")
    else: connection = sqlite3.connect(str(path), timeout=0.0, isolation_level=None)
    connection.execute("PRAGMA cache_size=-256")
    connection.execute("PRAGMA mmap_size=0")
    connection.execute("PRAGMA busy_timeout=0")
    return connection


def _host_aliases(brain, host):
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_complete_state import UltraCompleteState
    from .ultra_connected_complete import UltraConnectedCompleteState
    actual = brain.__dict__.get("_ultra_native_host")
    if (type(host) is not UltraNativeBrainHost or host._closed or host.result is None or host.result._closed
            or type(actual) not in (UltraNativeBrainHost, UltraConnectedBrainHost)
            or (actual is not host and (type(actual) is not UltraConnectedBrainHost or actual.bridge_host is not host))
            or actual._closed or actual.result._closed or brain.resource_policy is not host.resources.policy
            or brain.memory is not actual.result.module.memory
            or any(getattr(brain, name, None) is not getattr(actual.result.module, name) for name in MODULE_NAMES)):
        raise ValueError("live host snapshot needs the existing exact six-root Single/bridge brain aliases")
    owner = brain.__dict__.get("_ultra_complete_state_owner")
    if (type(owner) not in (UltraCompleteState, UltraConnectedCompleteState) or owner.brain is not brain
            or owner.host is not actual or owner._closed):
        raise ValueError("live host snapshot needs its actual already-owned complete checkpoint lifetime")
    return actual, owner


def _fields(brain):
    from .ultra_complete_state import _SOURCE_FIELDS
    return {name: brain.__dict__[name] for name in (*_SOURCE_FIELDS, *_EXTRA_FIELDS) if name in brain.__dict__}


def _clock_raw(brain):
    clock = brain.__dict__.get("activity_clock")
    if type(clock) is not ActivityClock: raise ValueError("live host needs its actual active-time clock")
    return clock, clock._elapsed, clock._paused, clock._anchor, clock._clock


def _accepted_signature(owner, *, guarded=False, capturing=False, device_read=None):
    if owner is None: return None
    if (type(owner) is not UltraWorkingContinuation or owner._closed
            or owner._phase is not None and owner._phase != (_WORKING_GUARD if guarded else _CAPTURE_GUARD if capturing else None)):
        raise ValueError("live host accepted state is not at its existing quiescent boundary")
    requests = tuple((id(value), value._closed, None if value._closed else value.record()) for value in owner._requests)
    return owner._signature(device_read=device_read), owner._completed, requests


def _tensor_header(value):
    if type(value)is not torch.Tensor:raise ValueError("live host source contains a foreign Tensor")
    if value.device.type=="cpu":return _tensor_digest(value,8192)
    from .ultra_device_tensor_state import _descriptor
    return id(value),_descriptor(value)[1]


def _source_leaves(record):
    from .ultra_host_activity_state import host_tensor_leaves
    values=host_tensor_leaves(record.brain,record.host)
    if any(value.device.type!="cpu"and(value.requires_grad or value.grad_fn is not None or value.ndim>8)
            for _path,value in values):
        raise ValueError("live GPU host activity must retain the same nondifferentiable bounded source schema")
    if record.accepted is not None:values+=tuple(accepted_working_tensor_leaves(record.accepted))
    return values


def _header_update(digest,value,depth=0):
    """Private in-memory header framing, never a persisted JSON protocol.

    Visit borrowed containers directly and encode at most4096 characters at
    once. JSONEncoder.iterencode alone still allocates an entire long string
    token, while canonical()/repr() can copy the entire unadmitted history.
    """
    if depth>96:raise ValueError("live source header metadata nesting exceeds its closed bound")
    kind=type(value)
    if value is None:digest.update(b"n")
    elif kind is bool:digest.update(b"b1"if value else b"b0")
    elif kind in(int,float):
        if kind is int and not -(1<<64)<value<(1<<64):raise ValueError("live source header integer exceeds its typed range")
        if kind is float and not math.isfinite(value):raise ValueError("live source header contains a nonfinite number")
        encoded=repr(value).encode("ascii")
        digest.update((b"i"if kind is int else b"f")+len(encoded).to_bytes(8,"little"));digest.update(encoded)
    elif kind is str:
        digest.update(b"s"+len(value).to_bytes(8,"little"))
        for start in range(0,len(value),4096):digest.update(value[start:start+4096].encode("utf-8"))
    elif kind is bytes:
        digest.update(b"y"+len(value).to_bytes(8,"little"))
        view=memoryview(value)
        for start in range(0,len(view),16384):digest.update(view[start:start+16384])
    elif kind in(tuple,list,dict):
        digest.update((b"t"if kind is tuple else b"l"if kind is list else b"d")+len(value).to_bytes(8,"little"))
        if kind is dict:
            for key,item in value.items():_header_update(digest,key,depth+1);_header_update(digest,item,depth+1)
        else:
            for item in value:_header_update(digest,item,depth+1)
    else:raise ValueError("live source header cannot invoke custom metadata serialization")


def _header_digest(value):
    digest=hashlib.sha256();_header_update(digest,value);return digest.digest()


def _accepted_header(accepted):
    if accepted is None:return None
    activity=accepted.activity;digest=hashlib.sha256()
    _header_update(digest,(id(accepted),accepted.revision,accepted.epoch,accepted.recent_spans,accepted._completed))
    _header_update(digest,None if activity is None else(id(activity),activity._revision,activity.invocation_id,
        activity.branch_id,activity.source_prefix,activity.source_namespace,activity.pending,len(activity.sessions)))
    if activity is not None:
        for key,session in activity.sessions.items():
            _header_update(digest,(key,session.cursor._signature(),session.cursor.steps,session.frontier,
                session.exact_ids,session.observation_ids,session.internal_cycle,session.cycle_origin,
                session.history.keys,None if session.history.sequence is None else
                    (id(session.history.sequence),session.history.sequence.length,session.history.sequence.pages)))
    _header_update(digest,len(accepted._requests))
    for value in accepted._requests:_header_update(digest,(id(value),value._closed,None if value._closed else value.record()))
    return digest.digest()


def _config_header(config):
    # OmniConfig.to_dict uses dataclasses.asdict: that recursively copies
    # the entire descriptor before this header's first admission. Borrow
    # the exact existing DATA instead, with the SAME public exclusions and
    # memory-recipe normalization but no descendant copies.
    from .config import OmniConfig, _DEPRECATED_BETA_CONTROL_FIELDS
    if type(config)is not OmniConfig:raise ValueError("live source header needs its actual OmniConfig DATA")
    digest=hashlib.sha256()
    for name in OmniConfig.__dataclass_fields__:
        value=getattr(config,name)
        if(name in _DEPRECATED_BETA_CONTROL_FIELDS or name=="long_term_threshold"
                or name in("native_architecture","device_resource_settings","working_attention_scratch_budget_bytes")and value is None
                or name=="storage_pool_bytes"and value==0):continue
        if name=="memory_recipe"and value in("human","human-consolidation"):value="adaptive-retention"
        _header_update(digest,(name,value))
    return digest.digest()


def _source_header(record):
    """Callback-free pre-admission metadata; NEVER a GPU byte-source grant."""
    brain,host=record.brain,record.host
    _host_aliases(brain,host);_controls(brain)
    lifecycle,data=_lifecycle(brain)
    return(tuple((path,_tensor_header(value))for path,value in _source_leaves(record)),id(lifecycle),
        _header_digest((data,brain.workspace_items,_fields(brain),brain.recent_token_activity.spans,
            _config_header(brain.config))),_accepted_header(record.accepted),_clock_raw(brain),id(host.result.registry_domain.generator),
        _tensor_digest(_generator(host.result.registry_domain.generator),8192)[2],host.backend.committed_counter,
        _tensor_digest(host.backend.private_rng_state(),8192)[2],
        tuple((name,id(owner),str(owner.path),_database_files(owner.path))for name,owner in record.sql))


@contextmanager
def _device_read(record):
    gpu=tuple((path,value)for path,value in _source_leaves(record)if value.device.type!="cpu")
    if not gpu:
        yield None
        return
    from .ultra_app_activity import native_activity_scope
    from .ultra_device_activity import current_device_activity
    from .ultra_device_tensor_state import UltraDeviceTensorFamily
    family=UltraDeviceTensorFamily(record.host.resources.hooks(),gpu,chunk_bytes=8192)
    current=current_device_activity()
    scope=(nullcontext(current)if current is not None and current.allocator is record.host.resources.device_allocator()
        else native_activity_scope(record.brain))
    with scope:
        record.device_reads.append(family)  # BEFORE this family's first entry/admission, after actual scope validation.
        try:
            with family,family.validation_window():yield family
        finally:
            if family._closed:record.device_reads.remove(family)


def _signature(record):
    gpu=any(value.device.type!="cpu"for _path,value in _source_leaves(record))
    before=_source_header(record)if gpu else None
    with _device_read(record)as reader:result=_signature_read(record,reader)
    if gpu and _source_header(record)!=before:
        raise ValueError("live device source changed across its actual read/retirement callbacks")
    return result


def _rollback_signature(record):
    # Recovery publishes already-prepaid, frozen original GPU copies. The
    # CURRENT slots are a metadata CAS under all actual restore gates; it
    # must not allocate/read GPU workspaces or request new quota on Stop.
    return(_source_header(record)if any(value.device.type!="cpu"for _path,value in _source_leaves(record))else _signature(record))


def _freeze_candidates(record,values):
    gpu=tuple(value for value in values if value.device.type!="cpu")
    if gpu:
        record.candidate_fences.enter_context(record.host.resources.device_allocator().read_fence(gpu))


def _signature_read(record,device_read):
    from .ultra_live_clock import live_clock_identity_signature
    brain, host = record.brain, record.host
    _host_aliases(brain, host); _controls(brain)
    lifecycle, lifecycle_record = _lifecycle(brain)
    tensors = (brain.liquid_state, *brain.working_memory, *lifecycle.afterimage_vectors,
        *(getattr(brain, name) for name in _CACHES if getattr(brain, name) is not None))
    if any(type(value)is not torch.Tensor for value in tensors):raise ValueError("connected live host has a foreign Tensor source")
    if device_read is not None:device_read.assert_closure(tuple((path,value)for path,value in _source_leaves(record)if value.device.type!="cpu"))
    recent = brain.recent_token_activity
    if type(recent) is not RecentTokenActivity: raise ValueError("live host recent source metadata is not its exact owner")
    recent._validate_alignment(brain.recent_token_context)
    return (tuple(_tensor_digest(value,8192,device_read=device_read)for value in tensors), id(lifecycle),
        hashlib.sha256(canonical([lifecycle_record, brain.workspace_items, _fields(brain), recent.spans, brain.config.to_dict()])).digest(),
        _clock_raw(brain), id(host.result.registry_domain.generator),
        _tensor_digest(_generator(host.result.registry_domain.generator), 8192)[2],
        host.backend.committed_counter, _tensor_digest(host.backend.private_rng_state(), 8192)[2],
        _accepted_signature(record.accepted, guarded=record.settlement_guarded,capturing=record.capture_guarded,device_read=device_read),
        tuple((name, id(owner), str(owner.path), _database_files(owner.path)) for name, owner in record.sql),
        live_clock_identity_signature(brain))


class _Record:
    def __init__(self, brain, host):
        self.brain, self.host = brain, host
        self.actual_host, self.checkpoint = _host_aliases(brain, host)
        self.accepted = brain.__dict__.get("_ultra_working_continuation")
        if self.accepted is not None and (type(self.accepted) is not UltraWorkingContinuation or self.accepted.root() is not brain.decoder):
            raise ValueError("live host accepted owner is foreign to this same decoder")
        if type(brain.replay) is not DurableReplayBuffer or type(brain.paged_working_memory) is not PagedWorkingMemory or type(brain.conversation) is not NeuralConversationLedger:
            raise ValueError("live host history requires its actual replay, working and conversation owners")
        if brain.conversation.connection.in_transaction: raise ValueError("live conversation has an unfinished SQLite transaction")
        self.sql = (("replay", brain.replay), ("working", brain.paged_working_memory), ("conversation", brain.conversation))
        if any(owner.path.is_symlink() or not owner.path.is_file() or brain.engine_path not in owner.path.parents for _name, owner in self.sql):
            raise ValueError("live SQL histories escape the actual isolated brain engine")
        self.settlement_guarded, self.capture_guarded = False, False
        self.device_reads=[]
        self.candidate_fences=ExitStack()
        self.before_header=_source_header(self)
        self.before=(None if any(value.device.type!="cpu"for _path,value in _source_leaves(self))else _signature(self))
        self.after, self.absent, self.host_lease = None, None, None
        self.growth, self.constructor, self.accepted_after = None, None, None
        self.accepted_lease, self.accepted_activity = None, None
        self.sql_backups, self.retired = [], []
        self.readers = []
        self.cleanup_started, self.cleanup_done = False, False


class _SqlBefore:
    def __init__(self, snapshot, record, kind, owner, ordinal):
        self.snapshot, self.record, self.kind, self.owner = snapshot, record, kind, owner
        self.path = snapshot.directory / (str(ordinal) + "-" + kind + ".sqlite3")
        self.source = self.destination = self.lease = self.ram = None
        self.journals, self.seal, self.finished = [], None, False
        self.destination_owned = True
        self.public_connection = owner.connection if kind == "conversation" else None

    def capture(self):
        snapshot, owner = self.snapshot, self.owner
        self.source = _connect(owner.path, readonly=True)
        self.source.execute("BEGIN")
        page_size = int(self.source.execute("PRAGMA page_size").fetchone()[0])
        pages = int(self.source.execute("PRAGMA page_count").fetchone()[0])
        if not 512 <= page_size <= 65536 or pages < 1: raise ValueError("live SQL beforeimage geometry is invalid")
        self.ram = snapshot.resources.acquire(1024 * 1024 + 16 * page_size,
            "Ultra prepaid live SQL source and recovery pager caches")
        self.lease = snapshot.policy.reserve_spill(page_size * pages + 65536,
            "Ultra live SQL exact private beforeimage")
        self.lease.bind_path(self.path)
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        os.close(descriptor)
        target = _connect(self.path)
        try:
            self.source.backup(target, pages=16)
            if target.execute("PRAGMA quick_check").fetchone()[0] != "ok": raise ValueError("live SQL beforeimage is corrupt")
        finally: target.close()
        self.lease.commit(path=self.path)
        self.seal = _file(self.path)
        self.source.close(); self.source = _connect(self.path, readonly=True)
        self.destination = _connect(owner.path)
        for suffix, size in (("-journal", page_size * pages + 262144), ("-wal", page_size * pages + 262144), ("-shm", 65536)):
            lease = snapshot.policy.reserve_spill(size, "Ultra prepaid live SQL recovery journal " + self.kind + suffix)
            self.journals.append(lease)
            lease.bind_path(Path(str(owner.path) + suffix))

    def restore(self):
        if self.finished: return
        if self.seal is None or _file(self.path) != self.seal:
            raise ValueError("prepaid SQL recovery lost its exact immutable beforeimage")
        if self.kind == "conversation" and self.owner.connection is not self.public_connection:
            raise ValueError("prepaid conversation recovery cannot replace another live connection")
        if self.destination.in_transaction: self.destination.execute("ROLLBACK")
        self.source.backup(self.destination, pages=16)
        if self.destination.execute("PRAGMA quick_check").fetchone()[0] != "ok" or _file(self.path) != self.seal:
            raise ValueError("prepaid SQL recovery did not retain exact valid source bytes")
        self.finished = True

    def close(self):
        if self.source is not None: self.source.close(); self.source = None
        if self.destination is not None and self.destination_owned: self.destination.close()
        self.destination = None
        while self.journals: self.journals[-1].release(); self.journals.pop()
        if self.lease is not None: self.lease.release(); self.lease = None
        if self.ram is not None: self.ram.release(); self.ram = None
        # Successful source acceptance has no failed recovery evidence to
        # preserve. Only this exact private, SHA-checked file is disposable.
        if self.snapshot.accepted and self.seal is not None and self.path.exists():
            if _file(self.path) != self.seal: raise ValueError("private SQL cleanup file changed; retain it for inspection")
            self.path.unlink()


@dataclass
class _LivePublication:
    snapshot: object
    receipts: dict
    records: tuple
    applied: bool = False

    def apply(self):
        snapshot = self.snapshot
        snapshot._receipts(self.receipts, "restore")
        self.applied = True
        for record, before, absent, accepted_before, old_lease, old_rng, old_backend, old_clock, old_baseline in self.records:
            target = record.brain.__dict__
            for name in record.absent: target.pop(name, None)
            target.update(record.after)
            record.host.result.registry_domain.__dict__["generator"] = record.growth
            record.host.backend.__dict__["_committed"] = record.constructor
            clock, elapsed, paused, anchor, clock_fn = record.clock
            clock.__dict__.update(_elapsed=elapsed, _paused=paused, _anchor=anchor, _clock=clock_fn)
            target["activity_clock"] = clock
            record.brain.paged_working_memory.__dict__["_activity_baseline"] = record.baseline
            record.checkpoint.__dict__["_resident_activity_lease"] = record.host_lease
            if record.accepted is not None:
                record.accepted.__dict__.update(record.accepted_after)
        for clock in snapshot.clock_journals: clock.apply()
        snapshot.fields_rewound = True

    def rollback(self):
        if not self.applied: return
        if self.snapshot._sql_index: raise RuntimeError("SQL-only recovery cannot reapply an old host publication")
        for clock in reversed(self.snapshot.clock_journals): clock.rollback()
        for record, before, absent, accepted_before, old_lease, old_rng, old_backend, old_clock, old_baseline in reversed(self.records):
            target = record.brain.__dict__
            for name in absent: target.pop(name, None)
            target.update(before)
            record.host.result.registry_domain.__dict__["generator"] = old_rng
            record.host.backend.__dict__["_committed"] = old_backend
            clock, elapsed, paused, anchor, clock_fn = old_clock
            clock.__dict__.update(_elapsed=elapsed, _paused=paused, _anchor=anchor, _clock=clock_fn)
            target["activity_clock"] = clock
            record.brain.paged_working_memory.__dict__["_activity_baseline"] = old_baseline
            record.checkpoint.__dict__["_resident_activity_lease"] = old_lease
            if record.accepted is not None: record.accepted.__dict__.update(accepted_before)
        self.applied, self.snapshot.fields_rewound = False, False


class UltraLiveHostSnapshot:
    """Closed, prepaid same-object participant for native inherited replies."""
    def __init__(self, pairs, *, domains, resources, directory):
        pairs, domains = tuple(pairs), tuple(domains)
        if not pairs or len({id(brain) for brain, _host in pairs}) != len(pairs):
            raise ValueError("live host participant requires unique actual private brain shells")
        self.records = tuple(_Record(brain, host) for brain, host in pairs)
        root_host = self.records[-1].actual_host
        self.policy = root_host.resources.policy
        if (type(resources) is not ResourceHooks or resources != root_host.resources.hooks()
                or any(record.host.resources.policy is not self.policy for record in self.records)):
            raise ValueError("live host participant cannot invent another RCC authority")
        actual = {id(value): value for record in self.records for value in
            getattr(record.actual_host.result.registry_domain, "domains", (record.actual_host.result.registry_domain,))}
        if len({id(value) for value in domains}) != len(domains) or set(actual) != {id(value) for value in domains}:
            raise ValueError("live host participant must use the exact complete native execution domains")
        self.domains = tuple(actual[key] for key in sorted(actual))
        self.resources, self.directory = resources, Path(directory).absolute()
        _safe_ancestors(self.directory.parent)
        if pairs[-1][0]._live_paging_cache_directory not in self.directory.parents:
            raise ValueError("live host beforeimages need their actual root-owned private cache path")
        self._key, self.thread, self.closed = _KEY, threading.get_ident(), False
        self._prepared, self._captured, self._active = False, False, False
        self.accepted, self.restored, self.fields_rewound = False, False, False
        self._guards, self._lease, self._plan, self._sql_index = [], None, None, 0
        self._settlement, self._plan_source = False, None
        self._clock_capture_scopes, self.clock_journals = ExitStack(), []
        self._accepted_capture_scopes = ExitStack()

    def _require(self):
        if self._key is not _KEY or self.closed or self.thread != threading.get_ident():
            raise RuntimeError("live host beforeimage is closed, foreign or on another thread")

    def _receipts(self, receipts, kind):
        self._require()
        if type(receipts) is not dict: raise ValueError("live host recovery needs exact per-domain execution receipts")
        for domain in self.domains: domain._execution_gate.validate_receipt(receipts.get(id(domain)), kind)

    def _validate_original(self):
        for record in self.records:
            if record.before is None:
                if _source_header(record)!=record.before_header:raise ValueError("live host source changed before its first admitted GPU read")
                before=_signature(record)
                if _source_header(record)!=record.before_header:raise ValueError("live host source changed during its first admitted GPU read")
                record.before=before
            elif _signature(record) != record.before: raise ValueError("live host/SQL/accepted source changed during prepaid capture")
        for journal in self.clock_journals: journal.validate_original()

    def prepare_accepted(self):
        self._require()
        if self._prepared or any(not domain._execution_gate.owns("slow") for domain in self.domains):
            raise RuntimeError("accepted beforeimages require the actual enclosing all-domain slow writers")
        for record in self.records:
            brain = record.brain
            if brain.__dict__.get(_FIELD) is not None or brain.__dict__.get(HOST_FENCE) is not None:
                raise RuntimeError("live host capture cannot reenter another source boundary")
            if any(owner.__dict__.get(_SQL_FENCE) is not None for name, owner in record.sql if name != "conversation"):
                raise RuntimeError("live SQL capture is already owned")
        try:
            # Freeze ALL real accepted owners before the first clock/metadata
            # admission can call external accounting. Detection after a public
            # replace_recent would be too late: it can retire the original
            # lease that this beforeimage has not cloned yet.
            for record in self.records:
                if record.accepted is not None:
                    self._accepted_capture_scopes.enter_context(record.accepted._transition(_CAPTURE_GUARD))
                    record.capture_guarded = True
            # All source markers precede the FIRST quota callback.
            for record in self.records:
                brain = record.brain
                brain.__dict__[_FIELD] = self; brain.__dict__[HOST_FENCE] = self
                for kind, owner in record.sql:
                    if kind == "conversation":
                        before = int(owner.connection.execute("PRAGMA query_only").fetchone()[0])
                        owner.connection.execute("PRAGMA query_only=ON")
                        self._guards.append((owner, before))
                    else: owner.__dict__[_SQL_FENCE] = self
            from .ultra_live_clock import brain_live_clock_boundary, capture_live_clock_beforeimage
            clock_sources = tuple((record, self._clock_capture_scopes.enter_context(brain_live_clock_boundary(record.brain)))
                for record in self.records)
            for record, source in clock_sources:
                try: journal = capture_live_clock_beforeimage(record.brain, source, resources=self.resources)
                except BaseException as error:
                    from .ultra_live_clock import UltraLiveClockBeforeimage
                    pending = getattr(error, "retirement_owner", None)
                    if type(pending) is UltraLiveClockBeforeimage: self.clock_journals.append(pending)
                    raise
                self.clock_journals.append(journal)
            self._lease = self.resources.acquire(2 * 1024 * 1024 + len(self.records) * 3 * 384 * 1024 + sum(metadata_bound(_fields(record.brain)) * 5
                for record in self.records), "Ultra prepaid live host source records and SQL recovery metadata")
            self._validate_original()
            for record in self.records:
                for _kind, owner in record.sql:
                    reader = _connect(owner.path, readonly=True)
                    record.readers.append(reader)
                    reader.execute("BEGIN")
                    reader.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
                # No caller/admission callback occurs between the preceding
                # check and these retained readers. Normalize only SQLite's
                # own WAL setup before the first subsequent capture callback.
                record.before = _signature(record)
            self.directory.mkdir(mode=0o700)
            for record in self.records:
                owner = record.accepted
                if owner is None: continue
                if not record.capture_guarded or owner._phase != _CAPTURE_GUARD:
                    raise ValueError("accepted source clone lost its exact pre-admission capture guard")
                record.accepted_lease = owner.resources.acquire(owner._metadata_bytes() * 2 + metadata_bound(owner._completed),
                    "Ultra prepaid original accepted source metadata")
                record.accepted_activity = None if owner.activity is None else owner.activity.fork()
                if record.accepted_activity is not None: record.accepted_activity._origin = None
                if record.accepted_activity is not None:
                    _freeze_candidates(record,tuple(value for _path,value in _activity_tensor_leaves(record.accepted_activity)))
                record.accepted_after = dict(activity=record.accepted_activity,
                    recent_spans=tuple((key, _pairs(values)) for key, values in owner.recent_spans),
                    revision=owner.revision, epoch=owner.epoch, _completed=_clone(owner._completed),
                    _lease=record.accepted_lease, _requests=[])
            self._validate_original()
            self._prepared = True
        except BaseException as operation:
            try: self.close()
            except BaseException as cleanup: raise cleanup from operation
            raise

    def install_guards(self, execution_receipts):
        self._receipts(execution_receipts, "snapshot")
        if not self._prepared or self._captured: raise RuntimeError("live host capture has no prepared accepted source")
        if any(record.brain.__dict__.get(_FIELD) is not self or record.brain.__dict__.get(HOST_FENCE) is not self for record in self.records):
            raise ValueError("live host lost its exact pre-admission capture guards")

    def capture_fenced(self, execution_receipts):
        self.install_guards(execution_receipts)
        self._validate_original()
        from .ultra_complete_state import _SOURCE_FIELDS
        names = (*_SOURCE_FIELDS, *_EXTRA_FIELDS)
        for ordinal, record in enumerate(self.records):
            brain, host = record.brain, record.host
            lifecycle, data = _lifecycle(brain)
            tensors = (brain.liquid_state, *brain.working_memory, *lifecycle.afterimage_vectors,
                *(getattr(brain, name) for name in _CACHES if getattr(brain, name) is not None))
            # Actual GPU clones carry their own existing native storage/RAM
            # leases. This host grant owns only CPU copies and metadata.
            size = sum(_tensor(value)for value in tensors if value.device.type=="cpu") + metadata_bound([data, brain.workspace_items, _fields(brain)]) * 4 + 262144
            record.host_lease = self.resources.acquire(size, "Ultra prepaid final live host fields and private RNG")
            after = _clone(_fields(brain))
            after.update(liquid_state=brain.liquid_state.clone(), working_memory=[value.clone() for value in brain.working_memory],
                workspace_items=_clone(brain.workspace_items), memory_lifecycle=type(lifecycle)(**_clone(data),
                    afterimage_vectors=[value.clone() for value in lifecycle.afterimage_vectors]),
                recent_token_activity=RecentTokenActivity(_clone(brain.recent_token_activity.spans)))
            for name in _CACHES:
                value = getattr(brain, name)
                after[name] = None if value is None else value.clone()
            record.after, record.absent = after, frozenset(name for name in names if name not in after)
            _freeze_candidates(record,(after["liquid_state"],*after["working_memory"],*after["memory_lifecycle"].afterimage_vectors,
                *(after[name]for name in _CACHES if after[name]is not None)))
            record.clock = _clock_raw(brain)
            record.baseline = _clone(brain.paged_working_memory._activity_baseline)
            record.growth = torch.Generator(device="cpu")
            record.growth.set_state(_generator(host.result.registry_domain.generator))
            record.constructor = (host.backend.committed_counter, host.backend.private_rng_state())
            for kind, owner in record.sql:
                backup = _SqlBefore(self, record, kind, owner, ordinal)
                record.sql_backups.append(backup)
                backup.capture()
        self._validate_original()
        self._captured = True

    def _remove_capture_guards(self):
        for record in self.records:
            while record.readers:
                record.readers[-1].close(); record.readers.pop()
        while self._guards:
            owner, before = self._guards[-1]
            owner.connection.execute("PRAGMA query_only=" + str(before))
            self._guards.pop()
        for record in self.records:
            if record.brain.__dict__.get(HOST_FENCE) is self: record.brain.__dict__.pop(HOST_FENCE)
            for kind, owner in record.sql:
                if kind != "conversation" and owner.__dict__.get(_SQL_FENCE) is self: owner.__dict__.pop(_SQL_FENCE)

    def _install_settlement_guards(self):
        """No admission/user callback while every public host store freezes."""
        if self._settlement: return
        for journal in self.clock_journals: journal.install_guards()
        for record in self.records:
            _host_aliases(record.brain, record.host)
            if record.brain.__dict__.get(HOST_FENCE) not in (None, self):
                raise RuntimeError("another exact host boundary must retire before live recovery")
            owner = record.accepted
            if owner is not None and (owner._closed or owner._phase is not None):
                raise RuntimeError("live recovery must await the actual accepted-owner transition")
            for kind, sql in record.sql:
                if kind != "conversation" and sql.__dict__.get(_SQL_FENCE) not in (None, self):
                    raise RuntimeError("another exact SQL boundary still owns live recovery")
        for record in self.records:
            record.brain.__dict__[HOST_FENCE] = self
            if record.accepted is not None: record.accepted.__dict__["_phase"] = _WORKING_GUARD
            record.settlement_guarded = True
            for kind, owner in record.sql:
                if kind == "conversation":
                    # A failed append's unfinished transaction is not a new
                    # committed history. Dispose it before the private backup
                    # writer restores the complete admitted database.
                    if owner.connection.in_transaction: owner.connection.execute("ROLLBACK")
                    before = int(owner.connection.execute("PRAGMA query_only").fetchone()[0])
                    owner.connection.execute("PRAGMA query_only=ON")
                    self._guards.append((owner, before))
                else: owner.__dict__[_SQL_FENCE] = self
        self._settlement = True

    def _remove_settlement_guards(self):
        self._remove_capture_guards()
        for record in self.records:
            if record.accepted is not None and record.accepted._phase == _WORKING_GUARD:
                record.accepted.__dict__["_phase"] = None
            record.settlement_guarded = False
        self._settlement = False

    def activate(self):
        self._require()
        if not self._captured or self._active: raise RuntimeError("live host beforeimage was not captured exactly once")
        self._validate_original()
        self._clock_capture_scopes.close()
        self._validate_original()
        self._accepted_capture_scopes.close()
        for record in self.records: record.capture_guarded = False
        self._remove_capture_guards()
        self._active = True

    def owned_activity_ids(self):
        self._require()
        if not self._captured or not self._active:
            raise RuntimeError("live beforeimage activities are not admitted to a publishing source")
        return frozenset(id(record.accepted_activity) for record in self.records
            if record.accepted_activity is not None and not record.accepted_activity._closed)

    def publication_plan(self, execution_receipts):
        self._receipts(execution_receipts, "restore")
        if not self._active or self.fields_rewound or self.restored or self.accepted:
            raise RuntimeError("live host recovery publication is one-shot")
        for journal in self.clock_journals: journal.prepare_publication()
        if self._plan is not None:
            if self._plan.applied or tuple(_rollback_signature(record)for record in self.records) != self._plan_source:
                raise ValueError("unpublished live host recovery source changed before its exact retry")
            self._plan.receipts = execution_receipts
            return self._plan
        records = []
        for record in self.records:
            brain, host = record.brain, record.host
            _host_aliases(brain, host)
            if brain.__dict__.get(_FIELD) is not self or brain.__dict__.get("_ultra_working_continuation") is not record.accepted:
                raise ValueError("live host recovery lost its exact original accepted owner")
            if record.accepted is not None:
                owner = record.accepted
                if owner._closed or owner._phase is not None or owner.epoch != record.accepted_after["epoch"]:
                    raise ValueError("live host recovery cannot undo Fresh attention or a working-owner transition")
                if any(not value._closed for value in owner._requests):
                    raise ValueError("dispose failed invocation context/requests before exposing original-capsule retry")
                accepted_before = {name: owner.__dict__[name] for name in _ACCEPTED_FIELDS}
            else: accepted_before = None
            names = set(record.after) | record.absent
            before = {name: brain.__dict__[name] for name in names if name in brain.__dict__}
            absent = frozenset(name for name in names if name not in brain.__dict__)
            records.append((record, before, absent, accepted_before, getattr(record.checkpoint, "_resident_activity_lease", None),
                host.result.registry_domain.generator, host.backend._committed, _clock_raw(brain), brain.paged_working_memory._activity_baseline))
        self._plan = _LivePublication(self, execution_receipts, tuple(records))
        self._install_settlement_guards()
        self._plan_source = tuple(_rollback_signature(record)for record in self.records)
        return self._plan

    def finish_recovery(self, execution_receipts):
        self._receipts(execution_receipts, "restore")
        if not self.fields_rewound or self.accepted: raise RuntimeError("SQL recovery must follow the actual callback-free host publication")
        for journal in self.clock_journals: journal.validate_original()
        backups = tuple(value for record in self.records for value in record.sql_backups)
        while self._sql_index < len(backups):
            backups[self._sql_index].restore()
            self._sql_index += 1
        self.restored = True
        return {"restoredSqlOwners": self._sql_index, "hostFieldsRewound": True, "newQuotaRequested": False}

    def accept(self):
        self._require()
        if not self._active or self.fields_rewound or self.accepted: raise RuntimeError("live source cannot be accepted after rollback")
        self.accepted = True
        self.retry_cleanup()

    def retry_cleanup(self):
        self._require()
        if self._active and not (self.accepted or self.restored): raise UltraLiveHostRecoveryRequired(self)
        with ExitStack() as execution:
            for domain in self.domains:
                if not any(domain._execution_gate.owns(kind) for kind in ("slow", "restore", "snapshot")):
                    execution.enter_context(domain._execution_gate.exclusive("snapshot"))
            self._cleanup_settled()

    def _cleanup_settled(self):
        try:
            self._clock_capture_scopes.close()
            self._accepted_capture_scopes.close()
            for record in self.records: record.capture_guarded = False
            if not self._settlement:
                self._remove_capture_guards()
                self._install_settlement_guards()
            for record in self.records:
                record.candidate_fences.close()  # Only settled/capture-refused cleanup reaches this point.
                while record.device_reads:
                    record.device_reads[-1].retry_cleanup();record.device_reads.pop()
                if self.restored:
                    # The new live host and accepted owner now own the staged
                    # leases. Retire only the displaced, previously live data.
                    if not record.cleanup_started:
                        entry = next(value for value in self._plan.records if value[0] is record)
                        old_activity = None if entry[3] is None else entry[3]["activity"]
                        old_accepted_lease = None if entry[3] is None else entry[3]["_lease"]
                        record.retired = [(old_activity, "close"), (old_accepted_lease, "release"), (entry[4], "release")]
                        # Publication rollback is no longer legal after SQL
                        # recovery. Withdraw displaced CPU references before
                        # retiring their admission; a lost ACK retains the
                        # exact remaining retirement list, not a new plan.
                        entry[1].clear()
                        if entry[3] is not None: entry[3].clear()
                        record.host_lease = record.accepted_lease = record.accepted_activity = None
                        record.cleanup_started = True
                    while record.retired:
                        value, method = record.retired[0]
                        if value is not None: getattr(value, method)()
                        record.retired.pop(0)
                    record.cleanup_done = True
                else:
                    if record.accepted_activity is not None: record.accepted_activity.close(); record.accepted_activity = None
                    if record.accepted_lease is not None: record.accepted_lease.release(); record.accepted_lease = None
                    record.after = record.accepted_after = None
                    if record.host_lease is not None: record.host_lease.release(); record.host_lease = None
                while record.sql_backups: record.sql_backups[-1].close(); record.sql_backups.pop()
                if record.brain.__dict__.get(_FIELD) is self: record.brain.__dict__.pop(_FIELD)
                record.before = record.after = record.accepted_after = None
                record.growth = record.constructor = record.baseline = None
            self._plan = None
            if self._lease is not None: self._lease.release(); self._lease = None
            while self.clock_journals:
                self.clock_journals[-1].close(restored=self.restored); self.clock_journals.pop()
            self._remove_settlement_guards()
        except BaseException as cause: raise UltraLiveHostRecoveryRequired(self, cause) from cause

    def close(self):
        if self.closed: return
        self.retry_cleanup()
        self.closed = True
        # An expired cleanup receipt must not pin the model/private children.
        self.records, self.domains = (), ()
        self.policy = self.resources = self._plan_source = None
        self._clock_capture_scopes = None
        self._accepted_capture_scopes = None


__all__ = ["UltraLiveHostSnapshot", "UltraLiveHostRecoveryRequired"]
