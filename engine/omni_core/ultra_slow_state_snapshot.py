"""Typed slow integrity for explicit Ultra native modules and append growth.

This is groundwork, not an enabled AdaptiveBrain dispatch. Ordinary slow
snapshots and their four existing tiers are untouched. A future host dispatch
must enter its actual slow execution boundary before permitting slow growth.
The owned domain topology anchor retains append-only expert/depth maps and
charged lifetime prefixes. No fake quiescent assertion is supplied.

The caller chooses the exact slow module scope after fast experience admission.
Fast substrate/replay/working-memory objects are never copied or rolled back.
Neural owners, typed slow controls, module training flags and private factory
growth generators publish together. Process Torch/CUDA/MPS RNG is never read,
restored or reset. There is no arbitrary optimizer/control pickle executor.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import inspect
import math
import re
import threading
import weakref
from typing import Protocol

import torch
from torch import nn

from . import ultra_native_neural_state as neural
from .ultra_native_factory import UltraRegistryDomain, REGISTRY_DOMAIN
from .ultra_native_topology import UltraDomainTopologyAnchor
from .ultra_native_fingerprint import ultra_native_checksum
from .optimizers import PackedOnlyOptimizer
from .recent_token_activity import RecentTokenActivity
from .slow_state_snapshot import _LIFETIME


FORMAT = "omni-ultra-slow-integrity"
VERSION = 1
_MAX = (1 << 63) - 1
_MAX_CPU_RNG_STATE_BYTES = 65536
_COUNT = re.compile(r"[a-z][a-z0-9_]*\Z")
_CONTEXT_COUNTS = {"tokenCount", "sensorySlots", "recentTokenCount", "freshAttentionEpoch"}
_CONTEXT_STRINGS = {"tokenHash", "recentTokenHash", "updatedAt"}
_CONTROL_FIELDS = ("_optimizer", "slow_anchors", "slow_importance", "counters", "recent_token_context",
    "recent_token_activity", "current_context", "novelty_streak", "growth_pause",
    "_optimizer_offloaded", "_optimizer_scratch_pointer")
_DEVICE_ORIGINS=weakref.WeakKeyDictionary()
_DEVICE_RESTORES=weakref.WeakKeyDictionary()
_DEVICE_RESTORE_CONTEXT=ContextVar("ultra_actual_slow_device_restore_publication",default=None)


class _SlowDeviceRestoreReceipt:
    pass


def _capture_device_origin(snapshot):
    records=neural.neural_tensor_leaves(snapshot.neural_snapshot.root)
    gpu=tuple((path,tuple(value.shape),value.dtype)for path,value in records if value.device.type!="cpu")
    if not gpu:return
    from .ultra_device_activity import require_device_activity
    activity=require_device_activity(snapshot.resources)
    host=snapshot.brain.__dict__.get("_ultra_native_host")
    if host is None or host.resources.device_allocator()is not activity.allocator:
        raise UltraSlowSnapshotError("slow GPU source has no original actual host allocator")
    _DEVICE_ORIGINS[snapshot]=(host,activity.allocator,tuple(snapshot.modules.items()),tuple(snapshot.closure.domains),gpu,
        threading.get_ident(),host._device_adapter)


@contextmanager
def _device_recovery_scope(snapshot,receipts):
    original=_DEVICE_ORIGINS.get(snapshot)
    if original is None:
        yield
        return
    host,allocator,modules,domains,_gpu,thread,adapter=original
    if(thread!=threading.get_ident()or snapshot.brain.__dict__.get("_ultra_native_host")is not host
            or tuple(snapshot.modules.items())!=modules or tuple(snapshot.closure.domains)!=domains
            or snapshot.resources.device_allocator()is not allocator or host._device_adapter is not adapter):
        raise UltraSlowSnapshotError("slow device recovery lost its original captured host/source")
    for domain in domains:domain._execution_gate.validate_receipt(receipts.get(id(domain)),"restore")
    from .ultra_device_activity import UltraDeviceActivity,current_device_activity
    current=current_device_activity()
    if current is not None and current.allocator is not allocator:
        raise UltraSlowSnapshotError("slow recovery cannot borrow a foreign device allocator")
    # This exact restore receipt, not a stale runtime-ready assertion, owns
    # only the original prepaid GPU data publication/cleanup slice.
    with(nullcontext(current)if current is not None else UltraDeviceActivity(allocator,purpose="Ultra original prepaid source recovery")):
        yield


def require_slow_device_restore_receipt(receipt,host):
    context=_DEVICE_RESTORE_CONTEXT.get()
    if context is None or context[1]is not receipt:raise UltraSlowSnapshotError("device refresh needs its actual slow publication context")
    snapshot=context[0];entry=_DEVICE_RESTORES.get(snapshot);original=_DEVICE_ORIGINS.get(snapshot)
    if(entry is None or entry[0]is not receipt or original is None or original[0]is not host
            or snapshot._prepaid_required and entry[1]is not snapshot._rewound_plan or not snapshot._busy
            or snapshot.brain.__dict__.get("_ultra_native_host")is not host
            or snapshot.resources.device_allocator()is not original[1]or host._device_adapter is not original[6]):
        raise UltraSlowSnapshotError("device refresh lost its original actual joint restore receipt")
    for domain in original[3]:domain._execution_gate.validate_receipt(entry[2].get(id(domain)),"restore")
    plan=entry[1]
    for target,_retiree,fields,epoch,_old,new in plan.neural_plan.prepared:
        if target.get("_epoch",-1)<epoch+1 or any(target.get(name)is not value for name,value in zip(fields,new)):
            raise UltraSlowSnapshotError("device restore receipt has no actual canonical field publication")
    if any(target.get("_buffers")is not new for target,_old,new in plan.neural_plan.activity):
        raise UltraSlowSnapshotError("device restore receipt lost its actual staged activity buffers")
    records=neural.neural_tensor_leaves(snapshot.neural_snapshot.root)
    gpu=tuple((path,tuple(value.shape),value.dtype)for path,value in records if value.device.type!="cpu")
    if gpu!=original[4]or any(value.device.type!="cpu"and not original[1].owns_storage(value)for _path,value in records):
        raise UltraSlowSnapshotError("device restore changed the original placed source geometry/ownership")
    return original[1]


def _acknowledge_device_restore(snapshot,receipts,plan=None):
    frame=inspect.currentframe()
    try:
        caller=None if frame is None else frame.f_back
        if(caller is None or caller.f_locals.get("self")is not snapshot or caller.f_code not in
                (UltraSlowStateSnapshot._restore_prepaid.__code__,UltraSlowStateSnapshot.restore.__code__)):
            raise UltraSlowSnapshotError("device acknowledgement needs its actual original restore call")
    finally:del frame
    original=_DEVICE_ORIGINS.get(snapshot)
    if original is None:return
    plan=snapshot._rewound_plan if plan is None else plan
    entry=_DEVICE_RESTORES.get(snapshot)
    receipt=_SlowDeviceRestoreReceipt()if entry is None else entry[0]
    if entry is not None and entry[1]is not plan:
        raise UltraSlowSnapshotError("device restore cannot select another joint publication")
    _DEVICE_RESTORES[snapshot]=(receipt,plan,receipts)
    token=_DEVICE_RESTORE_CONTEXT.set((snapshot,receipt))
    try:
        host=original[0];allocator=require_slow_device_restore_receipt(receipt,host)
        from .ultra_connected_host import UltraConnectedBrainHost
        if type(host)is UltraConnectedBrainHost:host._device_adapter.acknowledge_slow_restore(receipt)
        else:
            adapter=host._device_adapter
            if adapter is None or adapter.host is not host or adapter.allocator is not allocator or host.result.registry_domain._device_adapter is not adapter:
                raise UltraSlowSnapshotError("single device recovery lost its actual prepared adapter")
            adapter._prepared_registry_revision=host.result.registry_domain.mutation_revision
    finally:_DEVICE_RESTORE_CONTEXT.reset(token)


class UltraSlowSnapshotError(ValueError): pass


class UltraSlowTopologyAnchor(Protocol):
    """Documentation of the exact trusted domain implementation's surface.

    capture(domain, scope) must retain original ModuleList/module maps, every
    actual owner-family registry, lifetime lease boundaries, and private RNG.
    stage_restore(anchor, expected_live_boundary) must pre-admit a complete
    rollback candidate including retired replacement-registry leases, without
    truncating modules or resetting canonical state. joint_publish_plan must
    return closed repository-owned field records for the SAME callback-free
    neural/control publication. Its restoration epoch stays monotonic and
    leases removed by rollback retire outside the window with typed retry.
    UltraDomainTopologyAnchor implements this surface. Caller-supplied plugins
    are not accepted. Parent adoption and the real execution gate are mandatory.
    """
    def capture(self, domain, scope): ...
    def stage_restore(self, anchor, expected_live_boundary): ...
    def joint_publish_plan(self, staged): ...


def required_domain_anchor_api():
    return {"capture": "retain original maps, all owner families, private RNG and lease boundaries",
        "stage_restore": "admit complete rollback without canonical mutation; CAS expected live boundary",
        "joint_publish_plan": "closed field records in the neural/control publication; monotonic epoch",
        "retirement": "retained replacement registry/removed-owner leases; retry outside publication",
        "hostGate": "actual execution gate, not a synthetic quiescent_growth assertion",
        "implemented": True, "implementation": "UltraDomainTopologyAnchor", "newFamilyTransfersSupported": False,
        "actualBrainDispatchEnabled": False}


@contextmanager
def _slow_locked(closure, anchors, recent=None, composite=None):
    """All actual learned/activity locks, then registry metadata locks."""
    entries = {identity: (key, identity, lock) for key, identity, lock in neural._lock_entries(closure)}
    for anchor in anchors:
        parent = anchor.domain.lifetime
        for owner in (*parent.owners, *parent.recurrence_owners):
            entries[id(owner)] = ("learned:" + owner.owner_id, id(owner), owner._lock)
        for owner in (*parent.substrate_owners, *parent.cortical_owners):
            entries[id(owner)] = ("z-control:" + owner.owner_id, id(owner), owner._lock)
    if recent is not None:
        owner = recent.owner
        entries[id(owner)] = ("zz-recent:" + owner.owner_id, id(owner), owner._lock)
    with ExitStack() as locks:
        for _key, _identity, lock in sorted(entries.values(), key=lambda entry: entry[:2]): locks.enter_context(lock)
        for domain in closure.domains: locks.enter_context(domain.registry_read())
        if composite is not None: locks.enter_context(composite.locked())
        yield


class _DomainCleanup:
    def __init__(self, domain): self.domain = domain
    def close(self): self.domain.retry_cleanup()


def _integer(value, label):
    if type(value) is not int or not 0 <= value <= _MAX:
        raise UltraSlowSnapshotError(label + " must be a nonnegative int64")
    return value


def _json(value, *, copy=False, depth=0):
    """Only the explicitly typed growth diagnostic field uses nested JSON."""
    if depth > 32: raise UltraSlowSnapshotError("growth diagnostic JSON nesting is invalid")
    kind = type(value)
    if value is None or kind in (bool, str, int): return value
    if kind is float:
        if not math.isfinite(value): raise UltraSlowSnapshotError("growth diagnostic is nonfinite")
        return value
    if kind is dict:
        if any(type(key) is not str for key in value): raise UltraSlowSnapshotError("growth diagnostic keys must be strings")
        if copy: return {key: _json(item, copy=True, depth=depth + 1) for key, item in value.items()}
        for item in value.values(): _json(item, depth=depth + 1)
        return value
    if kind in (tuple, list):
        if copy:
            values = [_json(item, copy=True, depth=depth + 1) for item in value]
            return tuple(values) if kind is tuple else values
        for item in value: _json(item, depth=depth + 1)
        return value
    raise UltraSlowSnapshotError("growth diagnostic cannot contain tensors, callbacks or arbitrary Python objects")


def _clone(value):
    kind = type(value)
    if kind is dict: return {key: _clone(item) for key, item in value.items()}
    if kind is list: return [_clone(item) for item in value]
    if kind is tuple: return tuple(_clone(item) for item in value)
    if value is None or kind in (bool, str, int, float): return value
    raise UltraSlowSnapshotError("typed slow controls cannot execute arbitrary copy behavior")


def _digest(value):
    result = hashlib.sha256()
    def visit(item):
        kind = type(item)
        if kind is dict:
            result.update(b"d" + len(item).to_bytes(8, "little"))
            for key in sorted(item): visit(key); visit(item[key])
        elif kind in (tuple, list):
            result.update((b"t" if kind is tuple else b"l") + len(item).to_bytes(8, "little"))
            for part in item: visit(part)
        else:
            encoded = repr(item).encode("utf-8")
            result.update(kind.__name__.encode("ascii") + b"\0" + len(encoded).to_bytes(8, "little") + encoded)
    visit(value)
    return result.digest()


def _metadata_size(value):
    kind = type(value)
    if kind is str: return 128 + len(value) * 4
    if kind is dict: return 256 + sum(128 + _metadata_size(key) + _metadata_size(item) for key, item in value.items())
    if kind in (tuple, list): return 128 + sum(64 + _metadata_size(item) for item in value)
    return 64


def _controls(brain):
    if (type(brain._optimizer) is not PackedOnlyOptimizer or type(brain._optimizer.state) is not dict
            or brain._optimizer.state or type(brain._optimizer.param_groups) is not list or brain._optimizer.param_groups):
        raise UltraSlowSnapshotError("Ultra slow integrity needs the exact empty packed-only optimizer, not dense/offloaded moments")
    if (brain._optimizer_offloaded is not False or brain._optimizer_scratch_pointer is not None
            or type(brain.slow_anchors) is not dict or brain.slow_anchors
            or type(brain.slow_importance) is not dict or brain.slow_importance):
        raise UltraSlowSnapshotError("Ultra slow integrity cannot silently adopt float anchors or optimizer scratch")
    if getattr(brain, "_connected_regions", None) is not None:
        from .ultra_connected_ownership import composite_domain
        if composite_domain(brain.decoder) is None or brain._connected_regions.decoder is not brain.decoder:
            raise UltraSlowSnapshotError("connected slow topology requires its exact registered native composite")
    counters = brain.counters
    if type(counters) is not dict or any(type(key) is not str or _COUNT.fullmatch(key) is None for key in counters):
        raise UltraSlowSnapshotError("slow counters must be named typed event counts")
    for value in counters.values(): _integer(value, "slow event counter")
    tokens, activity, context = brain.recent_token_context, brain.recent_token_activity, brain.current_context
    if type(tokens) is not list or type(activity) is not RecentTokenActivity or type(activity.spans) is not list:
        raise UltraSlowSnapshotError("recent slow state requires its actual typed token/activity owners")
    for value in tokens: _integer(value, "recent token ID")
    total = 0
    for span in activity.spans:
        if type(span) is not dict or set(span) != {"tokenCount", "afterimageId"}:
            raise UltraSlowSnapshotError("recent activity span has undeclared fields")
        total += _integer(span["tokenCount"], "recent activity span")
        if not span["tokenCount"] or type(span["afterimageId"]) is not str:
            raise UltraSlowSnapshotError("recent activity span binding is invalid")
    if total != len(tokens): raise UltraSlowSnapshotError("recent token/activity alignment differs")
    connected_context = getattr(brain, "_connected_regions", None) is not None
    if type(context) is not dict or not set(context) <= _CONTEXT_COUNTS | _CONTEXT_STRINGS | ({"connectedTokenOwners"} if connected_context else set()):
        raise UltraSlowSnapshotError("current slow context has undeclared fields")
    for name, value in context.items():
        if name in _CONTEXT_COUNTS: _integer(value, "current context count")
        elif name == "connectedTokenOwners":
            if (type(value) is not list or any(type(row) is not dict or set(row) != {"regionPath", "tokenCount"}
                    or type(row["regionPath"]) is not list or not row["regionPath"]
                    or any(type(part) is not str or not part or len(part.encode()) > 4096 for part in row["regionPath"])
                    or type(row["tokenCount"]) is not int or row["tokenCount"] <= 0 for row in value)
                    or sum(row["tokenCount"] for row in value) != len(tokens)):
                raise UltraSlowSnapshotError("connected recent source ownership ranges differ")
        elif type(value) is not str: raise UltraSlowSnapshotError("current context binding must be a string")
    pause = brain.growth_pause
    if pause is not None:
        if (type(pause) is not dict or set(pause) != {"reason", "readings", "estimatedGrowthBytes", "at"}
                or type(pause["reason"]) is not str or type(pause["at"]) is not str or type(pause["readings"]) is not dict):
            raise UltraSlowSnapshotError("growth-pause diagnostic has another schema")
        _integer(pause["estimatedGrowthBytes"], "growth diagnostic bytes"); _json(pause["readings"])
    return {"counters": counters, "recent_token_context": tokens,
        "recent_token_activity": {"schema": RecentTokenActivity.SCHEMA, "spans": activity.spans},
        "current_context": context, "novelty_streak": _integer(brain.novelty_streak, "novelty streak"),
        "growth_pause": pause, "optimizer": {"state": {}, "param_groups": []}, "stability": ({}, {}),
        "optimizer_was_offloaded": False, "optimizer_scratch_pointer": None}


def _training(modules):
    refs, record = {}, {}
    for name, root in modules.items():
        record[name] = {}
        for path, module in root.named_modules():
            if type(module.training) is not bool: raise UltraSlowSnapshotError("module training flags must be booleans")
            refs[id(module)] = module, module.training
            record[name][path] = module.training
    return tuple(refs.values()), record


def _generator_state(generator):
    if type(generator) is not torch.Generator or generator is torch.default_generator or generator.device.type != "cpu":
        raise UltraSlowSnapshotError("slow RNG must be an owned private CPU factory generator")
    state = generator.get_state()
    if state.dtype != torch.uint8 or state.ndim != 1 or not 1 <= state.numel() <= _MAX_CPU_RNG_STATE_BYTES:
        raise UltraSlowSnapshotError("private CPU generator state needs another typed RNG protocol")
    return state.numpy().tobytes()


def _rng(domains):
    return tuple((domain, domain.mutation_revision, _generator_state(domain.generator)) for domain in domains)


def _stage_generators(records):
    result = []
    for domain, revision, data in records:
        if type(domain) is not UltraRegistryDomain or domain.mutation_revision != revision:
            raise UltraSlowSnapshotError("slow topology changed; an actual domain rollback anchor is required")
        generator = torch.Generator(device="cpu")
        generator.set_state(torch.frombuffer(bytearray(data), dtype=torch.uint8))
        result.append((domain, generator))
    return tuple(result)


def _stage_controls(record):
    values = _clone(record)
    spans = values["recent_token_activity"]["spans"]
    activity = RecentTokenActivity(spans)
    activity._validate_alignment(values["recent_token_context"])
    return {"_optimizer": PackedOnlyOptimizer(), "slow_anchors": {}, "slow_importance": {},
        "counters": values["counters"], "recent_token_context": values["recent_token_context"],
        "recent_token_activity": activity, "current_context": values["current_context"],
        "novelty_streak": values["novelty_streak"], "growth_pause": values["growth_pause"],
        "_optimizer_offloaded": False, "_optimizer_scratch_pointer": None}


@dataclass
class _SlowPublication:
    neural_plan: object
    target: dict
    control_before: tuple
    control_after: tuple
    training_before: tuple
    training_after: tuple
    generators_before: tuple
    generators_after: tuple
    topology: tuple = ()
    recent: object = None
    composite: object = None
    memories: object = None
    live_hosts: object = None

    def apply(self):
        self.neural_plan.apply()
        for name, value in zip(_CONTROL_FIELDS, self.control_after): self.target[name] = value
        for module, value in self.training_after: module.__dict__["training"] = value
        for domain, generator in self.generators_after: domain.__dict__["generator"] = generator
        for plan in self.topology: plan.apply()
        if self.composite is not None: self.composite.apply()
        if self.recent is not None: self.recent.apply()
        if self.memories is not None: self.memories.apply()
        if self.live_hosts is not None: self.live_hosts.apply()

    def rollback(self):
        if self.live_hosts is not None: self.live_hosts.rollback()
        if self.memories is not None: self.memories.rollback()
        if self.recent is not None: self.recent.rollback()
        if self.composite is not None: self.composite.rollback()
        for plan in reversed(self.topology): plan.rollback()
        for domain, generator in self.generators_before: domain.__dict__["generator"] = generator
        for module, value in self.training_before: module.__dict__["training"] = value
        for name, value in zip(_CONTROL_FIELDS, self.control_before): self.target[name] = value
        self.neural_plan.rollback()


class UltraSlowStateSnapshot(Mapping):
    """Typed integrity with optional append rollback; no enabled host dispatch."""
    _ultra_native_slow_snapshot = True

    # Weak device journals belong to the exact snapshot, not its mapping view.
    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def __init__(self):
        self._lock, self._busy, self.closed = threading.RLock(), False, False
        self._retired, self._committed, self._error, self._receipt = [], False, None, None
        self._metadata_lease = self.neural_snapshot = None
        self.anchors, self.allow_growth = (), False
        self._execution_boundary, self._execution_thread = None, None
        self._public = {}
        self._prepaid, self._prepaid_lease = None, None
        self._prepaid_required, self._recovery_restored = False, False
        self._recovery_dependencies = []
        self.recent, self._prepaid_recent = None, None
        self.composite, self._prepaid_composite = None, None
        self.memories = None
        self.live_hosts = None
        self._rewound_plan, self._rewound_payload = None, None

    _cleanup = neural.UltraNativeNeuralState._cleanup

    @classmethod
    def capture(cls, brain, *, modules, resources=None, directory=None, disk_reserve=None, disk_allocate=None,
                disk_chunk_bytes=4 * 1024 * 1024, allow_growth=False, domain_anchor=None, prepay_restore=False,
                _fast_memories=None, _fast_hosts=None):
        if type(allow_growth) is not bool:
            raise UltraSlowSnapshotError("slow growth admission must be a boolean")
        if type(prepay_restore) is not bool:
            raise UltraSlowSnapshotError("slow recovery prepayment must be explicit")
        if domain_anchor is not None:
            raise UltraSlowSnapshotError("caller-supplied rollback plugins are unsupported; the exact owned domain creates its typed anchor")
        if type(modules) is not dict or not modules or any(type(name) is not str or not name or not isinstance(module, nn.Module)
                for name, module in modules.items()):
            raise UltraSlowSnapshotError("slow module scope must be explicit named native modules")
        for name, module in modules.items():
            if getattr(brain, name, None) is not module: raise UltraSlowSnapshotError("slow scope does not belong to this host")
        root, owners = neural._roots(tuple(modules.values()))
        result = cls(); result.brain, result.modules = brain, dict(modules)
        result.neural_snapshot = neural.UltraNativeNeuralMutationSnapshot(root, owners, None)
        result.closure = result.neural_snapshot._inspect(); result.identity = result.closure.identity()
        from .ultra_slow_recent import capture_recent
        result.recent = None if _fast_hosts is not None else capture_recent(brain)
        if not result.closure.projections: raise UltraSlowSnapshotError("slow integrity needs an actual packed projection optimizer scope")
        if (not result.closure.domains or any(type(domain) is not UltraRegistryDomain for domain in result.closure.domains)
                or any(owner.__dict__.get(REGISTRY_DOMAIN) not in result.closure.domains
                       for owner in (*result.closure.projections, *result.closure.recurrences))):
            raise UltraSlowSnapshotError("slow integrity requires every owner's exact private factory RNG domain")
        result.resources = resources or result.closure.projections[0].resources
        _capture_device_origin(result)
        result.allow_growth = allow_growth
        result._prepaid_required = prepay_restore
        if _fast_memories is not None:
            from .ultra_substrate_mutation_group import UltraMemoryMutationGroup
            if (type(_fast_memories) is not UltraMemoryMutationGroup or not prepay_restore
                    or any(not domain._execution_gate.owns("slow") for domain in result.closure.domains)):
                raise UltraSlowSnapshotError("fast memory rollback requires its exact prepaid group and actual enclosing slow writers")
            host = brain.__dict__.get("_ultra_native_host")
            expected = (tuple(host.result.memories) if result.closure.ownership is not None else (brain.memory,))
            if {id(owner) for owner in expected} != {id(owner) for owner in _fast_memories.memories}:
                raise UltraSlowSnapshotError("fast memory participant must include every actual preserved native substrate")
            result.memories = _fast_memories
        if _fast_hosts is not None:
            from .ultra_live_host_snapshot import UltraLiveHostSnapshot
            from .ultra_connected_host import UltraConnectedBrainHost
            if (type(_fast_hosts) is not UltraLiveHostSnapshot or result.memories is None
                    or _fast_hosts.records[-1].brain is not brain
                    or {id(domain) for domain in _fast_hosts.domains} != {id(domain) for domain in result.closure.domains}):
                raise UltraSlowSnapshotError("fast host participant must join the exact same all-neural/all-memory source")
            expected, pending = {}, [brain]
            while pending:
                current = pending.pop(); expected[id(current)] = current
                host = current.__dict__.get("_ultra_native_host")
                if type(host) is UltraConnectedBrainHost: pending.extend(source.brain for source in host._parent_shells)
            if {id(record.brain) for record in _fast_hosts.records} != set(expected):
                raise UltraSlowSnapshotError("fast host participant omitted a preserved private parent shell")
            result.live_hosts = _fast_hosts
        if allow_growth and any(not domain._execution_gate.owns("slow") for domain in result.closure.domains):
            raise UltraSlowSnapshotError("slow growth requires the real enclosing slow_transaction execution lease")
        result.neural_snapshot.reserve = lambda size: result.resources.acquire(size, "Ultra slow integrity joint neural boundary")
        try:
            if result.live_hosts is not None:
                from .ultra_inherited_binding import _decode_read_fence
                with result.memories.fence("live-host-accepted-preparation"), neural._locked(result.closure), _decode_read_fence(result.closure):
                    result.live_hosts.prepare_accepted()
            with ExitStack() as execution:
                receipts = {id(domain): execution.enter_context(domain._execution_gate.exclusive("snapshot"))
                    for domain in result.closure.domains}
                memory_capability = (None if result.memories is None else
                    execution.enter_context(result.memories.fence("joint-native-capture")))
                if result.live_hosts is not None: result.live_hosts.install_guards(receipts)
                if result.closure.ownership is not None:
                    from .ultra_connected_slow import UltraConnectedSlowAnchor
                    host = brain.__dict__.get("_ultra_native_host")
                    result.composite = UltraConnectedSlowAnchor.capture(getattr(host, "result", None), result.closure.ownership,
                        _memory_group=result.memories, _memory_capability=memory_capability)
                if allow_growth:
                    anchors = []
                    # Publish each retained owner immediately so a later
                    # admission fault cannot orphan an earlier anchor lease.
                    for domain in result.closure.domains:
                        scope = ((domain.lifetime.module,) if result.composite is not None else
                            tuple(module for module in modules.values() if module.__dict__.get(REGISTRY_DOMAIN) is domain))
                        anchor = (domain.capture_topology_anchor(scope) if result.memories is None else
                            UltraDomainTopologyAnchor.capture(domain, scope, _memory_group=result.memories,
                                _memory_capability=memory_capability))
                        anchors.append(anchor); result.anchors = tuple(anchors)
                with _slow_locked(result.closure, result.anchors, result.recent, result.composite):
                    neural._available(result.closure)
                    with neural._fenced(result.closure), (result.recent.fence("slow-recent-capture") if result.recent is not None else nullcontext()):
                        if result.live_hosts is not None: result.live_hosts.capture_fenced(receipts)
                        if result.memories is not None: result.memories.capture_fenced(memory_capability)
                        if result.recent is not None: result.recent.capture_locked()
                        control = _controls(brain)
                        training_refs, training_record = _training(modules)
                        size = _metadata_size(control) * 4 + len(training_refs) * 1024 + len(result.closure.domains) * _MAX_CPU_RNG_STATE_BYTES * 4 + 131072
                        result._metadata_bytes = size
                        result._metadata_lease = result.resources.acquire(size, "Ultra slow integrity typed controls and private RNG")
                        result.control = _clone(control)
                        result.training_refs, result.training_record = training_refs, training_record
                        result.generators = _rng(result.closure.domains)
                        result.expert_count = _integer(brain.decoder.expert_count, "slow expert count")
                        before = neural._signature(result.closure)
                    result.neural_snapshot._capture(directory, disk_reserve, disk_allocate, disk_chunk_bytes,
                        _execution_receipts=receipts)
                    result.checksum = ultra_native_checksum(tuple(modules.values()))
                    with neural._fenced(result.closure):
                        if (result.neural_snapshot._inspect().identity() != result.identity or neural._signature(result.closure) != before
                                or _digest(_controls(brain)) != _digest(result.control) or _rng(result.closure.domains) != result.generators
                                or _training(modules)[1] != training_record):
                            raise UltraSlowSnapshotError("slow source changed through its complete integrity boundary")
                        if result.recent is not None: result.recent.validate_original()
                    if prepay_restore: result._prepare_prepaid_restore()
            result._public = {"format": FORMAT, "formatVersion": VERSION, "module_scope": tuple(modules),
                "module_training": training_record, "expert_count": result.expert_count, "checksum": result.checksum,
                **result.control}
            result._public["recent_token_activity"] = RecentTokenActivity(
                _clone(result.control["recent_token_activity"]["spans"])).metadata(result.control["recent_token_context"])
            if result.live_hosts is not None: result.live_hosts.activate()
            if result.memories is not None: result.memories.activate()
        except BaseException as error:
            try: result.close()
            except BaseException as cleanup: raise cleanup from error
            raise
        active = _LIFETIME.get()
        if active is not None: active.append(result)
        return result

    def __iter__(self): return iter(self._public)
    def __len__(self): return len(self._public)
    def __getitem__(self, key):
        if self.closed: raise RuntimeError("Ultra slow integrity snapshot is closed")
        return _clone(self._public[key])

    def _prepare_prepaid_restore(self):
        """Every recovery allocation precedes the first source-level mutation."""
        projections, recurrences, cortical, topology = [], [], [], []
        lease, retained, complete = None, None, False
        try:
            with neural._fenced(self.closure), (self.recent.fence("slow-recent-prepaid-recovery") if self.recent is not None else nullcontext()):
                before = neural._signature(self.closure), _digest(_controls(self.brain)), _rng(self.closure.domains)
                lease = self.resources.acquire(self._metadata_bytes + self.neural_snapshot.byte_count,
                    "Ultra prepaid complete source neural/control recovery candidates")
                if self.neural_snapshot.state_store is not None:
                    store = self.neural_snapshot.state_store
                    retained = store.load(lazy=True)
                    neural.projection._byte_inventory(retained, store, store.current_pointer())
                else: retained = self.neural_snapshot._state
                neural._validate_snapshot(retained, self.closure, self.neural_snapshot.scope, 0)
                activity = neural._prepare(self.closure, retained, projections, recurrences, cortical)
                controls = _stage_controls(self.control)
                if self.recent is not None: self._prepaid_recent = self.recent.stage_restore()
                generators = () if self.allow_growth else _stage_generators(self.generators)
                for anchor in self.anchors: topology.append(anchor.prepay_restore())
                if self.composite is not None: self._prepaid_composite = self.composite.prepay_restore()
                if ((neural._signature(self.closure), _digest(_controls(self.brain)), _rng(self.closure.domains)) != before
                        or self.neural_snapshot._inspect().identity() != self.identity):
                    raise UltraSlowSnapshotError("source changed during prepaid complete slow recovery admission")
                self._prepaid = (tuple(projections), tuple(recurrences), tuple(cortical), activity,
                                 controls, generators, tuple(topology), retained)
                self._prepaid_lease, complete = lease, True
        finally:
            if not complete:
                for stage in topology: self._retired.append(neural._Retired(stage, stage, True))
                for candidate in (*projections, *recurrences, *cortical): self._retired.append(neural._Retired(candidate, candidate, True))
                if lease is not None: self._retired.append(neural._Retired(lease, retained))

    def _retain_recovery(self):
        for domain in self.closure.domains: domain._execution_gate.block_recovery(self)
        if self.memories is not None: self.memories.retain_recovery()
        # Ambient source finalization must not discard the only admitted
        # original state. The domain now strongly owns this recovery journal.
        lifetime = _LIFETIME.get()
        if lifetime is not None: lifetime[:] = [snapshot for snapshot in lifetime if snapshot is not self]

    def _retain_inner_recovery(self, failure):
        """Do not drop the full-source baseline behind an inner batch pause."""
        from .ultra_native_execution import UltraExecutionRecoveryRequired
        if type(failure) is not UltraExecutionRecoveryRequired: return False
        dependency = failure.recovery_owner
        if (type(dependency) is not neural.UltraNativeNeuralMutationSnapshot
                or not set(dependency.closure.domains) <= set(self.closure.domains)):
            return False
        for domain in self.closure.domains:
            old = domain._execution_gate._recovery_owner
            if old not in (None, self, dependency): return False
        for domain in self.closure.domains:
            old = domain._execution_gate._recovery_owner
            domain._execution_gate.retain_source_recovery(self, old)
        if all(value is not dependency for value in self._recovery_dependencies):
            self._recovery_dependencies.append(dependency)
        lifetime = _LIFETIME.get()
        if lifetime is not None: lifetime[:] = [snapshot for snapshot in lifetime if snapshot is not self]
        return True

    @property
    def recovery_restored(self): return self._recovery_restored

    def _restore_prepaid(self, brain, execution_receipts=None):
        with self._lock:
            if self.closed or self._busy: raise RuntimeError("Ultra slow integrity is closed or active")
            if brain is not self.brain: raise UltraSlowSnapshotError("slow integrity belongs to another host")
            if self._prepaid is None:
                raise UltraSlowSnapshotError("prepaid source recovery is one-shot per logical source attempt")
            self._busy = True
            execution, committed, original = ExitStack(), False, None
            retired_payload = None
            try:
                receipts = {}
                for domain in self.closure.domains:
                    if execution_receipts is None:
                        receipts[id(domain)] = execution.enter_context(domain._execution_gate.exclusive("restore"))
                    else:
                        domain._execution_gate.validate_receipt(execution_receipts[id(domain)], "restore")
                        receipts[id(domain)] = execution_receipts[id(domain)]
                execution.enter_context(_device_recovery_scope(self,receipts))
                memory_capability = (None if self.memories is None else
                    execution.enter_context(self.memories.fence("joint-native-source-recovery")))
                try:
                    if not self.allow_growth and self.neural_snapshot._inspect().identity() != self.identity:
                        raise UltraSlowSnapshotError("prepaid fixed-topology source changed its module closure")
                    for name, module in self.modules.items():
                        if getattr(brain, name, None) is not module:
                            raise UltraSlowSnapshotError("prepaid source module aliases changed")
                    with _slow_locked(self.closure, self.anchors, self.recent, self.composite), neural._learning_recovery_fenced(self.closure), \
                            (self.recent.fence("slow-recent-source-rollback") if self.recent is not None else nullcontext()):
                        if self._rewound_plan is None:
                            projections, recurrences, cortical, activity, controls, generators, stages, _retained = self._prepaid
                            for anchor, stage in zip(self.anchors, stages): anchor.rebase_prepaid(stage)
                            if self.composite is not None: self.composite.rebase_prepaid(self._prepaid_composite)
                            training_before = _training(self.modules)
                            neural_plan = neural._publication_plan(self.closure, projections, recurrences, activity, cortical)
                            topology_plans = tuple(anchor.joint_publish_plan(stage) for anchor, stage in zip(self.anchors, stages))
                            recent_plan = None if self.recent is None else self.recent.plan(self._prepaid_recent)
                            composite_plan = None if self.composite is None else self.composite.joint_publish_plan(self._prepaid_composite, self.anchors)
                            memory_plan = None if self.memories is None else self.memories.publication_plan(memory_capability)
                            live_plan = None if self.live_hosts is None else self.live_hosts.publication_plan(receipts)
                            plan = _SlowPublication(neural_plan, brain.__dict__, tuple(brain.__dict__[name] for name in _CONTROL_FIELDS),
                                tuple(controls[name] for name in _CONTROL_FIELDS), training_before[0], self.training_refs,
                                tuple((domain, domain.generator) for domain, _generator in generators), generators, topology_plans, recent_plan, composite_plan,
                                memory_plan, live_plan)
                            try: plan.apply()
                            except BaseException:
                                plan.rollback(); raise
                            self._rewound_plan = plan
                            self._rewound_payload = (neural_plan.retired_activity, plan.control_before, plan.generators_before)
                        else:
                            plan, recent_plan = self._rewound_plan, self._rewound_plan.recent
                        # The SQL beforeimages were admitted before mutation.
                        # If this phase fails, retain the already-rewound field
                        # plan and retry SQL ONLY; never swap candidates twice.
                        if self.live_hosts is not None: self.live_hosts.finish_recovery(receipts)
                        _acknowledge_device_restore(self,receipts)
                        retired_payload = self._rewound_payload
                        if self.memories is not None: self.memories.clear_recovery(memory_capability)
                        committed = self._recovery_restored = True
                        for domain in self.closure.domains: domain._execution_gate.clear_recovery(self)
                except BaseException:
                    if not committed: self._retain_recovery()
                    raise
            except BaseException as error:
                original = error
                if not committed and self._rewound_plan is not None and self.live_hosts is not None:
                    from .ultra_native_execution import UltraExecutionRecoveryRequired
                    failure = UltraExecutionRecoveryRequired(self)
                    failure.operation_error = error
                    raise failure from error
                if not committed and self._retain_inner_recovery(error):
                    from .ultra_native_execution import UltraExecutionRecoveryRequired
                    raise UltraExecutionRecoveryRequired(self) from error
                raise
            finally:
                if committed:
                    if self.live_hosts is not None:
                        self._retired.append(neural._Retired(self.live_hosts, self.live_hosts, True))
                    if self.memories is not None:
                        self._retired.append(neural._Retired(self.memories.retirement(), self.memories, True))
                    projections, recurrences, cortical, _activity, _controls, _generators, stages, _retained = self._prepaid
                    self._prepaid = None
                    if self._prepaid_composite is not None:
                        self._retired.append(neural._Retired(_DomainCleanup(self.composite), self.composite, True))
                        self._retired.append(neural._Retired(self._prepaid_composite, self._prepaid_composite, True))
                        self._prepaid_composite = None
                    if self._prepaid_recent is not None:
                        self._retired.append(neural._Retired(recent_plan.retirement(), recent_plan, True))
                        self._retired.append(neural._Retired(self._prepaid_recent, self._prepaid_recent, True))
                        self._prepaid_recent = None
                    for anchor in self.anchors: self._retired.append(neural._Retired(_DomainCleanup(anchor.domain), anchor.domain, True))
                    for stage in stages: self._retired.append(neural._Retired(stage, stage, True))
                    for candidate in (*projections, *recurrences, *cortical): self._retired.append(neural._Retired(candidate, candidate, True))
                    for dependency in self._recovery_dependencies: self._retired.append(neural._Retired(dependency, dependency, True))
                    self._recovery_dependencies = []
                    self._retired.append(neural._Retired(self._prepaid_lease, retired_payload))
                    self._prepaid_lease = None
                    self._rewound_plan = self._rewound_payload = None
                try:
                    if committed:
                        self._cleanup(committed=True, error=original,
                            receipt={"operation": "prepaid-source-rollback", "sourceCommitted": False, "recoveryCommitted": True})
                finally:
                    execution.close()
                    self._busy = False

    def resume_recovery(self):
        with ExitStack() as stack:
            receipts = {id(domain): stack.enter_context(domain._execution_gate.recovery_write(self)) for domain in self.closure.domains}
            return self._restore_prepaid(self.brain, receipts)

    def restore(self, brain):
        if self._prepaid_required: return self._restore_prepaid(brain)
        with self._lock:
            if self.closed or self._busy: raise RuntimeError("Ultra slow integrity is closed or active")
            if brain is not self.brain: raise UltraSlowSnapshotError("slow integrity belongs to another host")
            if self._retired:
                raise neural.UltraNativeNeuralCleanupError(len(self._retired), committed=self._committed,
                    owner=self, operation_error=self._error, receipt=self._receipt)
            self._busy = True
            staged_projections, staged_recurrences, staged_cortical, leases, retained = [], [], [], [], None
            topology_stages, topology_plans, execution = [], [], ExitStack()
            recent_stage, recent_plan, composite_stage, composite_plan = None, None, None, None
            committed, original = False, None
            try:
                for domain in self.closure.domains: execution.enter_context(domain._execution_gate.exclusive("restore"))
                closure = self.closure if self.allow_growth else self.neural_snapshot._inspect()
                if not self.allow_growth and (closure.identity() != self.identity or brain.decoder.expert_count != self.expert_count):
                    raise UltraSlowSnapshotError("slow topology changed; domain anchor/host integration remains required")
                for name, module in self.modules.items():
                    if getattr(brain, name, None) is not module: raise UltraSlowSnapshotError("slow module aliases changed")
                with _slow_locked(closure, self.anchors, self.recent, self.composite):
                    neural._available(closure)
                    topology_before = tuple(anchor.live_boundary() for anchor in self.anchors)
                    with neural._fenced(closure), (self.recent.fence("slow-recent-restore") if self.recent is not None else nullcontext()):
                        before, control_before = neural._signature(closure), _digest(_controls(brain))
                        rng_before, training_before = _rng(closure.domains), _training(self.modules)
                        leases.append(self.resources.acquire(self._metadata_bytes + self.neural_snapshot.byte_count,
                            "Ultra slow integrity complete neural/control restore candidates"))
                        if self.neural_snapshot.state_store is not None:
                            store = self.neural_snapshot.state_store
                            state = store.load(lazy=True)
                            neural.projection._byte_inventory(state, store, store.current_pointer())
                        else: state = self.neural_snapshot._state
                        neural._validate_snapshot(state, closure, self.neural_snapshot.scope, 0)
                        activity = neural._prepare(closure, state, staged_projections, staged_recurrences, staged_cortical)
                        controls = _stage_controls(self.control)
                        if self.recent is not None: recent_stage = self.recent.stage_restore()
                        for anchor, boundary in zip(self.anchors, topology_before):
                            topology_stages.append(anchor.stage_restore(boundary))
                        if self.composite is not None: composite_stage = self.composite.stage_restore()
                        generators = () if self.allow_growth else _stage_generators(self.generators)
                        if ((not self.allow_growth and self.neural_snapshot._inspect().identity() != self.identity)
                                or neural._signature(closure) != before
                                or tuple(anchor.live_boundary() for anchor in self.anchors) != topology_before
                                or _digest(_controls(brain)) != control_before or _rng(closure.domains) != rng_before
                                or _training(self.modules)[1] != training_before[1]):
                            raise UltraSlowSnapshotError("slow source changed during staged restoration")
                        neural_plan = neural._publication_plan(closure, staged_projections, staged_recurrences, activity, staged_cortical)
                        topology_plans = tuple(anchor.joint_publish_plan(stage) for anchor, stage in zip(self.anchors, topology_stages))
                        recent_plan = None if self.recent is None else self.recent.plan(recent_stage)
                        composite_plan = None if self.composite is None else self.composite.joint_publish_plan(composite_stage, self.anchors)
                        plan = _SlowPublication(neural_plan, brain.__dict__, tuple(brain.__dict__[name] for name in _CONTROL_FIELDS),
                            tuple(controls[name] for name in _CONTROL_FIELDS), training_before[0], self.training_refs,
                            () if self.allow_growth else tuple((domain, domain.generator) for domain, _revision, _state in rng_before),
                            generators, topology_plans, recent_plan, composite_plan)
                        try: plan.apply()
                        except BaseException:
                            plan.rollback(); raise
                        retained = (neural_plan.retired_activity, plan.control_before, plan.generators_before)
                        committed = True
            except BaseException as error: original = error; raise
            finally:
                if committed and recent_plan is not None:
                    self._retired.append(neural._Retired(recent_plan.retirement(), recent_plan, True))
                if recent_stage is not None: self._retired.append(neural._Retired(recent_stage, recent_stage, True))
                if committed and self.composite is not None:
                    self._retired.append(neural._Retired(_DomainCleanup(self.composite), self.composite, True))
                if composite_stage is not None: self._retired.append(neural._Retired(composite_stage, composite_stage, True))
                if committed:
                    for anchor in self.anchors:
                        self._retired.append(neural._Retired(_DomainCleanup(anchor.domain), anchor.domain, True))
                for stage in topology_stages: self._retired.append(neural._Retired(stage, stage, True))
                for candidate in (*staged_projections, *staged_recurrences, *staged_cortical): self._retired.append(neural._Retired(candidate, candidate, True))
                for lease in reversed(leases): self._retired.append(neural._Retired(lease, retained))
                try: self._cleanup(committed=committed, error=original)
                finally:
                    execution.close()
                    self._busy = False

    def inventory(self):
        return {"format": FORMAT, "formatVersion": VERSION, "fixedTopologyOnly": not self.allow_growth,
            "moduleScope": tuple(self.modules), "typedControlAdmissionBytes": getattr(self, "_metadata_bytes", 0),
            "privateGeneratorCount": len(getattr(self, "generators", ())), "processGlobalRngIncluded": False,
            "growthRollbackImplemented": self.allow_growth, "actualBrainDispatchEnabled": False,
            "topologyAnchors": tuple(anchor.inventory() for anchor in self.anchors),
            "prepaidSourceRecovery": self._prepaid_required, "recoveryRestored": self._recovery_restored,
            "exactRecentSourceReferencesIncluded": self.recent is not None,
            "recoveryFenceRetained": any(domain._execution_gate._recovery_owner is self for domain in self.closure.domains),
            "fastSubstrateIncluded": self.memories is not None, "fastWorkingMemoryIncluded": self.live_hosts is not None,
            "liveHostSqlAcceptedIncluded": self.live_hosts is not None,
            "fieldsRewoundAwaitingSql": self._rewound_plan is not None and not self._recovery_restored,
            "pendingRetirements": len(self._retired), "processRssMeasured": False}

    def retry_cleanup(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot reenter slow integrity cleanup")
            self._busy = True
            try:
                with (self.memories.fence("joint-source-cleanup-retry") if self.memories is not None else nullcontext()):
                    self._cleanup()
                    if self.neural_snapshot is not None:
                        try: self.neural_snapshot.retry_cleanup()
                        except BaseException as error:
                            error.retirement_owner = self; raise
            finally: self._busy = False

    def _finish_execution(self):
        if self._execution_boundary is not None:
            if self._execution_thread != threading.get_ident():
                raise RuntimeError("Ultra slow execution must finish on its actual owning thread")
            boundary, self._execution_boundary = self._execution_boundary, None
            boundary.close()

    def finish_execution(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot release an active Ultra slow publication boundary")
            self._finish_execution()

    def accept_source(self):
        """Acknowledge only an actually committed enclosing source operation."""
        if self.live_hosts is None:
            if self.memories is not None: self.memories.accept()
            return
        with self.memories.fence("joint-complete-source-acceptance") as capability:
            self.memories.mark_accepted(capability)
            self.live_hosts.accept()
            self.memories.retry_cleanup()

    def close(self):
        with self._lock:
            if self.closed: return
            if self._busy: raise RuntimeError("cannot close active slow integrity snapshot")
            blocked = any(domain._execution_gate._recovery_owner is self and not domain.lifetime._closed for domain in self.closure.domains)
            if blocked:
                from .ultra_native_execution import UltraExecutionRecoveryRequired
                self._finish_execution()
                raise UltraExecutionRecoveryRequired(self)
            self._busy = True
            memory_fence = ExitStack()
            try:
                if self.memories is not None:
                    memory_fence.enter_context(self.memories.fence("joint-source-journal-retirement"))
                self._finish_execution()
                if self.memories is not None:
                    if self.memories._active and not (self.memories.accepted or self.memories.restored):
                        self.memories.close()  # retains the unresolved before-state and raises
                    self.memories.retry_cleanup()
                if self.live_hosts is not None:
                    self.live_hosts.close()
                    self.live_hosts = None
                if self._prepaid_recent is not None:
                    self._retired.append(neural._Retired(self._prepaid_recent, self._prepaid_recent, True))
                    self._prepaid_recent = None
                if self._prepaid_composite is not None:
                    self._retired.append(neural._Retired(self._prepaid_composite, self._prepaid_composite, True))
                    self._prepaid_composite = None
                if self._prepaid is not None:
                    projections, recurrences, cortical, _activity, _controls, _generators, stages, retained = self._prepaid
                    self._prepaid = None
                    for stage in stages: self._retired.append(neural._Retired(stage, stage, True))
                    for candidate in (*projections, *recurrences, *cortical): self._retired.append(neural._Retired(candidate, candidate, True))
                    if self._prepaid_lease is not None:
                        self._retired.append(neural._Retired(self._prepaid_lease, retained)); self._prepaid_lease = None
                for dependency in self._recovery_dependencies: self._retired.append(neural._Retired(dependency, dependency, True))
                self._recovery_dependencies = []
                if self.neural_snapshot is not None:
                    try: self.neural_snapshot.close()
                    except BaseException as error:
                        error.retirement_owner = self; raise
                    self.neural_snapshot = None
                for anchor in self.anchors:
                    try: anchor.close()
                    except BaseException as error:
                        error.retirement_owner = self; raise
                self.anchors = ()
                if self.composite is not None:
                    self.composite.close()
                    self.composite = None
                if self.recent is not None:
                    try: self.recent.close()
                    except BaseException as error:
                        error.retirement_owner = self; raise
                    self.recent = None
                if self._metadata_lease is not None:
                    self._retired.append(neural._Retired(self._metadata_lease, getattr(self, "control", None)))
                    self._metadata_lease = None
                self._cleanup()
                if self.memories is not None:
                    self.memories.close()
                    self.memories = None
                self._public.clear()
                _DEVICE_RESTORES.pop(self,None);_DEVICE_ORIGINS.pop(self,None)
                self.control, self.training_refs, self.training_record, self.generators = {}, (), {}, ()
                self.modules, self.brain, self.closed = {}, None, True
            finally:
                memory_fence.close()
                self._busy = False


__all__ = ["UltraSlowStateSnapshot", "UltraSlowSnapshotError", "UltraSlowTopologyAnchor", "required_domain_anchor_api"]
