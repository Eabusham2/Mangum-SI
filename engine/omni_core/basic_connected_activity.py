"""Retained Basic regional activity in the existing one-Root transaction.

Only a real connected Source's regional constructor RETURN issues membership.
Observation replaces external liquid DATA through the original Snapshot;
conditioning advances local causal state only. Canonical owners, derivatives,
RNG streams and fates remain the existing domain/Step/bank participants.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import ctypes
from dataclasses import dataclass
import threading
import weakref

import torch
from torch.autograd.graph import increment_version
from torch.utils._python_dispatch import TorchDispatchMode

from . import basic_tables as T
from .basic_activity import activity_binding
from .basic_packed_owner import (BasicPackedOwner, BasicOwnerCleanupPending,
    BasicSourceIntegrityError, _BasicOutputStorage, _Fence, _safe_bytes, _tensor_binding)


_KEY = object()
_REGIONS, _FRONTIERS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_BATCHES, _BATCH_ORIGINS = weakref.WeakSet(), weakref.WeakKeyDictionary()
_NAMESPACES, _WITHDRAWN = weakref.WeakKeyDictionary(), weakref.WeakSet()
_FRAMES, _FRAME_ORIGINS, _OUTPUTS = weakref.WeakSet(), weakref.WeakKeyDictionary(), weakref.WeakSet()
_ACTIVE = ContextVar("omni_actual_basic_connected_activity", default=())
_CUSTODY = set()
_CONTROLS = ("retention", "threshold_offset", "noise_scale", "ponder_scale")


@dataclass(frozen=True)
class _Region:
    source: object
    node: object
    domain: object
    region: object  # weak reference; original Source owns the actual region.
    owner: object
    prefix: str
    liquid_key: str
    config: object
    config_stamp: object
    modules: tuple
    buffers: object


def _record(owner, value):
    activity_binding(value)
    if not value.is_contiguous(): raise ValueError("Basic retained liquid DATA must stay contiguous")
    return weakref.ref(value), activity_binding(value), owner._activity_digest(value)


def _matches(owner, value, record, *, verify_bytes=True):
    if value is not record[0]() or activity_binding(value) != record[1]:
        raise BasicSourceIntegrityError("Basic retained liquid activity changed its actual pointer/extent")
    if verify_bytes and owner._activity_digest(value) != record[2]:
        raise BasicSourceIntegrityError("Basic retained liquid bytes changed outside their original activity publisher")


def bind_basic_connected_region_activity(source, region):
    """Called only after the actual regional controls AND bank bind RETURN."""
    from .basic_connected_factory import (require_basic_connected_region,
        _REGIONS as originals, _REGION_RETURNS)
    from .basic_connected_rng import _REGIONS as streams, basic_connected_rng_bank
    from .basic_brain_factory import _config_stamp
    domain = require_basic_connected_region(source, region, constructing=True)
    original = originals[region]
    bank = basic_connected_rng_bank(domain)
    stream = streams.get(region)
    if (_REGION_RETURNS.get(region) != original or bank is None or stream is None
            or stream[0]() is not bank or bank._regions.get(region) is not stream or region in _REGIONS):
        raise TypeError("Basic regional activity requires its actual once-only source/bank constructor RETURN")
    from .basic_connected_plan import connected_constructor_for
    backend = connected_constructor_for(domain)
    node, owner = original[1], region.memory_bridge
    request = backend.returned.get(owner)
    if (type(owner) is not BasicPackedOwner or owner not in domain._children or request is None
            or request.module_path != node.prefix + "memory_bridge" or owner.owner_id != request.module_path
            or owner.layout != backend.plan.declarations[request.module_path].layout):
        raise BasicSourceIntegrityError("Basic retained activity lost its original canonical regional anchor")
    value = region._buffers.get("liquid_state")
    if tuple(activity_binding(value)[3]) != (1, region.config.idea_dim):
        raise ValueError("Basic retained regional liquid DATA has another original shape")
    key = source.regional_liquid_key(region)
    if type(key) is not str or not key.startswith("state.basic_connected_activity."):
        raise ValueError("Basic retained liquid DATA lacks its actual source-projected namespace")
    binding = _Region(source, node, domain, weakref.ref(region), owner, node.prefix, key,
        region.config, _config_stamp(region.config), tuple((k, v) for k, v in region._modules.items() if k != "memory"), region._buffers)
    _REGIONS[region] = binding
    _FRONTIERS.setdefault(domain, weakref.WeakKeyDictionary())[region] = _record(owner, value)


def _binding(region, *, domain=None, withdrawn=False):
    binding = _REGIONS.get(region)
    if binding is None:
        if type(getattr(region, "memory_bridge", None)) is BasicPackedOwner:
            raise TypeError("Basic retained region has no actual source-issued activity binding")
        return None
    from .basic_connected_factory import (require_basic_connected_memory_host,
        _REGIONS as originals, _REGION_RETURNS)
    from .basic_native_factory import _OWNER_DOMAINS
    from .basic_brain_factory import _config_stamp
    actual = _OWNER_DOMAINS.get(binding.owner) if domain is None else domain
    require_basic_connected_memory_host(binding.source, actual)
    original = originals.get(region)
    owner_domain = _OWNER_DOMAINS.get(binding.owner)
    registered = actual._nodes.get(binding.prefix + "memory_bridge")
    deferred_metadata = False
    if (domain is not None and actual is binding.domain and actual._phase == "deferred"
            and actual._restore_guard is binding.source and actual._restoring
            and owner_domain is None and registered is binding.owner and binding.owner in actual._children):
        from .basic_connected_factory import require_basic_connected_source
        require_basic_connected_source(binding.source, actual)
        # FD/readback metadata ONLY. Observe/condition still resolve through
        # the published actual owner map and require ready/current Step.
        deferred_metadata = True
    private_metadata = False
    if (domain is not None and actual is not binding.domain and actual._phase == "preparing"
            and owner_domain is binding.domain and registered is binding.owner):
        from .basic_training_namespace import BasicTrainingNamespace, _ISSUED, _BINDINGS
        namespace = actual._namespace
        issued = _BINDINGS.get(namespace) if type(namespace) is BasicTrainingNamespace else None
        captured = _NAMESPACES.get(namespace)
        frontier = _FRONTIERS.get(actual)
        private_metadata = (namespace in _ISSUED and issued is not None and issued[0] is binding.domain
            and issued[1] is actual.policy and issued[2] == threading.get_ident()
            and namespace.original is binding.domain and namespace.private_domain is actual
            and namespace.phase == "preparing" and binding.domain._namespace is namespace
            and captured is not None and captured[0] is binding.domain and frontier is not None
            and any(reference() is region and frontier.get(region) is recorded
                for _binding_, reference, _value, recorded in captured[3]))
    partial_close = False
    if withdrawn and actual is binding.domain and actual._phase == "closing" and actual._busy:
        from .basic_connected_plan import _PENDING, _FORESTS
        pending = _PENDING.get(actual)
        partial_close = (binding.owner in actual._children and owner_domain in (None, actual)
            and (registered is binding.owner and binding.owner._closed
                or registered in (None, binding.owner) and pending is not None and pending[0] is binding.source.plan
                and (actual not in _FORESTS or actual._restore_guard is binding.source and actual._restoring)))
    if (binding.region() is not region or original is None or _REGION_RETURNS.get(region) != original
            or original[0] is not binding.source or original[1] is not binding.node or original[2] is not binding.domain
            or original[3] is not region or binding.node.prefix != binding.prefix
            or region.config is not binding.config
            or region._buffers is not binding.buffers
            or tuple((k, v) for k, v in region._modules.items() if k != "memory") != binding.modules
            or not (deferred_metadata or private_metadata or partial_close)
                and (registered is not binding.owner or owner_domain is not actual)):
        raise BasicSourceIntegrityError("Basic retained activity substituted its original Source/region/domain")
    if _config_stamp(region.config) != binding.config_stamp:
        from .basic_connected_growth import require_basic_connected_growth_region_config
        if require_basic_connected_growth_region_config(actual, region, binding.config_stamp) is not binding.config:
            raise BasicSourceIntegrityError("Basic retained activity changed its actual authenticated leaf config")
    if "memory" in region._modules:
        from .basic_connected_memory import basic_connected_memory_tree_roots
        if not any(path == binding.prefix + "memory" and root is region._modules["memory"]
                for path, root in basic_connected_memory_tree_roots(actual)):
            raise BasicSourceIntegrityError("Basic regional activity acquired an unissued structural memory container")
    if actual in _WITHDRAWN and not withdrawn:
        raise RuntimeError("Basic retained activity is irrevocably withdrawn for actual Root close")
    return binding, actual


def _fields(domain, *, withdrawn=False):
    from .basic_connected_rng import basic_connected_rng_bank
    bank = basic_connected_rng_bank(domain)
    if bank is None: return ()
    result = []
    for region in tuple(bank._regions):
        if withdrawn and region not in _REGIONS:
            # A constructor may have returned its RNG association but failed
            # BEFORE our activity binding existed. There is no activity
            # publisher/output or DATA authority to retire in that prefix.
            from .basic_connected_factory import _REGIONS as originals, _REGION_RETURNS
            original = originals.get(region)
            if (domain._phase != "closing" or not domain._busy or original is None
                    or original[2] is not domain or _REGION_RETURNS.get(region) != original):
                raise BasicSourceIntegrityError("Basic partial regional cleanup lacks its actual constructor RETURN")
            continue
        binding, actual = _binding(region, domain=domain, withdrawn=withdrawn)
        if actual is not domain: raise BasicSourceIntegrityError("Basic regional activity crossed actual domains")
        result.append((binding, region))
    return tuple(sorted(result, key=lambda item: item[0].prefix))


def _frontiers(domain):
    result = _FRONTIERS.get(domain)
    if result is None: raise BasicSourceIntegrityError("Basic retained activity lost its actual current DATA frontier")
    return result


def basic_connected_activity_tensors(domain):
    result = {}
    for binding, region in _fields(domain):
        value = region._buffers.get("liquid_state")
        _matches(binding.owner, value, _frontiers(domain)[region])
        if binding.liquid_key in result: raise BasicSourceIntegrityError("Basic retained liquid namespaces alias")
        result[binding.liquid_key] = value
    return result


def require_basic_connected_activity_fields(domain):
    """Live DATA consistency only; never an FD, compute or mutation grant."""
    for binding, region in _fields(domain, withdrawn=domain in _WITHDRAWN):
        if domain in _WITHDRAWN:
            if region._buffers.get("liquid_state") is not None:
                raise BasicSourceIntegrityError("Basic closing regional field retained a live activity output")
        else:
            _matches(binding.owner, region._buffers.get("liquid_state"), _frontiers(domain)[region])


def basic_connected_activity_field(domain, module, name):
    """Closed forest marker for ONLY the authentic external liquid field."""
    if name != "liquid_state" or module not in _REGIONS: return False
    from .basic_connected_plan import _BUILD
    backend = _BUILD.get()
    binding = _REGIONS[module]
    if backend is not None and backend.domain is domain and binding.domain is domain:
        from .basic_connected_factory import require_basic_connected_region
        if (require_basic_connected_region(binding.source, module, constructing=True) is not domain
                or backend.plan is not binding.source.plan or binding.region() is not module
                or backend.returned.get(binding.owner) is None or module._buffers is not binding.buffers
                or module._modules.get("memory_bridge") is not binding.owner):
            raise TypeError("Basic regional construction marker lost its actual Source/view RETURN")
        _matches(binding.owner, module._buffers.get(name), _frontiers(domain)[module])
        return True
    selected = _binding(module, domain=domain, withdrawn=domain in _WITHDRAWN)
    if selected is None or selected[1] is not domain:
        raise TypeError("Basic regional forest marker belongs to another actual domain")
    return True


def basic_connected_activity_projection_entry(owner):
    from .basic_native_factory import _OWNER_DOMAINS
    domain = _OWNER_DOMAINS.get(owner)
    for frame in _ACTIVE.get():
        if frame.domain is domain and frame.busy:
            raise RuntimeError("Basic regional activity admission cannot reenter native compute")
    snapshot = None if domain is None else domain._batch_snapshot
    batch = None if snapshot is None else snapshot._regional_activity
    if batch is not None and batch._callback_depth:
        raise RuntimeError("Basic retained activity callback cannot start another native Source")


def basic_connected_activity_cleanup_entry(domain):
    if any(frame.domain is domain for frame in _ACTIVE.get()):
        raise RuntimeError("Basic Root cannot close its actual in-flight regional activity")


def prepare_basic_connected_activity_batch(snapshot):
    from .basic_connected_rng import basic_connected_rng_bank
    if basic_connected_rng_bank(snapshot.domain) is None: return None
    return BasicConnectedActivityBatch(_KEY, snapshot)


def require_basic_connected_activity_batch(value):
    if type(value) is not BasicConnectedActivityBatch or value not in _BATCHES:
        raise TypeError("Basic retained activity needs its actual original Snapshot participant")
    return value.require()


class BasicConnectedActivityBatch:
    def __init__(self, key, snapshot):
        from .basic_batch_snapshot import require_basic_batch_snapshot
        if key is not _KEY: raise TypeError("Basic retained activity has no caller-issued batch")
        require_basic_batch_snapshot(snapshot, snapshot.domain)
        self.snapshot, self.domain, self.thread = snapshot, snapshot.domain, threading.get_ident()
        self.closed, self._callback_depth, self._restoring_actor = False, 0, None
        self.current_owners = tuple(snapshot.domain._owners.items())
        self.originals, self.images, self.byte_count, self.pending = (), (), 0, None
        _BATCHES.add(self); _CUSTODY.add(self); snapshot._regional_activity = self
        _BATCH_ORIGINS[self] = weakref.ref(snapshot), weakref.ref(self.domain), snapshot.source_token, self.thread
        originals, images = [], []
        for binding, region in _fields(self.domain):
            value = region._buffers["liquid_state"]
            recorded = _frontiers(self.domain)[region]
            _matches(binding.owner, value, recorded)
            originals.append((binding, weakref.ref(region), value, recorded))
            alias = value.detach().reshape(-1).view(torch.uint8)
            images.append((binding.owner, binding.liquid_key, value, alias,
                _tensor_binding(alias), binding.owner._digest(alias)))
        self.originals, self.images = tuple(originals), tuple(images)
        self.byte_count = sum(alias.numel() for _o, _k, _v, alias, _b, _d in self.images)

    @property
    def step(self): return self.snapshot._step

    def require(self, *, verify_bytes=False):
        from .basic_batch_snapshot import require_basic_batch_snapshot
        require_basic_batch_snapshot(self.snapshot, self.domain)
        origin = _BATCH_ORIGINS.get(self)
        if (self not in _BATCHES or origin is None or self.closed or self.snapshot is not origin[0]()
                or self.domain is not origin[1]() or self.snapshot.source_token is not origin[2]
                or threading.get_ident() != origin[3] or self.snapshot._regional_activity is not self):
            raise BasicSourceIntegrityError("Basic retained activity lost its original Snapshot/source token")
        if verify_bytes:
            for binding, reference, original, _recorded in self.originals:
                region = reference(); _binding(region, domain=self.domain)
                value = region._buffers.get("liquid_state")
                if self._restoring_actor is None:
                    _matches(binding.owner, value, _frontiers(self.domain)[region])
                elif value is not original:
                    raise BasicSourceIntegrityError("Basic regional OLD lost its original liquid destination")
        return self

    def require_cleanup_current(self, *, verify_bytes=False):
        from .basic_batch_snapshot import _SNAPSHOTS
        origin = _BATCH_ORIGINS.get(self)
        if (self not in _BATCHES or origin is None or not self.closed or self.snapshot not in _SNAPSHOTS
                or self.snapshot is not origin[0]() or self.domain is not origin[1]()
                or self.snapshot.source_token is not origin[2] or threading.get_ident() != origin[3]
                or self.snapshot._regional_activity is not self or self.domain._batch_snapshot is not self.snapshot
                or self.snapshot.phase != "closing" or self.snapshot._fate not in ("accepted", "aborted")):
            raise RuntimeError("Basic regional cleanup lacks its actual known Root fate")
        if verify_bytes: basic_connected_activity_tensors(self.domain)
        return self

    @contextmanager
    def callback(self):
        self.require(verify_bytes=True)
        values = tuple(value for value in basic_connected_activity_tensors(self.domain).values())
        fence = _Fence(values); fence.enter(); self._callback_depth += 1
        try: yield
        finally:
            try: self.require(verify_bytes=True)
            finally: self._callback_depth -= 1; fence.close()

    def adopt(self, frame, state):
        frame.require()
        if frame.mode != "observe" or frame.step is not self.step or frame.domain is not self.domain:
            raise TypeError("Basic regional persistence needs its actual admitted observation")
        self.require(verify_bytes=True)
        if self.pending is not None or self._callback_depth: raise RuntimeError("Basic regional publication cannot reenter")
        _require_liquid_return(frame, state)
        region, binding = frame.region, frame.binding
        before, after = region._buffers["liquid_state"], _record(binding.owner, state)
        self.pending = (binding, weakref.ref(region), before, state, after)
        region._buffers["liquid_state"] = state  # New returned DATA, NEVER raw in-place state.copy_.
        _frontiers(self.domain)[region] = after
        self.pending = None
        frame.note_persistent()
        self.require(verify_bytes=True)

    def image_entries(self): return tuple((o, k, alias, sha) for o, k, _v, alias, _b, sha in self.images)
    def clear_attention_activity(self, step):
        """Zero retained liquid DATA with its original Root restore custody."""
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(step)
        if step is not self.step or step.snapshot is not self.snapshot or step.phase != "collecting":
            raise RuntimeError("Basic regional attention reset requires its actual collecting Root")
        step.require_compute_entry(next(iter(step.owners.values())))
        self.require(verify_bytes=True)
        if self.pending is not None or self._callback_depth:
            raise RuntimeError("Basic regional attention cannot clear a live publication/callback")
        with torch.no_grad():
            for binding, reference, _original, _recorded in self.originals:
                region = reference()
                value = region._buffers["liquid_state"]
                value.zero_()
                _frontiers(self.domain)[region] = _record(binding.owner, value)
        self.require(verify_bytes=True)
    def current_inventory(self): return self.current_owners
    def add_ram_images(self):
        for owner, key, _value, alias, _binding_, digest in self.images:
            value = alias.clone()
            if owner._digest(value) != digest: raise BasicSourceIntegrityError("Basic regional S0 copy changed original bytes")
            self.snapshot._before[owner] += ((key, value),)
    def disk_tensors(self): return {"regional_activity." + k: alias for _o, k, _v, alias, _b, _d in self.images}
    def saved_activity(self): return basic_connected_activity_tensors(self.domain)
    def require_original(self, step):
        if step is not self.step or step.source_token is not self.snapshot.source_token:
            raise TypeError("Basic regional activity borrowed another actual causal Step")
        self.snapshot._require_prefix_frontier()
    def is_original(self):
        if self.pending is not None: return False
        try:
            for binding, reference, value, recorded in self.originals:
                region = reference()
                if region is None or region._buffers.get("liquid_state") is not value: return False
                _matches(binding.owner, value, recorded)
            return True
        except BasicSourceIntegrityError: return False
    def verify_outer_head(self, head):
        self.require(verify_bytes=True); self.snapshot._require_prefix_frontier()
        if head is not self.snapshot._local_head or head is not self.domain._learning_head or head[0] <= self.snapshot._before_head[0]:
            raise BasicSourceIntegrityError("Basic retained activity disagrees with the actual one-Root frontier")
        return True

    def _restore_actor(self, actor):
        from .basic_batch_snapshot import _RESTORES
        if (actor not in _RESTORES or actor.source is not self.snapshot or self.snapshot._restoration is not actor
                or self.snapshot._fate is not None or self.snapshot.phase != "restoring"):
            raise TypeError("Basic regional activity restores only with its actual original Root OLD actor")
    def abort_partial_appends(self, actor):
        self._restore_actor(actor)
        if self._restoring_actor is not None and self._restoring_actor is not actor:
            raise BasicSourceIntegrityError("Basic regional OLD substituted its actual restoration actor")
        for binding, reference, value, recorded in self.originals:
            region = reference()
            if region is None: raise BasicSourceIntegrityError("Basic region retired before original Root OLD")
            region._buffers["liquid_state"] = value
            _frontiers(self.domain)[region] = recorded
        self.pending, self._restoring_actor = None, actor
    def restore_activity(self, reader):
        source, actor = self.snapshot, self.snapshot._restoration
        self._restore_actor(actor)
        if self._restoring_actor is not actor: raise RuntimeError("Basic regional OLD has no original pointer withdrawal")
        for owner, key, _value, target, _binding_, digest in self.images:
            actor.target = owner, key, target, _tensor_binding(target), digest
            if reader is None:
                before = dict(source._before[owner])[key]
                chunks = ((start, bytes(owner._read_bytes(before, start, min(65536, before.numel() - start))))
                    for start in range(0, before.numel(), 65536))
            else:
                spec = reader.specs["regional_activity." + key]
                if spec.dtype != torch.uint8 or spec.shape != tuple(target.shape):
                    raise BasicSourceIntegrityError("Basic regional S0 disk extent changed")
                def disk_chunks(spec=spec):
                    source._file.seek(spec.offset)
                    for start in range(0, spec.byte_count, 65536):
                        count = min(65536, spec.byte_count - start)
                        if source._file.readinto(memoryview(source._window)[:count]) != count:
                            raise BasicSourceIntegrityError("Basic regional liquid S0 bytes are truncated")
                        yield start, bytes(memoryview(source._window)[:count])
                chunks = disk_chunks()
            for start, block in chunks: ctypes.memmove(target.data_ptr() + start, block, len(block))
            if owner._digest(target) != digest: raise BasicSourceIntegrityError("Basic regional OLD failed exact liquid readback")
            increment_version(target); actor.target = None
        for binding, reference, value, _recorded in self.originals:
            _frontiers(self.domain)[reference()] = _record(binding.owner, value)
    def note_restored_activity(self, owner, key, target, digest):
        entry = next((v for v in self.images if v[0] is owner and v[1] == key), None)
        if entry is None: return False
        if target is not entry[3] or owner._digest(target) != digest:
            raise BasicSourceIntegrityError("Basic interrupted regional OLD lost its exact original target")
        return True
    def restore_appended(self, actor): self._restore_actor(actor)
    def finish_restore(self, actor):
        self._restore_actor(actor)
        if self.pending is not None: raise BasicOwnerCleanupPending(self, RuntimeError("Basic regional publication remains pending"))
        basic_connected_activity_tensors(self.domain); self._restoring_actor = None
    def close(self):
        if self.closed: return
        if self.snapshot._fate not in ("accepted", "aborted") or self.pending is not None:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic regional activity awaits the original Root fate"))
        self.images, self.originals = (), ()
        self.closed = True; _CUSTODY.discard(self)


class _Output(_BasicOutputStorage):
    def __init__(self, frame):
        super().__init__(frame.binding.owner)
        self.frame, self.policy, self.grant_field = frame, frame.domain.policy, "lease"
        _OUTPUTS.add(self); T._RAM_OWNERS.add(self)
    def retry_cleanup(self):
        pending = T._RAM_PENDING.get(self)
        if pending is not None:
            if not self.owner._releasing_outputs: raise RuntimeError("Basic regional output retains its actual unknown admission")
            pending.close()
        super().retry_cleanup()
        if self.lease is None and not self.active and self.frame is not None:
            self.frame.finish_cleanup(); self.frame = None


def basic_connected_activity_output_pending(value):
    return type(value) is _Output and value in _OUTPUTS and value in T._RAM_PENDING


class _Track(TorchDispatchMode):
    def __init__(self, frame): super().__init__(); self.frame = frame
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        value = func(*args, **(kwargs or {}))
        def bind(item):
            if type(item) is torch.Tensor:
                if item.untyped_storage()._cdata not in self.frame.borrowed: self.frame.promise.bind(item)
            elif type(item) in (tuple, list):
                for child in item: bind(child)
        bind(value)
        return value


class _Frame:
    def __init__(self, key, region, binding, domain, neural, recurrent, mode):
        if key is not _KEY: raise TypeError("Basic regional activity has no caller-issued compute frame")
        from .basic_learning import current_basic_learning_step, require_basic_learning_step
        self.region, self.binding, self.domain, self.mode = region, binding, domain, mode
        self.thread, self.busy, self.closed = threading.get_ident(), False, False
        self.step = current_basic_learning_step(binding.owner)
        if self.step is not None:
            require_basic_learning_step(self.step, binding.owner); self.step.require_compute_entry(binding.owner)
        elif mode == "observe" or torch.is_grad_enabled():
            raise RuntimeError("Basic regional learning/grad needs its actual early original Step")
        else: domain.require_ready()
        if any(frame.domain is domain and (frame.busy or frame.region is region) for frame in _ACTIVE.get()):
            raise RuntimeError("Basic regional compute cannot reenter its original Source/admission")
        from .basic_router import require_basic_router_view
        self.origin = require_basic_router_view(region.router)
        self.declaration = self.origin.declaration
        self.neural, self.recurrent = neural, recurrent
        self.persistent = region._buffers["liquid_state"]
        _matches(binding.owner, self.persistent, _frontiers(domain)[region])
        self.sources = (neural, self.persistent, *((recurrent or ())))
        self.records = tuple((activity_binding(v, allow_grad=self.step is not None), binding.owner._activity_digest(v)) for v in self.sources)
        self.borrowed = {v.untyped_storage()._cdata for v in self.sources}
        self.borrowed.update(v.untyped_storage()._cdata for v in self.origin.activity.values.values())
        self.promise = None
        _FRAMES.add(self); _CUSTODY.add(self)
        _FRAME_ORIGINS[self] = region, binding, domain, self.thread, self.step, mode
        self.promise = _Output(self)  # Original canonical owner holds it BEFORE any admission.

    def require(self):
        original = _FRAME_ORIGINS.get(self)
        if (self not in _FRAMES or original is None or self.closed or self not in _ACTIVE.get()
                or (self.region, self.binding, self.domain, self.thread, self.step, self.mode) != original
                or threading.get_ident() != self.thread or _binding(self.region)[1] is not self.domain):
            raise BasicSourceIntegrityError("Basic regional computation lost its actual Source/frame/domain")
        for value, (binding, digest) in zip(self.sources, self.records):
            if activity_binding(value, allow_grad=self.step is not None) != binding or self.binding.owner._activity_digest(value) != digest:
                raise BasicSourceIntegrityError("Basic regional original activity changed during compute/admission")
        _matches(self.binding.owner, self.region._buffers["liquid_state"], _frontiers(self.domain)[self.region])
        return self

    def prepare(self):
        self.require()
        batch = self.domain._batch_snapshot
        callback = batch._activity_callback() if batch is not None else nullcontext()
        count = int(self.neural.numel()); rows = 1 if self.mode == "observe" else int(self.neural.shape[0] * self.neural.shape[1])
        tiles = len(self.origin.topology.ordered())
        amount = _safe_bytes(262144 + count * 4 * 64 + rows * (self.declaration.neurons * 4 * 32 + tiles * 64 * 4 * 8))
        fence = _Fence(self.sources); fence.enter(); self.busy = True
        if self.step is not None: self.step._admitting = True
        try:
            with callback: T._reserve(self.promise, amount, "Basic actual retained regional causal activity envelope")
        finally:
            if self.step is not None: self.step._admitting = False
            self.busy = False; fence.close()
        self.require()

    def activity(self): return _Track(self)
    def recurrent_projection(self, owner, padded):
        self.require()
        if not self.origin.topology.owns(owner): raise TypeError("Basic regional recurrence borrowed another actual tile")
        # SAME existing sparse recurrence: hard detached previous spikes do
        # not acquire a synthetic recurrent backward/learning binding.
        with torch.no_grad(): return owner(padded)
    def controls(self, values):
        if type(values) is not dict or set(values) != set(_CONTROLS):
            raise BasicSourceIntegrityError("Basic regional liquid changed its named control return")
        with self.activity():
            for name in _CONTROLS:
                value = values[name]
                activity_binding(value, allow_grad=self.step is not None)
                if value.numel() < 1 or not bool(torch.isfinite(value).all()):
                    raise ValueError("Basic regional liquid returned a non-finite/empty control: " + name)
                self.promise.bind(value)
        return values
    def note_persistent(self):
        # The OLD immutable source remains in sources; only current field
        # frontier moves through its actual Snapshot publication.
        self.require()
    def close(self):
        if self.closed: return
        self.promise.close(); self.closed = True
        self.sources, self.records = (), ()
        self.neural = self.recurrent = self.persistent = None
        _FRAME_ORIGINS.pop(self, None)
        if self.promise not in T._RAM_PENDING: _CUSTODY.discard(self); self.promise.frame = None
    def finish_cleanup(self):
        if self.promise.lease is not None or self.promise.active:
            raise RuntimeError("Basic regional output still owns its actual activity reservation")
        self.sources, self.records = (), (); self.neural = self.recurrent = self.persistent = None
        _FRAME_ORIGINS.pop(self, None); _CUSTODY.discard(self)


def _require_liquid_return(frame, state):
    from .basic_liquid import BasicCfCCell, _RETURNED as cfc
    from .basic_ltc import BasicLTCCell, _RETURNED as ltc
    cell = frame.region.liquid.cell
    returns = cfc if type(cell) is BasicCfCCell else ltc if type(cell) is BasicLTCCell else None
    entry = None if returns is None else returns.get(id(state))
    original = None if entry is None else entry[1]()
    if (entry is None or entry[0]() is not state or original is None or original.view is not cell
            or original.domain is not frame.domain or original.step is not frame.step or not original.forward_complete
            or activity_binding(state, allow_grad=frame.step is not None) != entry[2]
            or original.digest(state) != entry[3] or state.requires_grad
            or tuple(state.shape) != (1, frame.region.config.idea_dim)
            or not bool(torch.isfinite(state).all())):
        raise TypeError("Basic regional persistence requires the actual no-grad returned temporal state")


@contextmanager
def _frame(region, neural, recurrent, mode):
    selected = _binding(region)
    if selected is None: yield None; return
    binding, domain = selected
    value = _Frame(_KEY, region, binding, domain, neural, recurrent, mode)
    token = _ACTIVE.set((*_ACTIVE.get(), value))
    from .basic_connected_rng import basic_connected_region_random
    try:
        value.prepare()
        with basic_connected_region_random(region): yield value
        value.require()
    except BaseException as error:
        if value.step is not None: value.step.mark_failed()
        error.retirement_owner = value
        raise
    finally:
        try: value.close()
        finally: _ACTIVE.reset(token)


def maybe_basic_region_observe(region, neural, *, event_key, importance):
    if _binding(region) is None: return NotImplemented
    if neural.ndim == 1: neural = neural.unsqueeze(0)
    if tuple(neural.shape) != (1, region.config.d_model) or torch.is_grad_enabled():
        raise ValueError("Basic regional observation requires one no-grad admitted actual neural state")
    with _frame(region, neural, None, "observe") as frame:
        batch = frame.step.snapshot._regional_activity
        require_basic_connected_activity_batch(batch)
        cue_full = region.recall_projection(neural)
        with frame.activity(): cue = cue_full[0]
        evidence = region._learn_memory(cue, event_key=event_key, importance=importance) if region._learn_memory is not None else None
        with frame.activity(): cue_row = cue.unsqueeze(0)
        adapted = region.idea_adapter(region.memory_bridge(cue_row))
        state, controls = region.liquid(adapted, frame.persistent)
        frame.controls(controls); batch.adopt(frame, state)
        routed, timing = region.router.route(adapted, learn=True,
            threshold_offset=float(controls["threshold_offset"][0]))
        from .connected_regions import ConnectedOmniDecoder
        nested = (region.decoder.observe_experience(neural, event_key=event_key, importance=importance)
            if isinstance(region.decoder, ConnectedOmniDecoder) else None)
        return {"regionId": region.identity.region_id, "eventKey": event_key,
            "memory": evidence, "timing": timing, "activity": routed,
            **({"nestedRegions": nested} if nested is not None else {})}


def maybe_basic_region_condition(region, neural, *, recurrent_state=None, return_state=False):
    from .basic_best_work_reads import host_read
    borrowed = host_read("region-condition", region, neural, recurrent_state, return_state)
    if borrowed is not NotImplemented: return borrowed
    if _binding(region) is None: return NotImplemented
    if (neural.ndim != 3 or neural.shape[-1] != region.config.d_model or min(neural.shape[:2]) < 1
            or type(return_state) is not bool or recurrent_state is not None and
            (type(recurrent_state) is not tuple or len(recurrent_state) != 3)):
        raise ValueError("Basic regional conditioning needs its actual positive causal CPU activity window")
    from .basic_router_runtime import _read_recurrent_activity
    from .basic_connected_best_work import private_condition_activity
    with _frame(region, neural, recurrent_state, "condition") as frame, private_condition_activity(region):
        results = []
        from .basic_preview import basic_preview_fresh_activity
        fresh = basic_preview_fresh_activity(frame.domain)
        with frame.activity():
            if recurrent_state is None:
                state = torch.zeros_like(frame.persistent) if fresh else frame.persistent
                population = frame.origin.activity.values["population.membrane"]
                liquid = state.to(neural).expand(neural.shape[0], -1)
                membrane = (torch.zeros_like(population) if fresh else population).to(neural).unsqueeze(0).expand(neural.shape[0], -1).clone()
                previous = torch.zeros_like(membrane)
            else: liquid, membrane, previous = recurrent_state
        if (tuple(liquid.shape) != (neural.shape[0], region.config.idea_dim)
                or tuple(membrane.shape) != (neural.shape[0], frame.declaration.neurons)
                or tuple(previous.shape) != tuple(membrane.shape)):
            raise ValueError("Basic regional local recurrent activity changed its exact causal geometry")
        for position in range(neural.shape[1]):
            with frame.activity(): value = neural[:, position]
            from .connected_recall_wave import current_connected_recall
            recall = current_connected_recall(region, region._recall)
            if recall is not None:
                query = region.recall_projection(value)
                memories = []
                for row in query:
                    recalled = recall(row.detach())
                    if type(recalled) is not torch.Tensor or recalled.numel() != region.config.vsa_dim:
                        raise ValueError("Basic regional recall needs its exact original neural width")
                    with frame.activity(): memories.append(recalled.to(value))
                with frame.activity(): recalled_rows = torch.stack(memories)
                memory = region.memory_bridge(recalled_rows)
            else: memory = region.memory_bridge(region.recall_projection(value))
            with frame.activity(): value = value + memory
            value = region.idea_adapter(value)
            liquid, controls = region.liquid(value, liquid)
            frame.controls(controls)
            projected_raw = region.router.input_projection(value)
            recurrent_rows = [_read_recurrent_activity(frame, row) for row in previous]
            with frame.activity():
                projected = torch.sigmoid(projected_raw)
                recurrent = torch.stack(recurrent_rows)
                current = projected + 0.35 * recurrent
                membrane = membrane * region.router.population.leak + current
                threshold = torch.clamp(region.router.population.threshold + controls["threshold_offset"], min=0.05).unsqueeze(-1)
                hard = (membrane >= threshold).to(value)
                membrane = membrane - hard * threshold
                soft = torch.sigmoid((current - threshold) * 8.0)
                spikes = hard + soft - soft.detach()
                previous = hard.detach()
                zero = None
                if torch.is_grad_enabled():
                    for name in ("retention", "noise_scale", "ponder_scale"):
                        term = controls[name].reshape(-1)[0] * 0.0
                        zero = term if zero is None else zero + term
            raw = region.router.output_projection(spikes)
            with frame.activity():
                routed = value + 0.25 * torch.tanh(raw)
                result = routed + liquid
                if zero is not None: result = result + zero
                results.append(result)
        with frame.activity(): output = torch.stack(results, dim=1)
        frame.require()
        return (output, (liquid, membrane, previous)) if return_state else output


def prepare_basic_connected_activity_namespace(namespace):
    from .basic_training_namespace import require_basic_namespace_preparation
    require_basic_namespace_preparation(namespace)
    if namespace in _NAMESPACES: raise RuntimeError("Basic regional namespace originals are once-only")
    fields = _fields(namespace.original)
    if not fields: return ()
    values = tuple((binding, weakref.ref(region), region._buffers["liquid_state"], _frontiers(namespace.original)[region])
        for binding, region in fields)
    _NAMESPACES[namespace] = (namespace.original, namespace.policy, namespace.thread, values)
    return tuple(value for _b, _r, value, _recorded in values)


def require_basic_connected_activity_namespace(namespace):
    original = _NAMESPACES.get(namespace)
    if original is None: return
    if (namespace.original is not original[0] or namespace.policy is not original[1]
            or namespace.thread != original[2] or threading.get_ident() != original[2]
            or namespace.original._namespace is not namespace):
        raise BasicSourceIntegrityError("Basic regional namespace lost its original actual COW participant")
    for binding, reference, value, recorded in original[3]:
        if reference() is None: raise BasicSourceIntegrityError("Basic original region retired during private COW")
        _matches(binding.owner, value, recorded)


def bind_basic_connected_activity_namespace(namespace, private):
    from .basic_training_namespace import require_basic_namespace_preparation
    require_basic_namespace_preparation(namespace)
    require_basic_connected_activity_namespace(namespace)
    original = _NAMESPACES.get(namespace)
    if original is None: return
    if namespace.private_domain is not private or private._namespace is not namespace:
        raise TypeError("Basic regional activity COW needs the actual original/private domain pair")
    if private in _FRONTIERS: raise RuntimeError("Basic regional private DATA frontier is once-only")
    values = weakref.WeakKeyDictionary()
    _FRONTIERS[private] = values
    for _binding_, reference, _value, recorded in original[3]: values[reference()] = recorded


def restore_basic_connected_activity_namespace(namespace):
    from .basic_training_namespace import require_basic_namespace_retirement
    require_basic_namespace_retirement(namespace)
    require_basic_connected_activity_namespace(namespace)
    original = _NAMESPACES.get(namespace)
    if original is None: return
    private = namespace.private_domain
    if private is not None and (private._learning_step is not None or private._batch_snapshot is not None):
        raise RuntimeError("Basic regional namespace waits for its actual private Step retirement")
    for _binding_, reference, value, recorded in original[3]:
        region = reference(); region._buffers["liquid_state"] = value
        _frontiers(namespace.original)[region] = recorded
    if private is not None: _FRONTIERS.pop(private, None)


def retire_basic_connected_activity_namespace(namespace):
    from .basic_training_namespace import require_basic_namespace_retirement
    require_basic_namespace_retirement(namespace, restored=True)
    require_basic_connected_activity_namespace(namespace)
    original = _NAMESPACES.get(namespace)
    if original is None: return
    for _binding_, reference, value, _recorded in original[3]:
        if reference()._buffers.get("liquid_state") is not value:
            raise RuntimeError("Basic regional COW metadata waits for its original field restoration")
    _NAMESPACES.pop(namespace, None)


def withdraw_basic_connected_activity(domain):
    from .basic_native_factory import require_basic_domain
    require_basic_domain(domain)
    if domain._phase != "closing" or not domain._busy or domain._learning_step is not None or domain._batch_snapshot is not None:
        raise RuntimeError("Basic regional DATA withdraws only after actual close preflights")
    if domain in _WITHDRAWN: return
    values = _fields(domain, withdrawn=True)
    for binding, region in values: _matches(binding.owner, region._buffers["liquid_state"], _frontiers(domain)[region])
    _WITHDRAWN.add(domain)  # Irrevocable actual closing; no rollback/reusable model claim.
    for _binding_, region in values: region._buffers["liquid_state"] = None


def retire_basic_connected_activity(domain):
    from .basic_native_factory import require_basic_domain
    require_basic_domain(domain)
    if domain not in _WITHDRAWN: return
    if domain._phase != "closing" or not domain._busy or any(not owner._closed for owner in domain._children):
        raise RuntimeError("Basic regional DATA metadata waits for every actual native owner close ACK")
    for _binding_, region in _fields(domain, withdrawn=True):
        if region._buffers.get("liquid_state") is not None: raise RuntimeError("Basic closed regional DATA retained a live output")
        _REGIONS.pop(region, None)
    _FRONTIERS.pop(domain, None); _WITHDRAWN.discard(domain)


__all__ = ["bind_basic_connected_region_activity", "basic_connected_activity_tensors",
    "require_basic_connected_activity_fields", "basic_connected_activity_field",
    "prepare_basic_connected_activity_batch", "require_basic_connected_activity_batch",
    "basic_connected_activity_projection_entry", "basic_connected_activity_cleanup_entry", "basic_connected_activity_output_pending",
    "maybe_basic_region_observe", "maybe_basic_region_condition",
    "prepare_basic_connected_activity_namespace", "bind_basic_connected_activity_namespace",
    "require_basic_connected_activity_namespace", "restore_basic_connected_activity_namespace",
    "retire_basic_connected_activity_namespace", "withdraw_basic_connected_activity", "retire_basic_connected_activity"]
