"""Typed FILE/host custody around the actual Basic7 Brain constructor.

This wrapper creates no replacement model, domain, store, generator or neural
owner. The genuine connected Source builds the real destinations with the
original policy/pager. Its finishing receipt exists ONLY after the actual
AdaptiveBrain.__init__ body returns; saved host DATA keeps its real RAM grant
through the existing host lifetime and original closed-domain retirement.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import inspect
from pathlib import Path
import threading
import uuid
import weakref

import torch

from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError, _BasicOutputStorage, _Fence, _safe_bytes, _tensor_binding
from .basic_substrate import _Admission
from .offload import MutableStateStore, ResourcePolicy


_KEY = object()
_PLANS, _CLOSED = weakref.WeakSet(), weakref.WeakSet()
_ORIGINS, _SOURCES, _BRAINS, _DOMAINS = (weakref.WeakKeyDictionary() for _ in range(4))
_PARENTS, _INDEXES, _GRANTS, _HOST_GRANTS = (weakref.WeakKeyDictionary() for _ in range(4))
_PAGERS, _HOST_SPECS, _VIEW_GRANTS, _GRANT_RETURNS, _SNAPSHOTS = (weakref.WeakKeyDictionary() for _ in range(5))
_HOST_DATA, _BODY_RETURNS, _FINISHED, _FAILED = (weakref.WeakKeyDictionary() for _ in range(4))
_HOST_TRANSFER_ATTEMPTS, _HOST_METADATA_RETIRED = weakref.WeakSet(), weakref.WeakSet()
_FINISH_ENTERED = weakref.WeakSet()
_VIEWS, _VIEW_ORIGINS = weakref.WeakKeyDictionary(), {}
_BY_BRAIN = weakref.WeakKeyDictionary()
_BY_DOMAIN = weakref.WeakKeyDictionary()
_RUNTIME_OUTPUTS, _RUNTIME_ORIGINS = weakref.WeakSet(), weakref.WeakKeyDictionary()
_RUNTIME_GRANTS = weakref.WeakKeyDictionary()
_RUNTIME_VALUES = weakref.WeakKeyDictionary()
_RETIRE_FENCES, _OUTPUT_FENCES, _PLAN_FENCES, _FENCE_ORIGINS, _FENCE_ERRORS = (weakref.WeakKeyDictionary() for _ in range(5))
_FENCE_RETIRED = weakref.WeakSet()
_FINISHING = ContextVar("omni_actual_basic_connected_constructor_return", default=None)
_CUSTODY = set()
_HOST_NAMES = frozenset(("state.liquid", "state.working_memory", "memory_lifecycle.afterimage_vectors",
    "state.starter_action_language_features", "state.starter_action_internal_features", "state.starter_action_targets"))


def _canonical(value):
    from .whole_brain_catalog import canonical
    return canonical(value)


def _digest(value): return hashlib.sha256(_canonical(value)).digest()


def _view_origin(view):
    entry = _VIEW_ORIGINS.get(id(view))
    return None if entry is None or entry[0]() is not view else entry[1]


def _retain_view(view, origin):
    identity = id(view)
    def forgotten(reference):
        current = _VIEW_ORIGINS.get(identity)
        if current is not None and current[0] is reference: _VIEW_ORIGINS.pop(identity, None)
    _VIEW_ORIGINS[identity] = weakref.ref(view, forgotten), origin


def _policy(engine, brain_id, config):
    return ResourcePolicy(engine, ram_reserve_bytes=config.ram_reserve_bytes,
        disk_reserve_bytes=config.disk_reserve_bytes, system_ram_share_percent=config.system_ram_share_percent,
        storage_bytes_per_second=config.storage_bytes_per_second, hardware_tier=config.hardware_tier,
        shared_resource_owner_id=brain_id, shared_storage_pool_bytes=config.storage_pool_bytes,
        device_resource_settings=config.device_resource_settings)


def _hold_host_fence(plan, values, output=None):
    """Retain the EXACT original callback mode BEFORE entry may lose ACK."""
    if plan not in _PLANS or threading.get_ident() != plan.thread:
        raise TypeError("Basic host fence needs its actual original constructor/output actor")
    if output is None:
        if plan in _RETIRE_FENCES: raise RuntimeError("Basic constructor retains its original retirement fence")
    elif output not in _RUNTIME_OUTPUTS or _RUNTIME_ORIGINS.get(output, (None,))[0]() is not plan or output in _OUTPUT_FENCES:
        raise TypeError("Basic output fence has another actual original producer")
    fence = _Fence(values)
    _FENCE_ORIGINS[fence] = plan, output, plan.thread, fence.mode
    _PLAN_FENCES.setdefault(plan, []).append(fence)
    if output is None: _RETIRE_FENCES[plan] = fence
    else: _OUTPUT_FENCES[output] = fence
    return fence


def _enter_host_fence(fence):
    origin = _FENCE_ORIGINS.get(fence)
    if origin is None or fence.mode is not origin[3] or threading.get_ident() != origin[2]:
        raise TypeError("Basic host mode entry lost its actual original custody")
    try: fence.enter()
    except BaseException as error:
        _FENCE_ERRORS[fence] = error
        raise


def _close_host_fence(fence):
    """Cleanup-only actual-stack witness; never force flags/pop a child."""
    if fence in _FENCE_RETIRED: return
    origin = _FENCE_ORIGINS.get(fence)
    if origin is None or fence.mode is not origin[3] or threading.get_ident() != origin[2]:
        raise TypeError("Basic host mode cleanup lost its original private actor")
    plan, output, _thread, mode = origin
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    stack = _get_current_dispatch_mode_stack()
    if mode in stack:
        if not stack or stack[-1] is not mode:
            cause = _FENCE_ERRORS.get(fence) or RuntimeError("Basic host fence awaits a younger actual Source/cleanup mode")
            raise BasicOwnerCleanupPending(plan if output is None else output, cause) from cause
        try:
            # The stack proves the actual entered mode, even if its enter
            # RETURN was lost before _Fence.active changed. Exit THAT mode;
            # never rewrite a mutable active flag or pop a different one.
            mode.__exit__(None, None, None)
        except BaseException as error:
            _FENCE_ERRORS[fence] = error
            raise
    if mode in _get_current_dispatch_mode_stack():
        raise BasicOwnerCleanupPending(plan if output is None else output, RuntimeError("Basic original host mode remains on the actual stack"))
    # Also reconciles an exit ACK loss: the SAME original mode is physically
    # absent. This is cleanup only, not a fresh compute/source/fate receipt.
    _FENCE_RETIRED.add(fence)
    if output is None:
        if _RETIRE_FENCES.get(plan) is not fence: raise RuntimeError("Basic constructor fence custody changed during cleanup")
        _RETIRE_FENCES.pop(plan, None)
    else:
        if _OUTPUT_FENCES.get(output) is not fence: raise RuntimeError("Basic output fence custody changed during cleanup")
        _OUTPUT_FENCES.pop(output, None)
    pending = _PLAN_FENCES[plan]
    pending.remove(fence)
    if not pending: _PLAN_FENCES.pop(plan, None)
    _FENCE_ORIGINS.pop(fence, None); _FENCE_ERRORS.pop(fence, None)


def retry_basic_connected_host_fences(brain, domain):
    """Real Domain/wrapper cleanup only; no body/Source/adoption replay."""
    plan = _BY_DOMAIN.get(domain)
    if plan is None or not _PLAN_FENCES.get(plan): return
    if (_BRAINS.get(plan) is not brain or _DOMAINS.get(plan) is not domain or plan.thread != threading.get_ident()
            or domain._learning_step is not None or domain._batch_snapshot is not None or domain._namespace is not None):
        raise BasicOwnerCleanupPending(plan, RuntimeError("Basic host mode still belongs to an actual live phase/namespace"))
    from .basic_packed_owner import BasicReadSource, _SOURCES as sources
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    while _PLAN_FENCES.get(plan):
        original = _PLAN_FENCES[plan][-1]
        stack = _get_current_dispatch_mode_stack()
        if original.mode not in stack or stack[-1] is original.mode:
            _close_host_fence(original)
            continue
        # Select ONLY the authenticated child whose own original mode is
        # ACTUALLY top now, not domain/owner enumeration order. Starting a
        # new owner.retry_cleanup would put a new mode above our old one.
        top = stack[-1] if stack else None
        children = []
        for owner in domain._children:
            child = owner._active_source
            if (type(child) is BasicReadSource and child in sources and child._owner is owner
                    and child._operation == "cleanup" and child._thread == plan.thread
                    and child._fence is not None and child._fence.mode is top):
                children.append(child)
        if len(children) != 1:
            _close_host_fence(original)  # Retain/refuse the still-younger unknown/foreign mode.
        else: children[0].close()


class _Plastic(Mapping):
    """Only the SAME admitted host destinations, never learned/control reload."""
    def __init__(self, plan): self.plan, self.destination_bytes_read = plan, 0
    def __iter__(self): return iter(sorted(self.plan.host_names))
    def __len__(self): return len(self.plan.host_names)
    def __contains__(self, name): return name in self.plan.host_names
    def __getitem__(self, name):
        if name not in self.plan.host_names: raise KeyError(name)
        return self.plan.host_value(name)


class BasicConnectedBrainPlan:
    def __init__(self, key, storage_path, brain_id, config, *, loading, cancelled=None, metadata_scope=None):
        if key is not _KEY: raise TypeError("Basic connected constructor wrappers have no caller/JSON issuer")
        from .config import OmniConfig
        if (type(config) is not OmniConfig or type(loading) is not bool or type(brain_id) is not str or not brain_id
                or cancelled is not None and not callable(cancelled) or metadata_scope is not None and not callable(metadata_scope)):
            raise TypeError("Basic connected constructor needs its actual config/id/control callbacks")
        self.storage_path, self.brain_id = Path(storage_path).resolve(), brain_id
        self.engine_path = self.storage_path / "engine"
        self.config, self.loading = config, loading
        self.thread, self.busy, self.closed = threading.get_ident(), False, False
        self.cancelled, self.metadata_scope = cancelled, metadata_scope
        self.source = self.domain = self.brain = self.pager = None
        self.metadata = self.pointer = self.generation = self.record = None
        self.core_reader = self.plastic_reader = self.plastic = None
        self.host_admission = None; self.host_names = frozenset(); self.host_specs = ()
        self.host_values, self.host_bindings = {}, {}
        self.snapshots = ()
        self.cache_directory = self.engine_path / "state" / "live-substrate-cache" / uuid.uuid4().hex
        _PLANS.add(self); _CUSTODY.add(self)
        _PARENTS[self] = (); _INDEXES[self] = None; _GRANTS[self] = None
        _HOST_GRANTS[self] = None; _HOST_DATA[self] = {}
        _PAGERS[self] = None; _VIEW_GRANTS[self] = None; _SNAPSHOTS[self] = self.snapshots
        _RUNTIME_VALUES[self] = {}
        self.policy = _policy(self.engine_path, brain_id, config)
        self.store = MutableStateStore(self.engine_path / "state", brain_id, self.policy)
        _ORIGINS[self] = (self.storage_path, brain_id, self.engine_path, config, _digest(config.to_dict()), loading,
            self.thread, self.policy, self.store, self.cache_directory, cancelled, metadata_scope,
            self.host_values, self.host_bindings)
        grant = _Admission(self.policy); _GRANTS[self] = grant
        self._reserve(grant, 131072, "Basic actual connected constructor wrapper metadata")

    def _reserve(self, grant, amount, purpose):
        self.require()
        if self.busy: raise RuntimeError("Basic connected constructor admission cannot reenter")
        self.busy = True
        try: grant.reserve(_safe_bytes(amount), purpose)
        finally: self.busy = False
        from .basic_brain_restore import _require_admission
        _GRANT_RETURNS[grant] = _require_admission(grant, self.policy, database=True)
        self.require()

    def require(self):
        origin = _ORIGINS.get(self)
        if (type(self) is not BasicConnectedBrainPlan or self not in _PLANS or self in _CLOSED or origin is None
                or self.storage_path is not origin[0] or self.brain_id != origin[1] or self.engine_path is not origin[2]
                or self.config is not origin[3] or _digest(self.config.to_dict()) != origin[4] or self.loading is not origin[5]
                or threading.get_ident() != origin[6] or self.thread != origin[6] or self.policy is not origin[7]
                or self.store is not origin[8] or self.cache_directory is not origin[9]
                or self.cancelled is not origin[10] or self.metadata_scope is not origin[11]
                or self.host_values is not origin[12] or self.host_bindings is not origin[13]
                or self.source is not _SOURCES.get(self) or self.host_admission is not _HOST_GRANTS.get(self)
                or self.pager is not _PAGERS.get(self) or self.snapshots is not _SNAPSHOTS.get(self)):
            raise BasicSourceIntegrityError("Basic connected constructor lost its original private policy/path/config custody")
        spec = _HOST_SPECS.get(self)
        if spec is not None and (self.host_names is not spec[0] or self.host_specs is not spec[1]):
            raise BasicSourceIntegrityError("Basic connected host replaced its actual pre-admitted selected tensor inventory")
        from .basic_brain_restore import _require_admission
        for grant in (_GRANTS.get(self), _HOST_GRANTS.get(self), _VIEW_GRANTS.get(self)):
            if grant is not None and grant in _GRANT_RETURNS:
                _require_admission(grant, self.policy, expected=_GRANT_RETURNS[grant])
        if self.cancelled is not None and self.cancelled(): raise InterruptedError("Basic connected constructor cancelled")
        return self

    def _accept_source(self, source):
        from .basic_connected_factory import require_basic_connected_source
        require_basic_connected_source(source)
        if self.source is not None or source.policy is not self.policy or source.pager is not self.pager or source.source_id != self.brain_id:
            raise TypeError("Basic constructor cannot adopt another actual Source/policy/pager")
        _SOURCES[self] = source; self.source = source
        # Fresh aggregate geometry is derived by the real Source, never by a
        # caller descriptor/shape override. Cold keeps the reviewed config IS.
        self.config = source.config
        origin = _ORIGINS[self]
        _ORIGINS[self] = (*origin[:3], self.config, _digest(self.config.to_dict()), *origin[5:])
        self.require()

    def constructor_policy(self, brain, config):
        self.require()
        from .brain import AdaptiveBrain
        if (type(brain) is not AdaptiveBrain or config is not self.config or self.busy
                or brain.brain_id != self.brain_id or brain.storage_path != self.storage_path
                or self in _BODY_RETURNS or self.brain not in (None, brain)):
            raise TypeError("Basic connected constructor policy needs its actual original Brain/config")
        previous = _BRAINS.get(self)
        if previous is not None and previous is not brain: raise TypeError("Basic connected wrapper cannot replace its original Brain")
        _BRAINS[self] = brain; _BY_BRAIN[brain] = self; self.brain = brain
        return self.policy

    def constructor_pager(self, brain, **callbacks):
        self.require()
        if brain is not _BRAINS.get(self) or self.busy: raise TypeError("Basic connected pager belongs to another actual Brain")
        if self.loading: return None
        allowed = {"cpu_hot_bytes", "reserve_disk", "reserve_admission", "resource_pause", "budget_provider"}
        if set(callbacks) - allowed or self.pager._owners or self.pager._closed:
            raise RuntimeError("Basic fresh pager callbacks bind only before ANY actual owner exists")
        for name, value in callbacks.items(): setattr(self.pager, name, value)
        return self.pager

    def _capture_domain(self):
        source = _SOURCES.get(self)
        if source is None or source.domain is None: return None
        from .basic_connected_factory import require_basic_connected_memory_host
        domain = source.domain
        if self not in _DOMAINS:
            require_basic_connected_memory_host(source, domain)
            _DOMAINS[self] = domain
            _BY_DOMAIN[domain] = self
        elif _DOMAINS[self] is not domain:
            raise BasicSourceIntegrityError("Basic connected wrapper replaced its actual original domain")
        self.domain = domain
        return domain

    def _prepare_host(self):
        self.require()
        if self.host_admission is not None: raise RuntimeError("Basic connected host allocation is once-only")
        source = self.source
        from .basic_connected_factory import require_basic_connected_source
        require_basic_connected_source(source)
        if self.loading:
            selected = _PARENTS[self][0]
            reader = selected.readers["plasticity"]
            self.host_names = frozenset(set(reader.specs) & _HOST_NAMES)
            self.host_specs = tuple((name, reader.specs[name].dtype, reader.specs[name].shape, reader.specs[name].byte_count)
                for name in sorted(self.host_names))
            self.core_reader, self.plastic_reader = selected.readers["core"], reader
            self.metadata, self.pointer, self.generation, self.record = selected.metadata, selected.metadata["mutable_state"], selected.generation, selected.record
        else:
            self.host_names = frozenset(("state.liquid",))
            self.host_specs = (("state.liquid", torch.float32, (1, self.config.idea_dim), 4 * self.config.idea_dim),)
        _HOST_SPECS[self] = self.host_names, self.host_specs
        from .root_metadata_publication import _bound
        metadata_bytes = sum(_bound(metadata) for parent in _PARENTS[self] for metadata in parent.metadata_tree.values())
        metadata_grant = _Admission(self.policy); _VIEW_GRANTS[self] = metadata_grant
        self._reserve(metadata_grant, 131072 + 16 * metadata_bytes, "Basic actual retained regional metadata lifetime")
        grant = _Admission(self.policy); _HOST_GRANTS[self] = grant; self.host_admission = grant
        self._reserve(grant, 131072 + 2 * sum(item[3] for item in self.host_specs), "Basic actual connected host DATA")
        self.source.require()
        self.plastic = _Plastic(self)

    def construct_for(self, brain):
        self.require()
        if (brain is not _BRAINS.get(self) or brain.resource_policy is not self.policy or self.busy
                or self.domain is not None or self in _BODY_RETURNS):
            raise TypeError("Basic connected construction cannot replace/replay its original host")
        if self.loading:
            from .basic_connected_factory import prepare_saved_basic_connected_source
            if self.source is not None or self.pager is not None: raise RuntimeError("Basic saved Source prepares only at its actual Brain pager")
            self.pager = brain.core_pager
            _PAGERS[self] = self.pager
            if self.pager.shared_resource_policy is not self.policy: raise TypeError("Basic saved pager belongs to another policy")
            self._accept_source(prepare_saved_basic_connected_source(_PARENTS[self][0], self.config, self.policy, self.pager))
        elif brain.core_pager is not self.pager:
            raise TypeError("Basic fresh constructor replaced its actual preowned pager")
        self._prepare_host()
        try:
            self.source.construct_deferred_for(brain)
            self._capture_domain()
            self.source.complete_deferred_for(brain)
            self._capture_domain()
            self.host_value("state.liquid")
            return self.domain
        finally: self._capture_domain()

    def host_value(self, name):
        self.require()
        if name not in self.host_names: raise KeyError(name)
        self._require_loaded_binding()
        value = self.host_values.get(name)
        if value is None:
            from .basic_brain_restore import _require_admission
            _require_admission(self.host_admission, self.policy, database=True)
            spec = next(item for item in self.host_specs if item[0] == name)
            if name == "state.liquid":
                value = self.source.root_liquid
                if type(value) is not torch.Tensor: raise RuntimeError("Basic Source did not return its actual root liquid DATA")
            else: value = torch.empty(spec[2], dtype=spec[1], device="cpu")
            self.host_values[name] = value  # Retain actual destination BEFORE FD/copy callbacks.
            if name != "state.liquid":
                self.plastic_reader.copy_into(name, value, on_chunk=lambda: self.require())
            if self.loading:
                parent = _PARENTS[self][0]
                expected = parent.tensor_digests.get(("plasticity", name))
                if expected is None or self.domain._children[0]._digest(value).hex() != expected:
                    raise BasicSourceIntegrityError("Basic connected host differs from its original selected FD tensor")
            if (value.dtype != spec[1] or tuple(value.shape) != spec[2] or value.device.type != "cpu"
                    or value.requires_grad or not value.is_contiguous()):
                raise BasicSourceIntegrityError("Basic connected host changed its actual typed destination")
            if value.is_floating_point():
                flat = value.reshape(-1)
                for start in range(0, flat.numel(), 128):
                    if not bool(torch.isfinite(flat[start:start + 128]).all()): raise ValueError("Basic restored host DATA is non-finite")
            entry = value, _tensor_binding(value), self.domain._children[0]._digest(value)
            _HOST_DATA[self][name] = entry; self.host_bindings[name] = entry[1:]
            self.plastic.destination_bytes_read += spec[3]
        entry = _HOST_DATA[self].get(name)
        if (entry is None or value is not entry[0] or _tensor_binding(value) != entry[1]
                or self.domain._children[0]._digest(value) != entry[2]):
            raise BasicSourceIntegrityError("Basic admitted connected host DATA changed before its actual adoption")
        return value

    def install_loaded_regions_view(self, brain):
        self.require(); self.source.require_loaded()
        if brain is not _BRAINS.get(self) or brain.__dict__.get("_basic_native_domain") is not self.domain:
            raise TypeError("Basic regional metadata view needs the actual loaded one-Root host")
        if self in _VIEWS:
            view = _VIEWS[self]
            require_basic_connected_regions_view(brain, view, self.domain)
            return view
        from .full_merge import LoadedConnectedRegions
        from .basic_connected_memory import basic_connected_memory_roots
        memories = dict(basic_connected_memory_roots(self.domain))
        def make(nodes, decoder, modalities, descriptor):
            if len(nodes) != len(decoder.regions):
                raise BasicSourceIntegrityError("Basic retained view lost an actual complete regional constructor")
            regional, metadata, nested = {}, {}, {}
            for node, region in zip(nodes, decoder.regions):
                if region.identity is not node.identity: raise BasicSourceIntegrityError("Basic retained view changed its actual regional identity")
                memory = memories.get(node.prefix + "memory")
                if memory is None: raise RuntimeError("Basic regional view omitted an actual plain memory")
                key = region.identity.region_id
                regional[key] = memory; metadata[key] = node.source.metadata_tree[node.ancestry]
                if node.children:
                    nested[key] = make(node.children, region.decoder, region.modalities, metadata[key]["connected_regions"])
            view = LoadedConnectedRegions(descriptor, decoder, modalities, regional, metadata, [],
                {key: self.engine_path for key in regional}, nested=nested)
            _retain_view(view, (weakref.ref(self), self.domain, weakref.ref(brain), descriptor, _digest(descriptor),
                decoder, modalities, regional, tuple(regional.items()), metadata, _digest(metadata),
                view.index_owners, view.graph_sources, tuple(view.graph_sources.items()), nested, tuple(nested.items())))
            return view
        view = make(self.source.plan.nodes, brain.decoder, brain.modalities, self.source.connected_regions)
        _VIEWS[self] = view; brain._connected_regions = view
        require_basic_connected_regions_view(brain, view, self.domain)
        return view

    def complete_load(self, brain):
        self.require(); self._require_loaded_binding()
        if brain is not self.brain or not self.loading: raise TypeError("Basic saved host completion belongs to another original constructor")
        _HOST_TRANSFER_ATTEMPTS.add(self)
        from .basic_host_phase import retain_basic_restored_host_activity
        retain_basic_restored_host_activity(self, brain, self.host_admission)
        self._retire_constructor_grant()
        self.source.close_completed(brain)
        self._close_constructor_metadata()

    def complete_merge(self, brain):
        self._require_runtime_adoption(brain)
        if brain is not self.brain or self.loading: raise TypeError("Basic fresh merge completion belongs to another actual constructor")
        _HOST_TRANSFER_ATTEMPTS.add(self)
        from .basic_host_phase import retain_basic_restored_host_activity
        retain_basic_restored_host_activity(self, brain, self.host_admission)
        self._retire_constructor_grant()
        self.source.close_completed(brain)
        self._close_constructor_metadata()

    def runtime_metadata(self, brain, snapshots):
        self._require_runtime_adoption(brain)
        if type(snapshots) is not tuple or len(snapshots) != len(self.snapshots) or any(a is not b for a, b in zip(snapshots, self.snapshots)):
            raise TypeError("Basic runtime adoption changed its actual Main/Source parent set")
        return {parent.parent_id: parent.metadata for parent in _PARENTS[self]}

    def _require_runtime_adoption(self, brain):
        self.require()
        if (self.loading or _FINISHED.get(self) is not _BODY_RETURNS.get(self) or self not in _FINISHED
                or brain is not _BRAINS.get(self) or self.domain is not _DOMAINS.get(self)
                or self.domain._phase != "ready" or self.domain._learning_step is not None
                or self.domain._batch_snapshot is not None or self.domain._namespace is not None or self.busy
                or _PLAN_FENCES.get(self)):
            raise TypeError("Basic runtime parent DATA needs its actual finished still-held fresh constructor")
        from .basic_connected_factory import require_basic_connected_source
        require_basic_connected_source(self.source, self.domain)

    def _require_loaded_binding(self):
        """The actual completed loader receipt, not another full-core scan."""
        from .basic_connected_factory import require_basic_connected_source, _LOADED_RETURNS
        require_basic_connected_source(self.source, self.domain)
        returned = _LOADED_RETURNS.get(self.source)
        if (returned is None or returned[0] is not _DOMAINS.get(self) or returned[0] is not self.domain
                or returned[1] is not _BRAINS.get(self) or returned[1] is not self.brain
                or returned[2] is not self.source.plan):
            raise TypeError("Basic host DATA requires its actual original completed loader RETURN")

    @contextmanager
    def runtime_activity(self, brain, byte_count, purpose, *, values=()):
        self._require_runtime_adoption(brain)
        if type(byte_count) is not int or byte_count < 0 or type(purpose) is not str or not purpose:
            raise ValueError("Basic runtime activity requires its exact bounded allocation/purpose")
        owner = self.domain._owners.get("memory_bridge")
        if owner is None: raise RuntimeError("Basic host DATA lost its actual one-Root native owner")
        from .basic_activity import activity_binding
        sources = tuple(values)
        before = tuple((activity_binding(value), owner._activity_digest(value)) for value in sources)
        self.busy = True
        try: owner.retry_cleanup()  # Real cleanup Source; NO outer Torch mode spans it.
        finally: self.busy = False
        if tuple((activity_binding(value), owner._activity_digest(value)) for value in sources) != before:
            raise BasicSourceIntegrityError("Basic host source changed during original weak-output cleanup")
        self._require_runtime_adoption(brain)
        output = _RuntimeOutput(self, owner, _safe_bytes(byte_count + 65536))
        fence = _hold_host_fence(self, sources, output)
        try:
            self.busy = True
            try:
                _enter_host_fence(fence)
                from .basic_tables import _reserve
                _reserve(output, output.amount, "Basic actual connected host activity: " + purpose)
                _RUNTIME_GRANTS[output] = output.lease
            finally:
                self.busy = False
                _close_host_fence(fence)
            if tuple((activity_binding(value), owner._activity_digest(value)) for value in sources) != before:
                raise BasicSourceIntegrityError("Basic host source changed during actual RAM admission")
            self._require_runtime_adoption(brain)
            yield output
            self._require_runtime_adoption(brain)
        finally: output.close()

    def runtime_parent_tensor(self, brain, parent_id, name):
        self._require_runtime_adoption(brain)
        if name not in _HOST_NAMES: return None
        parent = next((parent for parent in _PARENTS[self] if parent.parent_id == parent_id), None)
        if parent is None or parent.policy is not self.policy: raise TypeError("Basic runtime tensor belongs to another actual parent FD")
        parent.require(); reader = parent.readers["plasticity"]
        spec = reader.specs.get(name)
        if spec is None: return None
        with self.runtime_activity(brain, spec.byte_count, "original parent " + name) as output:
            value = torch.empty(spec.shape, dtype=spec.dtype, device="cpu")
            output.bind(value)
            reader.copy_into(name, value, on_chunk=lambda: self._require_runtime_adoption(brain))
            expected = parent.tensor_digests.get(("plasticity", name))
            if expected is None or output.owner._digest(value).hex() != expected:
                raise BasicSourceIntegrityError("Basic runtime host tensor lost its original held-FD bytes")
            output.bind(value)  # Actual completed FD copy/version/digest RETURN, not its pre-copy destination.
            return value

    def _close_constructor_metadata(self):
        from .basic_connected_factory import _CLOSED as source_closed
        if self.source not in source_closed: raise RuntimeError("Basic wrapper metadata waits for actual Source/FD retirement ACK")
        self.core_reader = self.plastic_reader = self.plastic = None
        self.metadata = self.pointer = self.generation = self.record = None
        self.snapshots = ()
        _SNAPSHOTS[self] = self.snapshots
        _PARENTS[self] = (); _INDEXES[self] = None
        if self.brain is not None and self.brain.__dict__.get("_basic_restore_source") is self:
            self.brain.__dict__.pop("_basic_restore_source")
        if _GRANTS.get(self) is not None:
            raise RuntimeError("Basic constructor metadata grant must retire before original Source/FD closure")
        # The actual host, not this finished FILE wrapper, now owns these
        # tensors. Do not pin old tensors after a later real HostPhase OLD
        # transfers new activity and retires this original host grant.
        self.host_values.clear(); self.host_bindings.clear(); _HOST_DATA[self].clear()

    def _retire_constructor_grant(self):
        """Release only while the real original Source/readback still exists."""
        self.require(); self._require_loaded_binding()
        grant = _GRANTS.get(self)
        if grant is None: return
        before = basic_connected_host_retirement_records(self.source, self.brain)
        from .basic_connected_factory import _ACTIVITY_RESULTS, _CONTROL_RESULTS
        values = tuple(value for owner in self.domain._owners.values() for _name, value in owner._canonical())
        values += tuple(item[1] for item in _ACTIVITY_RESULTS[self.source])
        controls = _CONTROL_RESULTS.get(self.source, {})
        values += tuple(item[2] for item in controls.values())
        values += tuple(value for value, _binding, _digest_ in before)
        self.source.require_loaded()
        fence = _hold_host_fence(self, values); self.busy = True
        try:
            _enter_host_fence(fence)
            grant.close()
            _GRANT_RETURNS.pop(grant, None); _GRANTS[self] = None  # Actual close RETURN, before final readback.
        finally:
            self.busy = False
            _close_host_fence(fence)
        self.source.require_loaded()
        after = basic_connected_host_retirement_records(self.source, self.brain)
        if (len(after) != len(before) or any(a[0] is not b[0] or a[1:] != b[1:] for a, b in zip(after, before))):
            raise BasicSourceIntegrityError("Basic constructor grant release changed actual completed host destinations")

    def close(self):
        """Preparation-failure cleanup only; never replace a live/unknown Root."""
        if self in _CLOSED: return
        if self.thread != threading.get_ident() or self.busy: raise RuntimeError("Basic constructor cleanup cannot reenter")
        domain = self._capture_domain()
        if domain is not None:
            retry_basic_connected_host_fences(self.brain, domain)
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic connected wrapper retains its actual Brain/domain until real close ACK"))
        if self.source is not None: self.source.close()
        else:
            for parent in reversed(_PARENTS.get(self, ())): parent.close()
            index = _INDEXES.get(self)
            if index is not None: index.close()
        if self.pager is not None:
            if self.pager._owners: raise RuntimeError("Basic failed wrapper still owns actual neural pager state")
            self.pager.close()
        for grant in (_HOST_GRANTS.get(self), _VIEW_GRANTS.get(self), _GRANTS.get(self)):
            if grant is not None: grant.close(); _GRANT_RETURNS.pop(grant, None)
        _CLOSED.add(self); self.closed = True; _CUSTODY.discard(self)


def _prepare_failed(plan, error):
    _FAILED[plan] = error
    error.basic_connected_constructor_owner = plan
    if getattr(error, "retirement_owner", None) is None: error.retirement_owner = plan
    try: plan.close()
    except BaseException as cleanup: error.basic_connected_constructor_cleanup_error = cleanup


def prepare_fresh_basic_connected_brain(storage_path, brain_id, parent_declarations, settings, *, cancelled, metadata_scope, sizing=None):
    from .native_core_paging import NativeCorePager
    from .basic_connected_provenance import open_basic_connected_parent_index
    from .basic_connected_source import open_basic_connected_parent
    from .basic_connected_factory import prepare_basic_connected_source
    plan = object.__new__(BasicConnectedBrainPlan)
    try:
        BasicConnectedBrainPlan.__init__(plan, _KEY, storage_path, brain_id, settings, loading=False,
            cancelled=cancelled, metadata_scope=metadata_scope)
        declarations = tuple(parent_declarations)
        index = open_basic_connected_parent_index(plan.storage_path, declarations, plan.policy,
            metadata_scope=metadata_scope, cancelled=cancelled)
        _INDEXES[plan] = index
        for declaration in declarations:
            engine = plan.storage_path.joinpath(*declaration["enginePath"].split("/")).resolve()
            engine.relative_to(plan.storage_path)
            parent = open_basic_connected_parent(engine, parent_id=declaration["brainId"],
                metadata_sha256=index.metadata_sha256(declaration["brainId"]), policy=plan.policy,
                metadata_scope=metadata_scope, cancelled=cancelled)
            _PARENTS[plan] += (parent,)
        plan.pager = NativeCorePager(plan.cache_directory / "native-core", cpu_hot_bytes=0,
            accelerator_hot_bytes=0, reserve_disk=plan.policy.require_disk, resource_policy=plan.policy)
        _PAGERS[plan] = plan.pager
        source = prepare_basic_connected_source(plan.storage_path, brain_id, _PARENTS[plan], settings, plan.policy, plan.pager,
            sizing={"source": "preserved-parent-file-recipe", "deviceFitVerified": False} if sizing is None else sizing,
            parent_index=index)
        plan._accept_source(source)
        from .full_merge import ParentRegionSnapshot
        aliases = {item["parentId"]: item for item in source.connected_regions["parents"]}
        regions = {item["regionId"]: item for item in source.connected_regions["regions"]}
        snapshots = []
        for parent in _PARENTS[plan]:
            alias = aliases[parent.parent_id]; region = regions[alias["regionId"]]
            snapshots.append(ParentRegionSnapshot(parent.parent_id, alias["regionId"], index.seals[parent.parent_id].engine_path,
                index.seals[parent.parent_id].generation_sha256, region["neuralSha256"], parent.metadata["config"],
                parent.generation["roles"]["core"]["sha256"], parent.generation["roles"]["plasticity"]["sha256"],
                index.metadata_sha256(parent.parent_id)))
        plan.snapshots = tuple(snapshots)
        _SNAPSHOTS[plan] = plan.snapshots
        return plan
    except BaseException as error:
        if plan in _PLANS: _prepare_failed(plan, error)
        raise


def prepare_saved_basic_connected_brain(storage_path, metadata, runtimeConfig):
    from .whole_brain_catalog import InspectionScratch, read_owned_json
    from .basic_connected_source import open_basic_connected_parent
    from .runtime_load_config import REVIEWED_CONFIG_FIELDS
    brain_id = metadata.get("brain_id") if type(metadata) is dict else None
    plan = object.__new__(BasicConnectedBrainPlan)
    try:
        BasicConnectedBrainPlan.__init__(plan, _KEY, storage_path, brain_id, runtimeConfig, loading=True)
        with InspectionScratch(plan.policy.reserve_ram) as scratch:
            original, raw_sha = read_owned_json(plan.engine_path, "brain.json", admit=scratch.admit)
            if _canonical(original) != _canonical(metadata): raise BasicSourceIntegrityError("Basic saved wrapper did not receive the actual current selected Root")
            before, after = original["config"], runtimeConfig.to_dict()
            if any(before.get(name) != after.get(name) for name in set(before) | set(after) if name not in REVIEWED_CONFIG_FIELDS):
                raise ValueError("Basic saved wrapper may adopt resource-only runtime settings, not neural geometry")
            del original, before, after
        parent = open_basic_connected_parent(plan.engine_path, parent_id=brain_id, metadata_sha256=raw_sha, policy=plan.policy)
        _PARENTS[plan] = (parent,)
        if parent.record.get("format") != "omni-basic-native-connected-domain-state":
            raise ValueError("Basic7 saved wrapper cannot load a solo6 or another model family")
        plan.metadata, plan.pointer, plan.generation, plan.record = parent.metadata, parent.metadata["mutable_state"], parent.generation, parent.record
        return plan
    except BaseException as error:
        if plan in _PLANS: _prepare_failed(plan, error)
        raise


def require_basic_connected_constructor(plan, brain_id, storage_path, config, *, loading_checkpoint):
    if type(plan) is not BasicConnectedBrainPlan or plan not in _PLANS: raise TypeError("Basic7 requires its actual private FILE constructor wrapper")
    plan.require()
    if (type(loading_checkpoint) is not bool or plan.loading is not loading_checkpoint or plan.brain_id != str(brain_id)
            or plan.storage_path != Path(storage_path).resolve() or plan.config is not config):
        raise TypeError("Basic7 constructor replaced its original id/path/config/loading source")
    return plan


def require_basic_connected_constructor_return(source, brain):
    finishing = _FINISHING.get()
    if type(finishing) is not tuple or len(finishing) != 4: raise TypeError("Basic7 finishing needs the actual constructor body RETURN")
    plan, actual_source, actual_brain, returned = finishing
    if (plan not in _PLANS or actual_source is not source or actual_brain is not brain or _SOURCES.get(plan) is not source
            or _BRAINS.get(plan) is not brain or _BODY_RETURNS.get(plan) is not returned
            or returned[:3] != (brain, source, plan.domain) or returned[3] is not None
            or source.domain is not plan.domain or source.brain is not brain or plan.thread != threading.get_ident()):
        raise TypeError("Basic7 finishing substituted its original method/Source/Brain return")
    frame = inspect.currentframe()
    try:
        caller = None if frame is None else frame.f_back
        if (caller is None or caller.f_code is not type(source).finish_constructor.__code__
                or caller.f_locals.get("self") is not source or caller.f_locals.get("brain") is not brain
                or plan in _FINISH_ENTERED):
            raise RuntimeError("Basic7 finishing receipt is only the original once-only constructor-return continuation")
    finally: del frame
    _FINISH_ENTERED.add(plan)
    return plan


def run_basic_connected_constructor(method, brain, brain_id, storage_path, config, args, kwargs):
    plan = require_basic_connected_constructor(kwargs.get("_basic_connected_plan"), brain_id, storage_path, config,
        loading_checkpoint=kwargs.get("_loading_checkpoint", False))
    from .brain import AdaptiveBrain
    expected = getattr(AdaptiveBrain.__init__, "__wrapped__", None)
    if (type(brain) is not AdaptiveBrain or method is not expected
            or inspect.unwrap(method) is not inspect.unwrap(AdaptiveBrain.__init__) or plan in _BODY_RETURNS):
        raise TypeError("Basic7 wrapper invokes only its actual once-only original Brain.__init__ body")
    try:
        result = method(brain, brain_id, storage_path, config, *args, **kwargs)
        plan._capture_domain()
        if result is not None or plan.domain is None or brain is not _BRAINS.get(plan):
            raise RuntimeError("Basic7 actual constructor returned without its original loaded Brain/domain")
        returned = (brain, plan.source, plan.domain, result)
        _BODY_RETURNS[plan] = returned  # ONLY after the real __init__ invocation RETURN.
        token = _FINISHING.set((plan, plan.source, brain, returned))
        try:
            plan.source.finish_constructor(brain)
            _FINISHED[plan] = returned
        finally: _FINISHING.reset(token)
        return result
    except BaseException as error:
        _FAILED[plan] = error; error.basic_connected_constructor_owner = plan
        if getattr(error, "retirement_owner", None) is None: error.retirement_owner = plan
        try:
            plan._capture_domain()
            if brain.__dict__.get("config") is config: brain.close()
            else: plan.close()
        except BaseException as cleanup: error.basic_connected_constructor_cleanup_error = cleanup
        raise


def require_basic_connected_host_source(plan, domain):
    plan.require()
    if (_DOMAINS.get(plan) is not domain or plan.domain is not domain or _BRAINS.get(plan) is not plan.brain
            or _FINISHED.get(plan) is not _BODY_RETURNS.get(plan) or plan not in _FINISHED):
        raise TypeError("Basic7 host handoff needs its actual finished original constructor")
    plan.source.require_loaded()
    for name in plan.host_names: plan.host_value(name)
    return plan


def require_basic_connected_host_transfer_attempt(plan):
    if type(plan) is not BasicConnectedBrainPlan or plan not in _PLANS or plan not in _HOST_TRANSFER_ATTEMPTS:
        raise TypeError("Basic7 host cleanup has no actual original transfer attempt")
    return plan


def basic_connected_host_retirement_records(actualSource, actualBrain):
    """Completed host DATA custody only, including original SUCCESS cleanup.

    No live parent FD/deep loader check occurs here. The actual constructor
    and host handoff RETURN receipts already exist. Source retirement may
    keep/check these SAME current tensors after original FDs have closed;
    nothing here grants a new Source, compute, restore or model-ready state.
    """
    plan = _BY_BRAIN.get(actualBrain)
    if (type(plan) is not BasicConnectedBrainPlan or plan not in _PLANS
            or _SOURCES.get(plan) is not actualSource or plan.source is not actualSource
            or _BRAINS.get(plan) is not actualBrain or plan.brain is not actualBrain
            or _DOMAINS.get(plan) is not actualSource.domain or plan.domain is not actualSource.domain
            or _FINISHED.get(plan) is not _BODY_RETURNS.get(plan) or plan not in _FINISHED
            or threading.get_ident() != plan.thread):
        raise TypeError("Basic7 host retirement has no actual original finished wrapper/source")
    from .basic_connected_factory import require_basic_connected_memory_host
    require_basic_connected_memory_host(actualSource, plan.domain)
    from .basic_host_phase import require_basic_restored_host_activity
    require_basic_restored_host_activity(plan, actualBrain, _HOST_GRANTS.get(plan))
    origin = _ORIGINS.get(plan)
    if (origin is None or plan.host_values is not origin[12] or plan.host_bindings is not origin[13]
            or plan.host_admission is not _HOST_GRANTS.get(plan)
            or _HOST_SPECS.get(plan) != (plan.host_names, plan.host_specs)):
        raise BasicSourceIntegrityError("Basic7 original host retirement DATA mirrors changed")
    anchor = plan.domain._children[0]
    entries = _HOST_DATA[plan]
    if set(plan.host_values) != set(plan.host_names) or set(entries) != set(plan.host_names):
        raise BasicSourceIntegrityError("Basic7 host retirement lost an actual loaded destination")
    records = []
    for name in sorted(plan.host_names):
        value, binding, digest = entries[name]
        if (plan.host_values.get(name) is not value or _tensor_binding(value) != binding
                or anchor._digest(value) != digest or plan.host_bindings.get(name) != (binding, digest)):
            raise BasicSourceIntegrityError("Basic7 original loaded host changed during normal Source retirement")
        records.append((value, binding, digest))
    def same_view(actual, expected):
        return type(actual) is torch.Tensor and _tensor_binding(actual)[1:] == _tensor_binding(expected)[1:]
    direct = {"state.liquid": "liquid_state", "state.starter_action_language_features": "_starter_action_language_cache",
        "state.starter_action_internal_features": "_starter_action_internal_cache", "state.starter_action_targets": "_starter_action_target_cache"}
    for name, field in direct.items():
        expected, current = plan.host_values.get(name), actualBrain.__dict__.get(field)
        if expected is not None and not same_view(current, expected) or expected is None and current is not None:
            raise BasicSourceIntegrityError("Basic7 host retirement changed its actual live destination: " + field)
    for name, values, limit in (("state.working_memory", actualBrain.working_memory, actualBrain.config.working_memory_slots),
            ("memory_lifecycle.afterimage_vectors", actualBrain.memory_lifecycle.afterimage_vectors, None)):
        if type(values) is not list or limit is not None and len(values) > limit:
            raise BasicSourceIntegrityError("Basic7 retired host row destinations changed their actual schema")
        if plan.loading:
            expected = plan.host_values.get(name)
            count = 0 if expected is None else expected.shape[0] if limit is None else min(expected.shape[0], limit)
            start = 0 if expected is None else expected.shape[0] - count
            if len(values) != count or any(not same_view(value, expected[start + index]) for index, value in enumerate(values)):
                raise BasicSourceIntegrityError("Basic7 loaded host row destination changed before original Source close")
        else:
            for value in values:
                require_basic_connected_runtime_host_tensor(plan, value)
                entry = _RUNTIME_VALUES[plan][id(value)]
                records.append((value, entry[1], entry[3]))
    return tuple(records)


def require_basic_connected_runtime_adoption(plan, brain, snapshots):
    if type(plan) is not BasicConnectedBrainPlan or plan not in _PLANS:
        raise TypeError("Basic runtime adoption needs its actual private connected wrapper")
    plan._require_runtime_adoption(brain)
    if type(snapshots) is not tuple or len(snapshots) != len(plan.snapshots) or any(a is not b for a, b in zip(snapshots, plan.snapshots)):
        raise TypeError("Basic runtime adoption replaced its actual retained Main/Source snapshots")
    if brain.__dict__.get("_connected_regions") is not _VIEWS.get(plan):
        raise TypeError("Basic runtime adoption has another actual connected metadata view")
    require_basic_connected_regions_view(brain, _VIEWS[plan], plan.domain)
    return plan


class _RuntimeOutput(_BasicOutputStorage):
    def __init__(self, plan, owner, amount):
        super().__init__(owner)
        self.plan, self.amount, self.bound_bytes = plan, amount, 0
        self.policy, self.grant_field = plan.policy, "lease"
        from .basic_tables import _RAM_OWNERS
        _RAM_OWNERS.add(self); _RUNTIME_OUTPUTS.add(self)
        _RUNTIME_ORIGINS[self] = weakref.ref(plan), owner, amount
    def bind(self, value):
        original = _RUNTIME_ORIGINS.get(self)
        if (self not in _RUNTIME_OUTPUTS or original is None or self.plan is not original[0]()
                or self.owner is not original[1] or self.amount != original[2]
                or threading.get_ident() != self.plan.thread or self.lease is not _RUNTIME_GRANTS.get(self)
                or self.lease is None
                or type(value) is not torch.Tensor or value.device.type != "cpu" or not value.is_contiguous()
                or value.requires_grad):
            raise TypeError("Basic runtime activity binding lost its actual admitted plain host tensor")
        storage = value.untyped_storage()
        if storage._cdata not in self.storages:
            if self.bound_bytes + storage.nbytes() > self.amount:
                raise ValueError("Basic runtime host output exceeded its actual original RAM grant")
            self.bound_bytes += storage.nbytes()
        super().bind(value)
        identity, plan_ref = id(value), weakref.ref(self.plan)
        def forgotten(reference):
            plan = plan_ref(); values = None if plan is None else _RUNTIME_VALUES.get(plan)
            entry = None if values is None else values.get(identity)
            if entry is not None and entry[0] is reference: values.pop(identity, None)
        _RUNTIME_VALUES[self.plan][identity] = (weakref.ref(value, forgotten), _tensor_binding(value),
            weakref.ref(self), self.owner._digest(value))
    def retry_cleanup(self):
        fence = _OUTPUT_FENCES.get(self)
        if fence is not None: _close_host_fence(fence)
        from .basic_tables import _RAM_PENDING
        pending = _RAM_PENDING.get(self)
        if pending is not None:
            if not self.owner._releasing_outputs: raise RuntimeError("Basic runtime host output retains its original unknown RAM admission")
            pending.close()
        super().retry_cleanup()
        if self.lease is None and not self.active: _RUNTIME_GRANTS.pop(self, None)


def basic_connected_host_output_pending(value):
    from .basic_tables import _RAM_PENDING
    return type(value) is _RuntimeOutput and value in _RUNTIME_OUTPUTS and (value in _RAM_PENDING or value in _OUTPUT_FENCES)


def basic_connected_host_projection_entry(owner):
    from .basic_native_factory import _OWNER_DOMAINS
    domain = _OWNER_DOMAINS.get(owner)
    if domain is None:
        return  # A legitimate standalone packed owner has no connected host.
    plan = _BY_DOMAIN.get(domain)
    if plan is not None and (plan.busy or _PLAN_FENCES.get(plan)):
        raise RuntimeError("Basic host DATA admission/retained original mode cannot reenter native compute")


def require_basic_connected_runtime_host_tensor(plan, value):
    if type(plan) is not BasicConnectedBrainPlan or plan not in _PLANS or plan.loading:
        raise TypeError("Basic fresh host rows need the actual original merge wrapper")
    entry = _RUNTIME_VALUES[plan].get(id(value))
    output = None if entry is None else entry[2]()
    origin = None if output is None else _RUNTIME_ORIGINS.get(output)
    if (entry is None or entry[0]() is not value or _tensor_binding(value) != entry[1]
            or type(output) is not _RuntimeOutput or output not in _RUNTIME_OUTPUTS
            or origin is None or origin[0]() is not plan or output.lease is None or _RUNTIME_GRANTS.get(output) is not output.lease
            or value.dtype != torch.float32 or tuple(value.shape) != (plan.config.idea_dim,)
            or output.owner._digest(value) != entry[3]):
        raise BasicSourceIntegrityError("Basic fresh host row has no actual admitted runtime output storage")
    return value


def _require_connected_view_tree(brain, view, domain):
    from .full_merge import LoadedConnectedRegions
    origin = _view_origin(view)
    if type(view) is not LoadedConnectedRegions or origin is None: raise TypeError("Basic7 connected view has no actual private constructor receipt")
    plan = origin[0]()
    if (plan not in _PLANS or _DOMAINS.get(plan) is not domain or origin[1] is not domain or origin[2]() is not brain
            or _BRAINS.get(plan) is not brain or _BY_BRAIN.get(brain) is not plan or view.descriptor is not origin[3]
            or _digest(view.descriptor) != origin[4] or view.decoder is not origin[5] or view.modalities is not origin[6]
            or view.memories is not origin[7] or tuple(view.memories.items()) != origin[8]
            or view.snapshot_metadata is not origin[9] or _digest(view.snapshot_metadata) != origin[10]
            or view.index_owners is not origin[11] or view.index_owners or view.graph_sources is not origin[12]
            or tuple(view.graph_sources.items()) != origin[13] or view.nested is not origin[14]
            or tuple(view.nested.items()) != origin[15] or threading.get_ident() != plan.thread):
        raise BasicSourceIntegrityError("Basic7 regional view substituted its actual modules/memories/metadata")
    grant = _VIEW_GRANTS.get(plan)
    if grant is None or grant not in _GRANT_RETURNS:
        raise BasicSourceIntegrityError("Basic7 retained regional metadata lost its actual original RAM owner")
    from .basic_brain_restore import _require_admission
    _require_admission(grant, domain.policy, expected=_GRANT_RETURNS[grant])
    for nested in view.nested.values(): _require_connected_view_tree(brain, nested, domain)
    return view


def require_basic_connected_regions_view(brain, view, domain):
    _require_connected_view_tree(brain, view, domain)
    plan = _view_origin(view)[0]()
    if _VIEWS.get(plan) is not view or brain.__dict__.get("_connected_regions") is not view:
        raise BasicSourceIntegrityError("Basic7 host root view is not its actual returned connected metadata wrapper")
    return view


def retire_basic_connected_host_metadata(brain, domain):
    """Actual closed-domain host cleanup only; no fresh Source/read grant."""
    plan = _BY_BRAIN.get(brain)
    if plan is None: return None
    if (type(plan) is not BasicConnectedBrainPlan or plan not in _PLANS or _BRAINS.get(plan) is not brain
            or _DOMAINS.get(plan) is not domain or domain._phase != "closed" or threading.get_ident() != plan.thread):
        raise TypeError("Basic7 host metadata retires only after its actual original domain close ACK")
    if plan not in _HOST_METADATA_RETIRED:
        view = _VIEWS.get(plan)
        if view is not None:
            require_basic_connected_regions_view(brain, view, domain)
            if brain.__dict__.get("_connected_regions") is not view:
                raise BasicSourceIntegrityError("Basic7 cleanup refuses a foreign connected metadata view")
            pending = [view]
            while pending:
                current = pending.pop(); pending.extend(current.nested.values())
                _VIEW_ORIGINS.pop(id(current), None)
                current.snapshot_metadata.clear(); current.graph_sources.clear(); current.nested.clear(); current.memories.clear()
            brain._connected_regions = None; _VIEWS.pop(plan, None)
        plan.host_values.clear(); plan.host_bindings.clear(); _HOST_DATA[plan].clear()
        plan.core_reader = plan.plastic_reader = plan.plastic = None
        plan.metadata = plan.record = plan.generation = plan.pointer = None
        _PARENTS[plan] = (); _INDEXES[plan] = None
        grant = _GRANTS.get(plan)
        if grant is not None: grant.close(); _GRANT_RETURNS.pop(grant, None); _GRANTS[plan] = None
        metadata_grant = _VIEW_GRANTS.get(plan)
        if metadata_grant is not None: metadata_grant.close(); _GRANT_RETURNS.pop(metadata_grant, None); _VIEW_GRANTS[plan] = None
        _HOST_METADATA_RETIRED.add(plan)
    admission = _HOST_GRANTS.get(plan)
    from .basic_host_phase import _RESTORED_ACTIVITY_RECEIPTS, _ACTIVITY_LEASES
    transferred = _RESTORED_ACTIVITY_RECEIPTS.get(plan)
    active = _ACTIVITY_LEASES.get(brain)
    if transferred is None and active is None:
        if admission is not None: admission.close()
        _retire_plan(plan, brain)
    elif transferred is None or transferred[:3] != (brain, domain, admission) or active is not None and active[0] is not domain:
        raise BasicOwnerCleanupPending(plan, RuntimeError("Basic7 host handoff cleanup retains its original unresolved custody"))
    elif active is None:
        _retire_plan(plan, brain)
    return admission


def _retire_plan(plan, brain):
    if brain.__dict__.get("_basic_restore_source") is plan: brain.__dict__.pop("_basic_restore_source")
    if brain.__dict__.get("_basic_connected_constructor") is plan: brain.__dict__.pop("_basic_connected_constructor")
    _CLOSED.add(plan); plan.closed = True; _CUSTODY.discard(plan); _BY_BRAIN.pop(brain, None)
    for grant in (_GRANTS.get(plan), _HOST_GRANTS.get(plan), _VIEW_GRANTS.get(plan)):
        if grant is not None: _GRANT_RETURNS.pop(grant, None)
    for mapping in (_ORIGINS, _SOURCES, _BRAINS, _DOMAINS, _PARENTS, _INDEXES, _GRANTS, _HOST_GRANTS,
            _HOST_DATA, _BODY_RETURNS, _FINISHED, _FAILED, _RUNTIME_VALUES, _PAGERS, _HOST_SPECS,
            _VIEW_GRANTS, _SNAPSHOTS): mapping.pop(plan, None)
    _BY_DOMAIN.pop(plan.domain, None)
    plan.host_values.clear(); plan.host_bindings.clear()
    plan.brain = None; plan.host_admission = None


def acknowledge_basic_connected_host_closed(brain, domain, admission):
    plan = _BY_BRAIN.get(brain)
    if plan is None: return
    from .basic_host_phase import clear_basic_host_activity
    frame = inspect.currentframe()
    try:
        caller = None if frame is None else frame.f_back
        if (caller is None or caller.f_code is not clear_basic_host_activity.__code__
                or caller.f_locals.get("brain") is not brain or caller.f_locals.get("domain") is not domain
                or caller.f_locals.get("entry") != (domain, admission)
                or plan not in _HOST_METADATA_RETIRED
                or domain._phase != "closed" or admission.lease is not None):
            raise RuntimeError("Basic7 host retirement ACK is only its actual host grant close RETURN")
    finally: del frame
    _retire_plan(plan, brain)


__all__ = ["BasicConnectedBrainPlan", "prepare_fresh_basic_connected_brain", "prepare_saved_basic_connected_brain",
    "require_basic_connected_constructor", "run_basic_connected_constructor", "require_basic_connected_constructor_return",
    "require_basic_connected_host_source", "require_basic_connected_host_transfer_attempt", "require_basic_connected_regions_view",
    "require_basic_connected_runtime_adoption",
    "basic_connected_host_retirement_records",
    "retry_basic_connected_host_fences",
    "basic_connected_host_output_pending", "basic_connected_host_projection_entry", "require_basic_connected_runtime_host_tensor",
    "retire_basic_connected_host_metadata", "acknowledge_basic_connected_host_closed"]
