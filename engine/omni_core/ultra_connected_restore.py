"""Verified recursive Complete2 restoration, never a legacy constructor flag.

Original source snapshots remain immutable. CURRENT selected parents restore
into private same-RCC shells; only the exact new bridge is constructed fresh.
The global neural3 state then restores the complete qualified forest before
this one-use loader capability can publish its lifetime.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from pathlib import Path
import threading
import weakref

from .ultra_host_activity_state import canonical
from .ultra_private_restore import UltraPrivateRestoreError, UltraCompleteRestorePlan
from .ultra_state_store import StatePointer


_KEY = object()
_FIELD = "_ultra_private_complete_restore"
_CANONICAL_METADATA=weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class _BirthBridgeConfig:
    d_model: int
    vsa_dim: int


@dataclass(frozen=True)
class _BirthBridgeParent:
    config: _BirthBridgeConfig


class UltraConnectedRestorePlan:
    def __init__(self, key, *, brain_id, engine_path, config, pointer, metadata, parent_source=None):
        if key is not _KEY or type(pointer) is not StatePointer:
            raise UltraPrivateRestoreError("connected restore must come from its verified complete2 loader")
        from .ultra_connected_complete_header import validate_connected_complete_header
        from .ultra_connected_regions import validate_native_connected_regions
        from .ultra_native_identity import validate_native_identity
        self.header = validate_connected_complete_header(metadata["ultra_connected"], metadata=metadata)
        self.regions = validate_native_connected_regions(metadata["connected_regions"])
        self.native_identity = validate_native_identity(metadata["nativeIdentity"])
        self._key, self.brain_id, self.engine_path, self.config = key, brain_id, Path(engine_path).resolve(), config
        self.pointer, self.parent_source, self.thread = pointer, parent_source, threading.get_ident()
        self.metadata_sha = hashlib.sha256(canonical(metadata)).digest()
        self.metadata = metadata
        self.host = self.root = self.brain = self.wrapper = None
        self.sources = []
        self._restoring_component = None
        self._active, self._constructed, self._memory_adopted = True, False, False
        self._router_geometry_restored = False
        self._geometry_restored, self._bridge_geometry_claim = False, None
        self._target_device=self._target_backend=self._target_policy=None
        self._native_construction_in_progress=self._native_construction_claimed=False

    def require_constructor(self, brain_id, storage_path, config):
        if (self._key is not _KEY or not self._active or self._constructed
                or self.thread != threading.get_ident() or self.config is not config
                or brain_id != self.brain_id or Path(storage_path).resolve() / "engine" != self.engine_path
                or config.hardware_tier != "ultra-workstation"
                or hashlib.sha256(canonical(self.metadata)).digest() != self.metadata_sha):
            raise UltraPrivateRestoreError("connected constructor needs its exact unused complete2 source custody")

    def constructor_policy(self, brain_id, storage_path, config):
        self.require_constructor(brain_id, storage_path, config)
        if self.parent_source is None: return None
        from .ultra_private_parent import UltraPrivateParentSource
        if type(self.parent_source) is not UltraPrivateParentSource:
            raise UltraPrivateRestoreError("recursive connected RCC requires source-issued private custody")
        return self.parent_source.require_plan(self, brain_id, storage_path, config)

    def canonical_constructor_device(self,brain,target_device,target_backend):
        """Exact Complete2 CPU decode stage, never CPU model execution/fallback."""
        self.require_constructor(brain.brain_id,brain.storage_path,brain.config)
        import torch
        from .optional_native_execution import ultra_native_target
        target=ultra_native_target(brain.resource_policy,target_device)
        if(target_backend!=target.type or self._target_device is not None
                or str(brain.resource_policy.execution_device)!=str(target)):
            raise UltraPrivateRestoreError("connected canonical restore needs its actual requested qualified native target")
        self._target_device,self._target_backend,self._target_policy=target,target_backend,brain.resource_policy
        return torch.device("cpu")

    def require_native_construction(self,policy,owner_id,directory):
        if(type(self)is not UltraConnectedRestorePlan or self._key is not _KEY or not self._active
                or not self._constructed or self.host is not None or self.thread!=threading.get_ident()
                or not self._native_construction_in_progress or self._native_construction_claimed
                or self.brain.__dict__.get(_FIELD)is not self or self._target_device is None
                or policy is not self._target_policy or policy is not self.brain.resource_policy
                or str(policy.execution_device)!=str(self._target_device)
                or owner_id!=self.native_identity["constructionOwner"]
                or Path(directory).resolve()!=self.brain._live_paging_cache_directory.resolve()/"ultra-connected-bridge"):
            raise UltraPrivateRestoreError("connected bridge CPU decode needs its exact unused selected-source target receipt")
        self._native_construction_claimed=True

    def prepare_target_host(self,brain,activity):
        self._require_live(self.host)
        if brain is not self.brain:raise UltraPrivateRestoreError("connected target placement belongs to another actual source")
        if self._target_device is None:return None
        from .ultra_complete_device import prepare_restored_host_device
        return prepare_restored_host_device(self,activity)

    def construct_for(self, brain):
        self.require_constructor(brain.brain_id, brain.storage_path, brain.config)
        self._constructed, self.brain = True, brain
        brain.__dict__[_FIELD] = self
        from .ultra_private_parent import restore_connected_parent_source, adopt_private_parent_shells
        from .ultra_connected_birth import construct_connected_source_forest
        try:
            for component in self.header["parents"]:
                self._restoring_component = component
                source = restore_connected_parent_source(self.engine_path, component, policy=brain.resource_policy,
                    _restore_plan=self)
                self.sources.append(source)
                self._restoring_component = None
            self._native_construction_in_progress=True
            try:
                host,root,wrapper=construct_connected_source_forest(brain,tuple(self.sources),
                    bridge_owner_id=self.native_identity["constructionOwner"],source_descriptor=self.regions,
                    _geometry_restore_plan=self if self.metadata.get("ultra_geometry_timeline")is not None else None,
                    _canonical_device_source=self if self._target_device is not None else None)
            finally:self._native_construction_in_progress=False
            self.host, self.root, self.wrapper = host, root, wrapper
            host.__dict__[_FIELD] = self
            # Saved bridge-only geometry may have a construction journal.
            # Exact full ownership is checked after that typed replay and
            # BEFORE any learned bytes in restore_complete_components.
            self._fresh_memory, self._fresh_memory_signature = root.memory, root.memory.generation_signature()
            brain._connected_regions, brain._connected_graph_states = wrapper, None
            adopt_private_parent_shells(host, tuple(self.sources))
            return host, root
        except BaseException as error:
            try: self.close()
            except BaseException as cleanup:
                cleanup.operation_error, cleanup.retirement_owner = error, self
                raise cleanup from error
            raise

    def require_delegated_child(self, source, value):
        """Authenticate a CURRENT-only child against this root's real queue."""
        from .ultra_private_parent import UltraPrivateParentSource
        from .ultra_inherited_execution import validate_execution_delegation
        from .connected_execution import validated_connected_executions
        from .ultra_identity_rebind import origin_in_lineage
        record, component = validate_execution_delegation(value), self._restoring_component
        if (type(self) is not UltraConnectedRestorePlan or self._key is not _KEY or not self._active
                or not self._constructed or self.host is not None or self.thread != threading.get_ident()
                or self.brain.__dict__.get(_FIELD) is not self
                or component is None or all(component is not item for item in self.header["parents"])
                or type(source) is not UltraPrivateParentSource or not source._loading or source._restored
                or source._delegation_restore_plan is not self or source.policy is not self.brain.resource_policy
                or source.region_id != component["regionId"] or source.parent_id != component["currentBrainId"]
                or source.metadata_sha256 != component["currentMetadataSha256"]
                or source.metadata["ultra_state"] != component["currentParent"]
                or record["regionId"] != component["regionId"] or record["sourceBrainId"] != component["sourceBrainId"]
                or record["sourceCompleteParent"] != component["sourceOriginalParent"]
                or record["sourceMetadataSha256"] != component["sourceMetadataSha256"]
                or source.original_metadata_sha256 != component["sourceMetadataSha256"]
                or source.original_metadata["ultra_state"] != component["sourceOriginalParent"]
                or hashlib.sha256(canonical(self.metadata)).digest() != self.metadata_sha):
            raise UltraPrivateRestoreError("delegated CURRENT child has no exact active connected-parent restore custody")
        if record["rootBrainId"] != self.brain_id and not origin_in_lineage(self.metadata, record["rootBrainId"]):
            raise UltraPrivateRestoreError("delegated CURRENT cursor belongs to another authenticated root lineage")
        entries = validated_connected_executions(self.metadata.get("connected_executions"))["entries"]
        if sum(all(entry.get(name) == item for name, item in record["queueEntry"].items()) for entry in entries) != 1:
            raise UltraPrivateRestoreError("delegated CURRENT cursor is not uniquely owned by this exact root queue")
        source._immutable_source_custody.validate()

    def _require_live(self, host):
        from .ultra_connected_host import UltraConnectedBrainHost
        if (self._key is not _KEY or not self._active or self.thread != threading.get_ident()
                or type(host) is not UltraConnectedBrainHost or host is not self.host
                or host.__dict__.get(_FIELD) is not self or self.brain.__dict__.get(_FIELD) is not self
                or host.result.root is not self.root or host.result._closed or host.result._closing
                or tuple(host._parent_shells) != tuple(self.sources)
                or hashlib.sha256(canonical(self.metadata)).digest() != self.metadata_sha):
            raise UltraPrivateRestoreError("connected restore has no exact unpublished constructor-produced lifetime")

    def require_router_geometry_restore(self, brain, domain):
        self._require_live(self.host)
        if (brain is not self.brain or self._memory_adopted or self._router_geometry_restored
                or brain.router is not self.root.router
                or domain is not self.host.bridge_host.result.registry_domain
                or brain.__dict__.get("_ultra_native_host") is not self.host):
            raise UltraPrivateRestoreError("connected bridge geometry needs its actual unpublished constructor custody")

    def bridge_constructor_parents(self, brain, config, parents, backend=None):
        """Read-only birth axes for NEW bridge construction, never models."""
        from .ultra_geometry_journal import validate_timeline, geometry, GEOMETRY_FIELDS
        from .ultra_host_resources import UltraHostResources
        host_resources = None if backend is None else getattr(backend.resources.hooks.reserve, "__self__", None)
        if (type(self) is not UltraConnectedRestorePlan or self._key is not _KEY or not self._active
                or not self._constructed or self.host is not None or self.thread != threading.get_ident()
                or self.brain is not brain or brain.__dict__.get(_FIELD) is not self
                or config is not self.config or config is not brain.config or self._bridge_geometry_claim is not None
                or hashlib.sha256(canonical(self.metadata)).digest() != self.metadata_sha
                or backend is not None and (type(host_resources) is not UltraHostResources or host_resources.policy is not brain.resource_policy)):
            raise UltraPrivateRestoreError("birth bridge axes need the exact active connected constructor plan")
        value = validate_timeline(self.metadata["ultra_geometry_timeline"])
        if (value["scope"] != "bridge" or len(parents) != len(self.sources)
                or geometry({name: getattr(config, name) for name in GEOMETRY_FIELDS}, scope="bridge") != geometry(value["birthGeometry"], scope="bridge")
                or tuple(parent.config.d_model for parent in parents) != tuple(value["currentParentWidths"])):
            raise UltraPrivateRestoreError("connected birth bridge axes do not match the verified CURRENT parents")
        result = []
        for source, parent, width in zip(self.sources, parents, value["birthParentWidths"]):
            source.validate()
            original = source._immutable_source_custody or source
            original.validate()
            if (parent.component.result is not source.host.result or parent.config is not source.brain.config
                    or original.metadata["config"]["d_model"] != width
                    or original.metadata["config"]["vsa_dim"] != parent.config.vsa_dim):
                raise UltraPrivateRestoreError("birth bridge proxy differs from its actual immutable original source axes")
            result.append(_BirthBridgeParent(_BirthBridgeConfig(width, parent.config.vsa_dim)))
        return tuple(result)

    def begin_bridge_geometry_restore(self, brain, parents, backend, result):
        from .ultra_native_factory import UltraNativeFactoryResult
        if (self._bridge_geometry_claim is not None or self._geometry_restored or self.host is not None
                or self.brain is not brain or type(result) is not UltraNativeFactoryResult
                or backend._result is not result or result._closed or result._closing
                or result.registry_domain._geometry_history):
            raise UltraPrivateRestoreError("mixed bridge replay needs its exact fresh actual constructor result")
        # Revalidate every source and the birth axes before minting this
        # process-local actual result claim, not from a serialized Boolean.
        self.bridge_constructor_parents(brain, brain.config, parents, backend)
        self._bridge_geometry_claim = (backend, result, tuple(parents))

    def require_bridge_geometry_restore(self, brain, parents, backend, result):
        if (type(self) is not UltraConnectedRestorePlan or self._key is not _KEY or not self._active
                or self.thread != threading.get_ident() or self.host is not None or self.brain is not brain
                or brain.__dict__.get(_FIELD) is not self or self._geometry_restored
                or self._bridge_geometry_claim != (backend, result, tuple(parents))
                or backend._result is not result or result._closed or result._closing
                or hashlib.sha256(canonical(self.metadata)).digest() != self.metadata_sha):
            raise UltraPrivateRestoreError("mixed bridge replay has no exact held original source/result custody")

    def mark_bridge_geometry_restored(self, brain, parents, backend, result):
        self.require_bridge_geometry_restore(brain, parents, backend, result)
        self._geometry_restored = self._router_geometry_restored = True

    def adopt_memory(self, host, candidate):
        """Join the fresh bridge's real native memory into BOTH exact domains."""
        self._require_live(host)
        from .ultra_native_factory import UltraNativeFactoryResult, SUBSTRATE_REGISTRY
        from .ultra_substrate import UltraNeuralSubstrate
        forest, bridge, old = host.result, host.bridge_host, self._fresh_memory
        result, domain = bridge.result, bridge.result.registry_domain
        if (self._memory_adopted or type(result) is not UltraNativeFactoryResult
                or type(candidate) is not UltraNeuralSubstrate or candidate is old
                or candidate.owner_id != old.owner_id or candidate.pool is not bridge.pool
                or candidate.space.dimensions != old.space.dimensions or candidate.space.seed != old.space.seed
                or candidate._closed or candidate._busy or candidate._admitting or candidate._retired or candidate._retired_vectors
                or result.substrate_owners != (old,) or self.root.memory is not old
                or old.generation_signature() != self._fresh_memory_signature):
            raise UltraPrivateRestoreError("connected bridge memory is not its untouched fresh exact native owner")
        with ExitStack() as scopes:
            receipts = {id(value): scopes.enter_context(value._execution_gate.exclusive("topology")) for value in forest.domain.domains}
            for value in sorted((old, candidate), key=lambda value: (value.owner_id, id(value))): scopes.enter_context(value._lock)
            scopes.enter_context(domain.registry_read())
            if (old._busy or old._admitting or old._closed or domain._mutation_revision >= (1 << 63) - 1
                    or bridge.backend._substrates != [old] or len(bridge.backend._substrate_records) != 1):
                raise UltraPrivateRestoreError("fresh connected memory acquired activity outside private restore")
            modules = tuple(dict.fromkeys((*self.root.modules(), *result.module.modules())))
            fields = tuple((vars(module), name) for module in modules for name, value in vars(module).items() if value is old)
            registries = tuple((module, module.__dict__.get(SUBSTRATE_REGISTRY)) for module in modules)
            backend_owners, backend_records = bridge.backend._substrates, bridge.backend._substrate_records
            try:
                for mapping, name in fields: mapping[name] = candidate
                result.substrate_owners = (candidate,)
                for module, owners in domain._substrate_plan():
                    if owners: module.__dict__[SUBSTRATE_REGISTRY] = owners
                    else: module.__dict__.pop(SUBSTRATE_REGISTRY, None)
                bridge.backend._substrates = [candidate]
                bridge.backend._substrate_records = [dict(backend_records[0], signature=candidate.generation_signature())]
                domain._mutation_revision += 1
                domain._current()
                forest._refresh_under_topology(receipts)
                if forest.substrate_owners[0] is not candidate:
                    raise UltraPrivateRestoreError("qualified connected memory registry did not adopt the actual bridge owner")
                self._memory_adopted = True
                _CANONICAL_METADATA[self]=(weakref.ref(host),weakref.ref(forest.domain),forest.domain._lease)
                self.brain.memory = candidate
            except BaseException:
                # No app lifetime has been published. Keep both exact owners
                # reachable for abandonment/retirement even if refresh fails.
                for mapping, name in fields: mapping[name] = old
                result.substrate_owners = (old,)
                for module, registry in registries:
                    if registry is None: module.__dict__.pop(SUBSTRATE_REGISTRY, None)
                    else: module.__dict__[SUBSTRATE_REGISTRY] = registry
                bridge.backend._substrates, bridge.backend._substrate_records = backend_owners, backend_records
                forest._substrates = (old, *(owner for parent in forest.parents for owner in parent.component.result.substrate_owners))
                raise
        try: old.close()
        except BaseException as error:
            error.retirement_owner, error.ultra_private_memory_adopted = old, True
            raise
        return {"memoryOwnerId": candidate.owner_id, "sameNativeDomain": True, "unpublishedRestore": True}

    def adopt_generators(self, host, growth_generator, constructor_state, constructor_counter):
        self._require_live(host)
        from .ultra_host_activity_state import _generator
        import torch
        _generator(growth_generator)
        check = torch.Generator(device="cpu"); check.set_state(constructor_state)
        if type(constructor_counter) is not int or not 0 <= constructor_counter <= (1 << 53) - 1:
            raise UltraPrivateRestoreError("connected bridge constructor frontier is invalid")
        bridge = host.bridge_host
        domain = bridge.result.registry_domain
        with domain._execution_gate.exclusive("restore"), domain.registry_read(), bridge.backend._lock:
            if bridge.backend._active or bridge.backend._callback or bridge.backend._closed:
                raise UltraPrivateRestoreError("connected private bridge constructor is unavailable")
            domain.generator = growth_generator
            bridge.backend._committed = constructor_counter, check.get_state()

    # These common operations use this class's exact _require_live authority;
    # no Single restore token or legacy loading flag is manufactured.
    adopt_working = UltraCompleteRestorePlan.adopt_working
    adopt_runtime_lineage = UltraCompleteRestorePlan.adopt_runtime_lineage
    def finish(self):
        UltraCompleteRestorePlan.finish(self)
        _CANONICAL_METADATA.pop(self,None)

    def close(self):
        if self.wrapper is not None: self.wrapper.close()
        if self.host is not None: self.host.close()
        for source in reversed(self.sources): source.close()
        _CANONICAL_METADATA.pop(self,None)
        self._active = False

    retry_cleanup = close


def verified_connected_restore_plan(*, brain_id, engine_path, config, pointer, metadata, parent_source=None):
    """Only the verified Complete2 loader calls this narrow issuance seam."""
    return UltraConnectedRestorePlan(_KEY, brain_id=brain_id, engine_path=engine_path, config=config,
        pointer=pointer, metadata=metadata, parent_source=parent_source)


def require_canonical_connected_metadata(plan,host):
    if type(plan)is not UltraConnectedRestorePlan:raise UltraPrivateRestoreError("canonical placement metadata requires its actual selected Complete2 source")
    plan._require_live(host)
    original=_CANONICAL_METADATA.get(plan)
    if(original is None or original[0]()is not host or original[1]()is not host.result.domain
            or not plan._memory_adopted or plan._target_device is None or plan._target_backend!=plan._target_device.type
            or host.resources.policy is not plan._target_policy or host.result.domain._lease is not original[2]):
        raise UltraPrivateRestoreError("canonical placement lost its actual admitted replacement registry metadata")
    host.result.domain._current()
    return original[2]


__all__ = ["UltraConnectedRestorePlan", "verified_connected_restore_plan", "require_canonical_connected_metadata"]
