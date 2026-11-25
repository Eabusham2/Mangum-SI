"""Construction-produced custody for an unpublished complete Ultra restore.

Only a verified complete checkpoint loader creates this capability. It owns
one constructor invocation and its fresh host until validation/adoption ends.
Replacing an already adopted brain's learned memory is deliberately not this
protocol; that needs a live topology transaction of its own.
"""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import threading

from .ultra_native_factory import UltraNativeFactoryResult, SUBSTRATE_REGISTRY
from .ultra_native_brain_host import UltraNativeBrainHost, construct_unpublished_brain_host
from .ultra_substrate import UltraNeuralSubstrate
from .ultra_state_store import StatePointer


_KEY = object()
_FIELD = "_ultra_private_complete_restore"


class UltraPrivateRestoreError(ValueError): pass


class _RuntimeIdentityCustody:
    def __init__(self, key, brain, host, lineage):
        if key is not _KEY: raise UltraPrivateRestoreError("runtime lineage custody requires verified private restore")
        from .ultra_identity_rebind import validate_rebind
        from .ultra_host_activity_state import canonical
        import hashlib
        self.brain, self.host = brain, host
        self.lineage_sha256 = hashlib.sha256(canonical(validate_rebind(lineage, brain_id=brain.brain_id))).hexdigest()


def refinement_head_for_brain(brain, value):
    """Preserve inherited evidence authorship only under exact typed custody."""
    from .ultra_refinement_host import validate_refinement_head, qualified_refinement_owner_scope
    head = validate_refinement_head(value)
    if head is not None and head["version"] == 2 and qualified_refinement_owner_scope(brain, head) != head["ownerScope"]:
        raise UltraPrivateRestoreError("qualified refinement evidence has another actual original allocation scope")
    if head is None or head["brainId"] == brain.brain_id: return head
    proof = brain.__dict__.get("_ultra_runtime_identity_custody")
    from .ultra_host_activity_state import canonical
    from .ultra_identity_rebind import origin_in_lineage
    import hashlib
    lineage = brain.__dict__.get("_ultra_runtime_identity_rebind")
    if (type(proof) is not _RuntimeIdentityCustody or proof.brain is not brain
            or proof.host is not brain.__dict__.get("_ultra_native_host") or proof.host.result._closed
            or hashlib.sha256(canonical(lineage)).hexdigest() != proof.lineage_sha256
            or head["version"] == 1 and head["ownerScope"] != proof.host.pool.owner_scope
            or not origin_in_lineage({"brain_id": brain.brain_id, "runtimeIdentityRebind": lineage}, head["brainId"])):
        raise UltraPrivateRestoreError("source-authored refinement requires its verified complete-parent runtime lineage custody")
    return head


class UltraCompleteRestorePlan:
    def __init__(self, key, *, brain_id, engine_path, config, pointer, native_identity=None, parent_source=None):
        if key is not _KEY: raise UltraPrivateRestoreError("Ultra restore custody must come from its verified checkpoint loader")
        if type(pointer) is not StatePointer:
            raise UltraPrivateRestoreError("Ultra restore custody needs an exact immutable parent pointer")
        self._key, self.brain_id = key, brain_id
        self.parent_source = parent_source
        self.engine_path, self.config, self.pointer = Path(engine_path).resolve(), config, pointer
        from .ultra_native_identity import native_identity as make_identity, validate_native_identity
        self.native_identity = validate_native_identity(native_identity) if native_identity is not None else make_identity(brain_id)
        self.thread, self.host, self.root, self.brain = threading.get_ident(), None, None, None
        self._active, self._constructed, self._memory_adopted, self._growth_restored = True, False, False, False
        self._target_device, self._target_backend, self._target_policy = None, None, None
        self._native_construction_in_progress, self._native_construction_claimed = False, False
        self._router_geometry_restored = False
        self._geometry_restored = False

    def canonical_constructor_device(self, brain, target_device, target_backend):
        """Stage an exact qualified restore on CPU, not a device fallback."""
        self.require_constructor(brain.brain_id, brain.storage_path, brain.config)
        import torch
        from .optional_native_execution import ultra_native_target
        target = ultra_native_target(brain.resource_policy, target_device)
        if (type(self) is not UltraCompleteRestorePlan or target_backend != target.type
                or self._target_device is not None or str(brain.resource_policy.execution_device) != str(target)):
            raise UltraPrivateRestoreError("canonical Ultra restore needs its exact requested native authority")
        self._target_device, self._target_backend, self._target_policy = target, target_backend, brain.resource_policy
        return torch.device("cpu")

    def require_native_construction(self, policy, owner_id, directory):
        if (type(self) is not UltraCompleteRestorePlan or not self._active or self._key is not _KEY
                or self.thread != threading.get_ident() or not self._constructed or self.host is not None
                or not self._native_construction_in_progress or self._native_construction_claimed
                or self.brain.__dict__.get(_FIELD) is not self or self._target_device is None
                or policy is not self._target_policy or policy is not self.brain.resource_policy
                or str(policy.execution_device) != str(self._target_device)
                or owner_id != self.native_identity["constructionOwner"]
                or Path(directory).resolve() != self.brain._live_paging_cache_directory.resolve() / "ultra-native"):
            raise UltraPrivateRestoreError("native CPU staging has no exact one-use canonical restore custody")
        self._native_construction_claimed = True

    def require_constructor(self, brain_id, storage_path, config):
        if (self._key is not _KEY or not self._active or self._constructed
                or self.thread != threading.get_ident() or self.config is not config
                or brain_id != self.brain_id or Path(storage_path).resolve() / "engine" != self.engine_path
                or config.hardware_tier != "ultra-workstation"):
            raise UltraPrivateRestoreError("Ultra constructor has no matching private verified restore custody")

    def construct_for(self, brain):
        self.require_constructor(brain.brain_id, brain.storage_path, brain.config)
        self._constructed, self.brain = True, brain
        brain.__dict__[_FIELD] = self
        budget = brain._native_core_budget_for_device({})
        try:
            self._native_construction_in_progress = True
            host, root = construct_unpublished_brain_host(brain.config, brain.resource_policy,
                brain._live_paging_cache_directory, self.native_identity["constructionOwner"],
                cpu_hot_bytes=budget["liveCoreHotBytes"], budget_provider=brain._native_core_budget_for_device,
                growth_guard=brain._allow_substrate_growth,
                _canonical_restore_custody=self if self._target_device is not None else None)
            self._native_construction_in_progress = False
            self.host, self.root = host, root
            from .ultra_native_identity import native_namespace
            if host.pool.owner_scope != native_namespace(self.native_identity):
                raise UltraPrivateRestoreError("Ultra restored constructor differs from its immutable learned namespace")
            host.__dict__[_FIELD] = self
            self._fresh_memory = root.memory
            self._fresh_memory_signature = root.memory.generation_signature()
            return host, root
        except BaseException as error:
            self._native_construction_in_progress = False
            self._active = False
            if self.host is not None:
                try: self.host.close()
                except BaseException as cleanup:
                    cleanup.operation_error = error
                    cleanup.retirement_owner = self.host
                    raise
            raise

    def prepare_target_host(self, brain, activity):
        self._require_live(self.host)
        if brain is not self.brain: raise UltraPrivateRestoreError("target placement belongs to another private brain")
        if self._target_device is None: return None
        from .ultra_complete_device import prepare_restored_host_device
        return prepare_restored_host_device(self, activity)

    def constructor_policy(self, brain_id, storage_path, config):
        self.require_constructor(brain_id, storage_path, config)
        if self.parent_source is None: return None
        from .ultra_private_parent import UltraPrivateParentSource
        if type(self.parent_source) is not UltraPrivateParentSource:
            raise UltraPrivateRestoreError("shared parent RCC needs its source-issued private restore capability")
        return self.parent_source.require_plan(self, brain_id, storage_path, config)

    def _require_live(self, host):
        if (self._key is not _KEY or not self._active or self.thread != threading.get_ident()
                or type(host) is not UltraNativeBrainHost or self.host is not host
                or host.__dict__.get(_FIELD) is not self or self.brain.__dict__.get(_FIELD) is not self
                or host.result.module is not self.root or host.result._closed or host.result._closing):
            raise UltraPrivateRestoreError("Ultra restore requires its constructor-produced unpublished host custody")

    def adopt_memory(self, host, candidate):
        """One callback-free same-domain root/lifetime/registry replacement."""
        self._require_live(host)
        old, result = self._fresh_memory, host.result
        if (self._memory_adopted or type(result) is not UltraNativeFactoryResult
                or type(candidate) is not UltraNeuralSubstrate or candidate is old
                or candidate.owner_id != old.owner_id or candidate.pool is not host.pool
                or candidate.space.dimensions != old.space.dimensions or candidate.space.seed != old.space.seed
                or candidate._closed or candidate._busy or candidate._admitting
                or result.substrate_owners != (old,) or self.root.memory is not old
                or old.generation_signature() != self._fresh_memory_signature):
            raise UltraPrivateRestoreError("Ultra memory replacement is not its untouched fresh private native owner")
        domain = result.registry_domain
        # Source graph/row owners carry their own lifetime. Their public state
        # must be quiet before the root adopts them, never caller-asserted so.
        with domain._execution_gate.exclusive("restore"):
            with ExitStack() as locks:
                for owner in sorted((old, candidate), key=lambda value: (value.owner_id, id(value))):
                    locks.enter_context(owner._lock)
                locks.enter_context(domain.registry_read())
                domain._current()
                if (old._busy or old._admitting or old._closed or candidate._busy or candidate._admitting
                        or candidate._retired or candidate._retired_vectors):
                    raise UltraPrivateRestoreError("Ultra private memory has active or unretired state")
                if domain._mutation_revision >= (1 << 63) - 1:
                    raise UltraPrivateRestoreError("Ultra registry restoration epoch is exhausted")
                before = tuple((module, module.__dict__.get(SUBSTRATE_REGISTRY)) for module in self.root.modules())
                fields = tuple((module.__dict__, name) for module in self.root.modules()
                    for name, value in vars(module).items() if value is old)
                backend_owners = host.backend._substrates
                backend_records = host.backend._substrate_records
                if backend_owners != [old] or len(backend_records) != 1:
                    raise UltraPrivateRestoreError("Ultra constructor journal no longer owns this exact private memory")
                try:
                    for mapping, name in fields: mapping[name] = candidate
                    result.substrate_owners = (candidate,)
                    for module, owners in domain._substrate_plan():
                        if owners: module.__dict__[SUBSTRATE_REGISTRY] = owners
                        else: module.__dict__.pop(SUBSTRATE_REGISTRY, None)
                    host.backend._substrates = [candidate]
                    host.backend._substrate_records = [dict(backend_records[0], signature=candidate.generation_signature())]
                    domain._mutation_revision += 1
                    domain._current()
                except BaseException:
                    for mapping, name in fields: mapping[name] = old
                    result.substrate_owners = (old,)
                    for module, registry in before:
                        if registry is None: module.__dict__.pop(SUBSTRATE_REGISTRY, None)
                        else: module.__dict__[SUBSTRATE_REGISTRY] = registry
                    host.backend._substrates, host.backend._substrate_records = backend_owners, backend_records
                    raise
                self._memory_adopted = True
        # The new learned memory is already owned by the full host; a cleanup
        # error cannot roll it back or abandon its predecessor's exact owner.
        try: old.close()
        except BaseException as error:
            error.retirement_owner = old
            error.ultra_private_memory_adopted = True
            raise
        self.brain.memory = candidate
        return {"memoryOwnerId": candidate.owner_id, "sameNativeDomain": True,
            "registryRevision": domain.mutation_revision, "unpublishedRestore": True}

    def require_growth_restore(self, decoder, domain):
        self._require_live(self.host)
        if (self._growth_restored or self._memory_adopted or self.root.decoder is not decoder
                or self.host.result.registry_domain is not domain):
            raise UltraPrivateRestoreError("Ultra topology replay requires its untouched unpublished constructor custody")

    def require_router_geometry_restore(self, brain, domain):
        self._require_live(self.host)
        if (brain is not self.brain or self._memory_adopted or self._router_geometry_restored
                or self.root.router is not brain.router or self.host.result.registry_domain is not domain
                or brain.__dict__.get("_ultra_native_host") is not self.host):
            raise UltraPrivateRestoreError("router geometry replay needs its exact unpublished native constructor custody")

    def mark_growth_restored(self, decoder, domain):
        self.require_growth_restore(decoder, domain)
        self._growth_restored = True

    def require_geometry_restore(self, brain, domain):
        self._require_live(self.host)
        if (brain is not self.brain or self._geometry_restored or self._memory_adopted
                or self._growth_restored or self._router_geometry_restored
                or self.root.decoder is not brain.decoder or self.host.result.registry_domain is not domain
                or brain.__dict__.get("_ultra_native_host") is not self.host):
            raise UltraPrivateRestoreError("mixed geometry replay needs its exact untouched Complete constructor custody")

    def mark_geometry_restored(self, brain, domain):
        self.require_geometry_restore(brain, domain)
        self._geometry_restored = self._growth_restored = self._router_geometry_restored = True

    def adopt_generators(self, host, growth_generator, constructor_state, constructor_counter):
        self._require_live(host)
        from .ultra_host_activity_state import _generator
        _generator(growth_generator)
        import torch
        check = torch.Generator(device="cpu")
        check.set_state(constructor_state)
        if type(constructor_counter) is not int or not 0 <= constructor_counter <= (1 << 53) - 1:
            raise UltraPrivateRestoreError("Ultra private constructor frontier is invalid")
        domain = host.result.registry_domain
        with domain._execution_gate.exclusive("restore"), domain.registry_read(), host.backend._lock:
            self._require_live(host)
            if host.backend._active or host.backend._callback or host.backend._closed:
                raise UltraPrivateRestoreError("Ultra private constructor is unavailable for exact RNG adoption")
            domain.generator = growth_generator
            host.backend._committed = constructor_counter, check.get_state()

    def adopt_working(self, host, candidate):
        """Attach the verified accepted stream to this private host lifetime."""
        self._require_live(host)
        from .ultra_working_continuation import UltraWorkingContinuation
        if (not self._memory_adopted or type(candidate) is not UltraWorkingContinuation
                or candidate.root() is not self.root.decoder or candidate.owner_id != "working:" + self.brain_id
                or candidate._closed or candidate._phase is not None
                or self.brain.__dict__.get("_ultra_working_continuation") is not None
                or host.__dict__.get("_working_continuations")):
            raise UltraPrivateRestoreError("accepted working restore requires its untouched unpublished native host")
        host.__dict__["_working_continuations"] = [candidate]
        self.brain.__dict__["_ultra_working_continuation"] = candidate

    def adopt_runtime_lineage(self, host, metadata):
        self._require_live(host)
        from .ultra_identity_rebind import validate_rebind
        from .ultra_complete_state import _copy
        lineage = validate_rebind(metadata.get("runtimeIdentityRebind"), brain_id=self.brain_id)
        if metadata.get("brain_id") != self.brain_id:
            raise UltraPrivateRestoreError("runtime source lineage belongs to another verified parent")
        self.brain._ultra_runtime_identity_rebind = _copy(lineage)
        if lineage is not None:
            self.brain._ultra_runtime_identity_custody = _RuntimeIdentityCustody(_KEY, self.brain, host, lineage)

    def finish(self):
        self._require_live(self.host)
        if not self._memory_adopted:
            raise UltraPrivateRestoreError("Ultra complete restore cannot publish its empty constructor memory")
        self.host.__dict__.pop(_FIELD, None)
        self.brain.__dict__.pop(_FIELD, None)
        self._active = False


def verified_restore_plan(*, brain_id, engine_path, config, pointer, native_identity=None, parent_source=None):
    """Internal loader seam; callers first verify the complete parent Store."""
    return UltraCompleteRestorePlan(_KEY, brain_id=brain_id, engine_path=engine_path,
        config=config, pointer=pointer, native_identity=native_identity, parent_source=parent_source)


def require_restore_constructor(value, brain_id, storage_path, config):
    if type(value) is not UltraCompleteRestorePlan:
        raise UltraPrivateRestoreError("Ultra checkpoint loading cannot use a legacy constructor flag")
    value.require_constructor(brain_id, storage_path, config)
