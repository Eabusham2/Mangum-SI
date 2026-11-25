"""Typed append-only topology anchors for an owned Ultra slow transaction.

This retains module identities/maps and charged lifetime prefixes, not neural
weights. The slow adapter composes its prepared publication with actual packed
neural/control restore. Existing unrelated learned families are preserved;
adding/removing/replacing one requires a different explicit transfer protocol.
No released original registry lease is ever re-adopted during rollback.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import ExitStack
import threading

import torch
from torch import nn

from .ultra_native_factory import (UltraRegistryDomain, UltraNativeFactoryError,
    OWNER_REGISTRY, REGISTRY_DOMAIN, RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY,
    CORTICAL_REGISTRY, _MISSING_REGISTRY, _domain_learned_locks)


_MAX = (1 << 63) - 1
_RNG_BYTES = 65536
_LIFETIME_FIELDS = ("owners", "_buffer_leases", "_metadata_leases", "_auxiliary_bytes", "_metadata_bytes")
_DOMAIN_FIELDS = ("generator", "_registry_lease", "_registry_bytes", "_mutation_revision", "_retired",
    "_growth_history", "_growth_counter", "_router_geometry_history", "_geometry_history")


def _rng(generator):
    if type(generator) is not torch.Generator or generator is torch.default_generator or generator.device.type != "cpu":
        raise UltraNativeFactoryError("topology anchor requires an owned private CPU generator")
    value = generator.get_state()
    if value.dtype != torch.uint8 or value.ndim != 1 or not 1 <= value.numel() <= _RNG_BYTES:
        raise UltraNativeFactoryError("private growth generator needs another bounded state protocol")
    return value.numpy().tobytes()


def _boundary(domain):
    """Host-owned, bounded metadata; caller owns all learned/domain locks."""
    from .ultra_native_neural_state import _projection_signature
    from .ultra_geometry_journal import history_signature
    plan, _bindings = domain._current()
    parent = domain.lifetime
    return (domain._mutation_revision,
        tuple((id(module), id(module._modules), tuple((name, id(child)) for name, child in module._modules.items())) for module, _owners in plan),
        tuple(id(owner) for owner in parent.owners),
        tuple(tuple(id(owner) for owner in group) for group in (parent.recurrence_owners, parent.substrate_owners, parent.cortical_regions)),
        tuple(id(lease) for lease in parent._buffer_leases), tuple(id(lease) for lease in parent._metadata_leases),
        parent._auxiliary_bytes, parent._metadata_bytes, id(domain._registry_lease), domain._registry_bytes,
        tuple(_projection_signature(owner) for owner in parent.owners), _rng(domain.generator),
        domain._growth_history, domain._growth_counter,
        tuple((item.ordinal, item.before, item.after, tuple(item.before_ends), tuple(item.region_sizes),
            item.rng_before, item.rng_after) for item in domain._router_geometry_history),
        history_signature(domain._geometry_history))


class _OwnerRetirement:
    def __init__(self, owner): self.owner = owner
    def release(self):
        from .ultra_torch import UltraTorchMatrixOwner
        if type(self.owner) is not UltraTorchMatrixOwner:
            raise TypeError("topology retirement requires an exact Ultra packed projection")
        self.owner.close()


class _LeasePrefixRetirement:
    """One retryable retired tail; its declared reserve stays conservative."""
    def __init__(self, leases): self.leases, self.index = tuple(leases), 0
    def release(self):
        while self.index < len(self.leases):
            self.leases[self.index].release()
            self.index += 1


@dataclass
class _TopologyStage:
    anchor: object
    before: tuple
    lease: object
    size: int
    generator: object
    committed: bool = False
    prepaid: bool = False
    allow_pending: bool = False

    def close(self):
        if self.lease is not None and not self.committed:
            try: self.lease.release()
            except Exception as cause:
                from .ultra_native_checkpoint import UltraNativeCheckpointCleanupError
                failure = UltraNativeCheckpointCleanupError(1, committed=False)
                failure.retirement_owner = self
                raise failure from cause
            self.lease = None


@dataclass
class _TopologyPublication:
    stage: _TopologyStage
    changes: tuple
    lifetime_before: tuple
    lifetime_after: tuple
    domain_before: tuple
    domain_after: tuple

    def apply(self):
        for target, key, _existed, _before, value in self.changes:
            if value is _MISSING_REGISTRY: target.pop(key, None)
            else: target[key] = value
        parent = self.stage.anchor.domain.lifetime.__dict__
        domain = self.stage.anchor.domain.__dict__
        for key, value in zip(_LIFETIME_FIELDS, self.lifetime_after): parent[key] = value
        for key, value in zip(_DOMAIN_FIELDS, self.domain_after): domain[key] = value
        self.stage.committed = True

    def rollback(self):
        parent = self.stage.anchor.domain.lifetime.__dict__
        domain = self.stage.anchor.domain.__dict__
        for key, value in zip(_DOMAIN_FIELDS, self.domain_before): domain[key] = value
        for key, value in zip(_LIFETIME_FIELDS, self.lifetime_before): parent[key] = value
        for target, key, existed, before, _value in reversed(self.changes):
            if existed: target[key] = before
            else: target.pop(key, None)
        self.stage.committed = False


class UltraDomainTopologyAnchor:
    """Repository-owned map/lease rollback authority, not an arbitrary plugin."""

    @classmethod
    def capture(cls, domain, scope, *, _memory_group=None, _memory_capability=None):
        if type(domain) is not UltraRegistryDomain:
            raise UltraNativeFactoryError("topology anchor needs an exact owned registry domain")
        if not (domain._execution_gate.owns("slow") or domain._execution_gate.owns("snapshot")):
            raise RuntimeError("topology anchors must be captured inside a real slow/snapshot execution lease")
        scope = tuple(scope)
        if not scope or any(not isinstance(module, nn.Module) for module in scope):
            raise UltraNativeFactoryError("topology scope must contain actual owned modules")
        result = cls()
        result.domain, result.scope = domain, scope
        result._lock, result._lease, result.closed = threading.RLock(), None, False
        with _domain_learned_locks(domain), domain.registry_read(), ExitStack() as admission:
            if domain._active or domain._retired or domain._boundary_thread is not None:
                raise RuntimeError("cannot capture an active or unretired topology boundary")
            plan, _bindings = domain._current()
            known = {id(module) for module, _owners in plan}
            if any(id(module) not in known or module.__dict__.get(REGISTRY_DOMAIN) is not domain for module in scope):
                raise UltraNativeFactoryError("topology scope belongs to another registry lifetime")
            from .ultra_native_checkpoint import _available
            from .ultra_native_factory import _family_boundary
            for owner in domain.lifetime.owners: _available(owner)
            if _memory_group is None:
                if _memory_capability is not None: raise ValueError("topology memory capability has no actual owner")
                _family_boundary(domain)
            else:
                from .ultra_substrate_mutation_group import UltraMemoryMutationGroup
                if type(_memory_group) is not UltraMemoryMutationGroup:
                    raise ValueError("topology capture needs its exact collective memory beforeimage owner")
                for owner in domain.lifetime.substrate_owners:
                    _memory_group._require_fence(_memory_capability, owner)
                for owner in (*domain.lifetime.recurrence_owners, *domain.lifetime.cortical_owners):
                    if (owner._closed or getattr(owner, "_busy", False) or getattr(owner, "_admitting", False)
                            or getattr(owner, "_mutation_phase", None) is not None or getattr(owner, "_active_wave", None) is not None
                            or getattr(owner, "_readers", 0) or getattr(owner, "_retired", ()) or getattr(owner, "_retired_leases", ())
                            or getattr(owner, "_ultra_native_deferred_step", None) is not None):
                        raise UltraNativeFactoryError("Ultra family authority is active, closed or awaiting cleanup")
            # RLocks alone do not deny a same-thread reservation callback.
            # Protect every public learned mutation before the first quota
            # call; the exact collective memory participant already owns its
            # substrate phases when supplied by a fast-source transaction.
            for owner in domain.lifetime.owners:
                admission.enter_context(owner._mutation("slow-topology-anchor-capture"))
            for owner in domain.lifetime.recurrence_owners:
                admission.enter_context(owner._learned_phase())
            for owner in domain.lifetime.cortical_owners:
                admission.enter_context(owner._phase("slow-topology-anchor-capture"))
            if _memory_group is None:
                for owner in domain.lifetime.substrate_owners: admission.enter_context(owner._learned_phase())
            from .ultra_native_growth_journal import history_reserve
            from .ultra_geometry_journal import history_reserve as geometry_reserve
            from .ultra_router_geometry_journal import record_reserve as router_reserve
            size = (32768 + _RNG_BYTES * 4 + len(plan) * 2048 + sum(len(module._modules) * 512 for module, _owners in plan)
                    + history_reserve(domain._growth_history) + geometry_reserve(domain._geometry_history)
                    + sum(router_reserve(record) for record in domain._router_geometry_history))
            result._size = size
            before = _boundary(domain)
            result._lease = domain.resources.acquire(size, "Ultra retained slow topology maps, lifetime prefixes and private RNG")
            try:
                if _boundary(domain) != before:
                    raise UltraNativeFactoryError("Ultra topology changed during anchor admission")
                result.revision = domain._mutation_revision
                result.maps = tuple((module, tuple(module._modules.items())) for module, _owners in plan)
                result.registries = tuple((module, tuple((key, module.__dict__.get(key, _MISSING_REGISTRY))
                    for key in (OWNER_REGISTRY, REGISTRY_DOMAIN, RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY, CORTICAL_REGISTRY)))
                    for module, _owners in plan)
                parent = domain.lifetime
                result.lifetime = tuple(parent.__dict__[key] for key in _LIFETIME_FIELDS)
                result.families = parent.recurrence_owners, parent.substrate_owners, parent.cortical_regions
                result.generator_state = _rng(domain.generator)
                result.growth_history, result.growth_counter = domain._growth_history, domain._growth_counter
                result.router_history, result.geometry_history = domain._router_geometry_history, domain._geometry_history
                result.registry_size = (8192 + len(plan) * 512 + sum(len(owners) * 16 + 128 for _module, owners in plan)
                    + history_reserve(result.growth_history) + geometry_reserve(result.geometry_history)
                    + sum(router_reserve(record) for record in result.router_history))
            except BaseException as error:
                try: result.close()
                except BaseException as cleanup: raise cleanup from error
                raise
        return result

    def _available(self, *, allow_pending=False):
        if self.closed: raise RuntimeError("Ultra topology anchor is closed")
        domain = self.domain
        if (domain.lifetime._closed or domain.lifetime._closing or domain._active or (domain._retired and not allow_pending)
                or domain._boundary_thread is not None):
            raise RuntimeError("Ultra topology anchor domain is active, closed or awaiting cleanup")

    def _validate_append_only(self, *, allow_pending=False):
        self._available(allow_pending=allow_pending)
        domain, parent = self.domain, self.domain.lifetime
        plan, _bindings = domain._current()
        actual = {id(module): module for module, _owners in plan}
        for module, children in self.maps:
            if id(module) not in actual:
                raise UltraNativeFactoryError("slow topology removed an original module instead of append-only growth")
            current = tuple(module._modules.items())
            if current == children: continue
            if (type(module) is not nn.ModuleList or len(current) < len(children)
                    or tuple(name for name, _child in current) != tuple(str(index) for index in range(len(current)))
                    or any(name != old_name or child is not old_child
                           for (name, child), (old_name, old_child) in zip(current, children))):
                raise UltraNativeFactoryError("slow topology changed original maps/aliases outside append-only native growth")
        old_owners, old_buffers, old_metadata, old_auxiliary, old_metadata_bytes = self.lifetime
        old_ids = {id(owner) for owner in old_owners}
        if tuple(owner for owner in parent.owners if id(owner) in old_ids) != old_owners:
            raise UltraNativeFactoryError("slow topology dropped or reordered retained original packed owners")
        for values, prefix in ((parent._buffer_leases, old_buffers), (parent._metadata_leases, old_metadata)):
            if len(values) < len(prefix) or any(value is not old for value, old in zip(values, prefix)):
                raise UltraNativeFactoryError("slow topology no longer owns its original charged lifetime prefix")
        if (parent.recurrence_owners, parent.substrate_owners, parent.cortical_regions) != self.families:
            raise UltraNativeFactoryError("slow topology introduced a learned family without its rollback transfer adapter")
        if parent._auxiliary_bytes < old_auxiliary or parent._metadata_bytes < old_metadata_bytes:
            raise UltraNativeFactoryError("slow topology released retained lifetime charges")
        if domain._mutation_revision < self.revision:
            raise UltraNativeFactoryError("slow topology epoch moved backwards")
        if (domain._growth_history[:len(self.growth_history)] != self.growth_history
                or domain._growth_counter != len(domain._growth_history)
                or domain._growth_counter < self.growth_counter):
            raise UltraNativeFactoryError("slow topology lost its exact retained growth journal prefix")
        if (domain._router_geometry_history[:len(self.router_history)] != self.router_history or
                domain._geometry_history[:len(self.geometry_history)] != self.geometry_history):
            raise UltraNativeFactoryError("slow topology lost its chronological geometry journal prefix")
        return plan

    def live_boundary(self, *, allow_pending=False):
        self._validate_append_only(allow_pending=allow_pending)
        return _boundary(self.domain)

    def prepay_restore(self):
        """Admit the original registry/RNG replacement BEFORE slow mutation."""
        gate = self.domain._execution_gate
        if not (gate.owns("snapshot") or gate.owns("slow")):
            raise RuntimeError("prepaid topology recovery needs the actual source snapshot/slow writer")
        before = self.live_boundary()
        lease = self.domain.resources.acquire(self.registry_size,
            "Ultra prepaid retained-layout registry lease for source rollback")
        stage = _TopologyStage(self, before, lease, self.registry_size, None, prepaid=True)
        try:
            generator = torch.Generator(device="cpu")
            generator.set_state(torch.frombuffer(bytearray(self.generator_state), dtype=torch.uint8))
            stage.generator = generator
            if self.live_boundary() != before:
                raise UltraNativeFactoryError("topology changed during prepaid source recovery admission")
            return stage
        except BaseException as error:
            try: stage.close()
            except BaseException as cleanup:
                cleanup.retirement_owner = stage; cleanup.committed = False
                raise cleanup from error
            raise

    def rebase_prepaid(self, stage):
        if (type(stage) is not _TopologyStage or stage.anchor is not self or not stage.prepaid
                or stage.committed or stage.lease is None or not self.domain._execution_gate.owns("restore")):
            raise UltraNativeFactoryError("source topology recovery has no live prepaid original registry stage")
        stage.before = self.live_boundary(allow_pending=True)
        stage.allow_pending = True
        return stage

    def stage_restore(self, expected_live_boundary=None):
        """Caller holds all learned/domain locks and a real restore lease."""
        if not self.domain._execution_gate.owns("restore"):
            raise RuntimeError("topology restoration requires its actual exclusive restore execution lease")
        before = self.live_boundary()
        if expected_live_boundary is not None and before != expected_live_boundary:
            raise UltraNativeFactoryError("live topology boundary changed before rollback staging")
        if self.domain._mutation_revision >= _MAX:
            raise UltraNativeFactoryError("slow topology restoration epoch is exhausted")
        lease = self.domain.resources.acquire(self.registry_size, "Ultra replacement retained-layout registry lease for slow rollback")
        stage = _TopologyStage(self, before, lease, self.registry_size, None)
        try:
            generator = torch.Generator(device="cpu")
            generator.set_state(torch.frombuffer(bytearray(self.generator_state), dtype=torch.uint8))
            stage.generator = generator
            if self.live_boundary() != before:
                raise UltraNativeFactoryError("live topology changed during staged rollback admission")
            return stage
        except BaseException as error:
            try: stage.close()
            except BaseException as cleanup:
                cleanup.retirement_owner = stage; cleanup.committed = False
                raise cleanup from error
            raise

    def joint_publish_plan(self, stage):
        """Closed callback-free records for the same neural/control commit."""
        if type(stage) is not _TopologyStage or stage.anchor is not self or stage.committed or stage.lease is None:
            raise UltraNativeFactoryError("topology rollback has a foreign, closed or committed stage")
        if not self.domain._execution_gate.owns("restore") or self.live_boundary(allow_pending=stage.allow_pending) != stage.before:
            raise UltraNativeFactoryError("topology changed before joint rollback publication")
        domain, parent = self.domain, self.domain.lifetime
        current_plan, _bindings = domain._current()
        old_ids = {id(module) for module, _children in self.maps}
        changes = []
        def change(target, key, value):
            changes.append((target, key, key in target, target.get(key), value))
        for module, children in self.maps: change(module.__dict__, "_modules", dict(children))
        for module, fields in self.registries:
            for key, value in fields: change(module.__dict__, key, value)
        removed_modules = tuple(module for module, _owners in current_plan if id(module) not in old_ids)
        for module in removed_modules:
            for key in (OWNER_REGISTRY, REGISTRY_DOMAIN, RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY, CORTICAL_REGISTRY):
                change(module.__dict__, key, _MISSING_REGISTRY)
        old_owners, old_buffers, old_metadata, old_auxiliary, old_metadata_bytes = self.lifetime
        retained_ids = {id(owner) for owner in old_owners}
        removed_owners = tuple(owner for owner in parent.owners if id(owner) not in retained_ids)
        retirements = list(domain._retired)
        payload = tuple(changes), removed_modules
        if domain._registry_lease is not None:
            retirements.append((domain._registry_lease, payload, domain._registry_bytes))
        for owner in removed_owners:
            accounting = owner.owned_payload_accounting()
            retirements.append((_OwnerRetirement(owner), owner,
                accounting["ownedPayloadBytes"] + accounting["metadataReserveBytes"]))
        buffers = parent._buffer_leases[len(old_buffers):]
        metadata = parent._metadata_leases[len(old_metadata):]
        if buffers:
            retirements.append((_LeasePrefixRetirement(buffers), payload,
                parent._auxiliary_bytes - old_auxiliary + len(buffers) * 512))
        if metadata:
            retirements.append((_LeasePrefixRetirement(metadata), payload, parent._metadata_bytes - old_metadata_bytes))
        return _TopologyPublication(stage, tuple(changes), tuple(parent.__dict__[key] for key in _LIFETIME_FIELDS), self.lifetime,
            tuple(domain.__dict__[key] for key in _DOMAIN_FIELDS),
            (stage.generator, stage.lease, stage.size, domain._mutation_revision + 1, retirements,
             self.growth_history, self.growth_counter, self.router_history, self.geometry_history))

    def inventory(self):
        return {"retainedMetadataAdmissionBytes": self._size, "retainedModuleCount": len(self.maps),
            "retainedProjectionOwnerCount": len(self.lifetime[0]), "neuralWeightsIncluded": False,
            "privateGrowthRngIncluded": True, "appendOnlyTopologyRollback": True,
            "growthConstructionJournalIncluded": True, "retainedGrowthCounter": self.growth_counter,
            "chronologicalGeometryJournalIncluded": True, "retainedGeometryEntries": len(self.geometry_history),
            "newLearnedFamilyTransfersSupported": False, "wholeBrainCheckpoint": False}

    def close(self):
        with self._lock:
            if self.closed: return
            if self._lease is not None:
                self._lease.release()
                self._lease = None
            self.maps, self.registries, self.scope, self.lifetime, self.families = (), (), (), (), ()
            self.generator_state, self.closed = b"", True
            self.growth_history = ()
            self.router_history = self.geometry_history = ()


__all__ = ["UltraDomainTopologyAnchor"]
