"""Prepaid non-structural revision CAS for an actual connected Ultra forest.

This never swaps learned bytes, refreshes topology or invents quiescence. The
caller owns every genuine outer slow writer, the exact native byte plan, the
leaf epoch and its refinement head. Only same-sized qualified revision tuples
are transferred to the existing coordinator leases in a callback-free interval.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
import threading

import torch

from .ultra_connected_ownership import UltraCompositeDomain, UltraConnectedComponent, COMPOSITE_ATTRIBUTE
from .ultra_native_factory import (UltraRegistryDomain, REGISTRY_DOMAIN, OWNER_REGISTRY,
    RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY, CORTICAL_REGISTRY)
from .ultra_native_execution import UltraExecutionReceipt, UltraExecutionBinding
from .ultra_torch import UltraTorchMatrixOwner
from .ultra_torch_cortex import UltraTorchCorticalRegion, UltraCorticalControlOwner
from .ultra_spiking import UltraSTDPSynapses
from .ultra_substrate import UltraNeuralSubstrate
from . import ultra_native_checkpoint as projection
from . import ultra_native_neural_state as neural


_MARKER = "_ultra_qualified_refinement_revision_owner"
_MAX = (1 << 63) - 1
_REGISTRIES = (OWNER_REGISTRY, RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY, CORTICAL_REGISTRY)
_ADVANCE_KEY = object()


class UltraQualifiedRefinementError(RuntimeError): pass


class UltraQualifiedRefinementCleanupError(UltraQualifiedRefinementError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.metadata_applied, self.operation_error = owner, owner.applied, cause
        super().__init__("qualified refinement retains its exact metadata admission; retry its cleanup owner")


def _sha(value):
    return type(value) is str and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _plain(value, depth=0):
    if depth > 96: raise UltraQualifiedRefinementError("qualified metadata nesting exceeds its bounded protocol")
    kind = type(value)
    if value is None or kind in (str, int, bool, type): return value
    if kind is float:
        if not math.isfinite(value): raise UltraQualifiedRefinementError("nonfinite qualified view geometry")
        return value
    if kind in (tuple, list): return tuple(_plain(item, depth + 1) for item in value)
    if kind is dict:
        if any(type(key) not in (str, int) for key in value):
            raise UltraQualifiedRefinementError("qualified metadata has an unowned field identity")
        return tuple((key, _plain(item, depth + 1)) for key, item in value.items())
    from .connected_regions import RegionIdentity
    if kind is RegionIdentity:
        return (RegionIdentity, value.region_id, value.parent_id, value.generation_sha256)
    raise UltraQualifiedRefinementError("qualified inventory cannot execute arbitrary metadata")


def _composites(scope, ancestors=()):
    if type(scope) is not UltraCompositeDomain or id(scope) in ancestors or len(ancestors) >= 96:
        raise UltraQualifiedRefinementError("qualified forest has a foreign/cyclic or excessively deep domain")
    yield scope
    if type(scope.components) is not tuple: raise UltraQualifiedRefinementError("qualified components are not immutable")
    for component in scope.components:
        if type(component) is not UltraConnectedComponent:
            raise UltraQualifiedRefinementError("qualified forest contains a foreign component")
        child = component.domain
        if type(child) is UltraCompositeDomain:
            yield from _composites(child, (*ancestors, id(scope)))
        elif type(child) is not UltraRegistryDomain:
            raise UltraQualifiedRefinementError("qualified forest contains a foreign leaf domain")


def _slow_receipt(domain):
    gate = domain._execution_gate
    with gate._condition:
        if (type(domain._mutation_revision) is not int or not 0 <= domain._mutation_revision < _MAX
                or gate._writer_thread != threading.get_ident() or gate._writer_stack != ["slow"]
                or len(gate._writer_receipts) != 1):
            raise UltraQualifiedRefinementError("qualified refinement requires every actual top-level slow writer")
        receipt = gate._writer_receipts[0]
        gate.validate_receipt(receipt, "slow")
        if (type(receipt) is not UltraExecutionReceipt or receipt.kind != "slow" or not receipt.exclusive
                or type(receipt.binding) is not UltraExecutionBinding
                or receipt.binding.domain_identity is not gate._identity
                or receipt.binding.topology_revision != domain._mutation_revision):
            raise UltraQualifiedRefinementError("qualified refinement lost its original owned slow binding")
        return receipt


def _receipt_chain(domain, receipt, target, *, nested_revision=None):
    gate = domain._execution_gate
    with gate._condition:
        if (type(receipt) is not UltraExecutionReceipt or receipt.kind != "slow" or not receipt.exclusive
                or type(receipt.binding) is not UltraExecutionBinding or receipt.binding.domain_identity is not gate._identity
                or gate._writer_thread != threading.get_ident() or not gate._writer_receipts
                or gate._writer_receipts[0] is not receipt or gate._writer_stack[0] != "slow"
                or gate._recovery_owner is not None):
            raise UltraQualifiedRefinementError("qualified refinement lost its actual retained slow receipt")
        if domain is target and gate._writer_stack == ["slow", "restore"]:
            nested = gate._writer_receipts[-1]
            if (len(gate._writer_receipts) != 2 or type(nested) is not UltraExecutionReceipt
                    or nested.kind != "restore" or not nested.exclusive or type(nested.binding) is not UltraExecutionBinding
                    or nested.binding.domain_identity is not gate._identity
                    or nested.binding.topology_revision != (receipt.binding.topology_revision if nested_revision is None else nested_revision)):
                raise UltraQualifiedRefinementError("qualified publication has an unowned nested restore")
            gate.validate_receipt(nested, "restore")
        elif gate._writer_stack == ["slow"] and len(gate._writer_receipts) == 1:
            gate.validate_receipt(receipt, "slow")
        else:
            raise UltraQualifiedRefinementError("only the actual target restore may nest inside qualified refinement")


def _owner_geometry(owner):
    kind = type(owner)
    if kind is UltraTorchMatrixOwner:
        bias = owner.bias_matrix
        shape = (owner.matrix.rows, owner.matrix.columns,
            None if bias is None else (bias.rows, bias.columns), owner.activity_state_format)
    elif kind is UltraSTDPSynapses: shape = (owner.pre_neurons, owner.post_neurons)
    elif kind is UltraCorticalControlOwner: shape = (owner.width,)
    elif kind is UltraNeuralSubstrate: shape = (owner.space.dimensions,)
    else: raise UltraQualifiedRefinementError("qualified registry contains an unsupported actual owner")
    return kind, owner.owner_id, shape


def _module_configuration(module):
    if type(module) in projection._VIEW_TYPES: return _plain(module.get_extra_state())
    if type(module) is UltraTorchCorticalRegion: return _plain(neural._cortical_configuration(module))
    if type(module) in (neural.LIFPopulation, neural.AssociativeSpikingRouter, *neural.auxiliary.TYPES):
        return _plain(neural._configuration(module))
    if type(module) is neural.auxiliary.native.RotaryEmbedding:
        return _plain(neural.auxiliary.rope_configuration(module))
    return None


def _buffers(module):
    values = []
    for name, value in module._buffers.items():
        if value is None: values.append((name, None)); continue
        if type(value) is not torch.Tensor:
            raise UltraQualifiedRefinementError("qualified module has an undeclared buffer type")
        values.append((name, (tuple(value.shape), value.dtype, value.device, value.layout, value.requires_grad)))
    return tuple(values)


def _cortical_bindings(module):
    if type(module) is not UltraTorchCorticalRegion: return None
    owners, control, width = module.projection_owners, module.control_owner, module.width
    if (type(owners) is not tuple or len(owners) != 36 or len({id(owner) for owner in owners}) != 36
            or type(control) is not UltraCorticalControlOwner or type(width) is not int or width < 1
            or control.width != width or module._closed or module._closing
            or any(type(owner) is not UltraTorchMatrixOwner or owner.matrix.shape != (width, width)
                or owner.bias_matrix is not None for owner in owners)
            or tuple(module.projections[source + "_" + target].owner
                for source in neural.CORTICAL_ROLES for target in neural.CORTICAL_ROLES) != owners):
        raise UltraQualifiedRefinementError("cached cortical owner/control/width geometry is not its exact actual role mapping")
    return (owners, control, width)


@dataclass(frozen=True)
class _Module:
    value: object
    children: tuple
    registries: tuple
    domain: object
    composite: object
    buffers: tuple
    configuration: object
    cortical: object

    @classmethod
    def capture(cls, module):
        if any(value is not None for value in module._parameters.values()):
            raise UltraQualifiedRefinementError("qualified graph contains floating learned Parameters")
        return cls(module, tuple(module._modules.items()), tuple((name, module.__dict__.get(name)) for name in _REGISTRIES),
            module.__dict__.get(REGISTRY_DOMAIN), module.__dict__.get(COMPOSITE_ATTRIBUTE),
            _buffers(module), _module_configuration(module), _cortical_bindings(module))

    def validate(self):
        module = self.value
        if (len(module._modules) != len(self.children)
                or any(module._modules.get(name) is not child for name, child in self.children)
                or any(value is not None for value in module._parameters.values())
                or any(module.__dict__.get(name) is not owners for name, owners in self.registries)
                or module.__dict__.get(REGISTRY_DOMAIN) is not self.domain
                or module.__dict__.get(COMPOSITE_ATTRIBUTE) is not self.composite
                or _buffers(module) != self.buffers or _module_configuration(module) != self.configuration
                or _cortical_bindings(module) != self.cortical):
            raise UltraQualifiedRefinementError("actual module/alias/view geometry changed during qualified refinement")


@dataclass(frozen=True)
class _Composite:
    value: object
    components: tuple
    root: object
    lease: object
    lock: object
    old_bound: tuple
    new_bound: tuple
    old_revision: int
    new_revision: int
    dictionaries: tuple
    views: tuple
    families: tuple

    @classmethod
    def capture(cls, scope, target):
        old = scope._bound_revisions
        affected = any(identity == id(target) for identity, _revision in old)
        revision = scope._registry_revision
        if type(revision) is not int or not 0 <= revision < _MAX:
            raise UltraQualifiedRefinementError("qualified registry revision exhausted or malformed")
        bound = tuple((identity, epoch + 1 if identity == id(target) else epoch) for identity, epoch in old) if affected else old
        dictionaries = tuple((name, _plain(getattr(scope, name))) for name in
            ("_addresses", "_regions", "_activities", "_component_nodes", "_views"))
        if _plain(scope._view_plan(scope._addresses)) != _plain(scope._views):
            raise UltraQualifiedRefinementError("qualified view inventory differs from its actual endpoint geometry")
        views = tuple((module, _plain(scope._view_signature(module))) for module, _signature in scope._view_guards)
        families = tuple((component, component.result, component.root, component.domain, component.region_id,
            component.parent_ids, component.complete_sha256, component.runtime_sha256,
            tuple(tuple(family) for family in scope._families(component)), tuple(component.result.cortical_regions))
            for component in scope.components)
        return cls(scope, scope.components, scope.root, scope._lease, scope._lock, old, bound, revision,
            revision + int(affected), dictionaries, views, families)

    def structure(self):
        scope = self.value
        if (scope._lock is not self.lock or not self.lock._is_owned()
                or scope._closed or scope._phase is not None or scope._retired or scope.components is not self.components
                or scope.root is not self.root or scope._lease is not self.lease
                or any(_plain(getattr(scope, name)) != value for name, value in self.dictionaries)
                or _plain(scope._view_plan(scope._addresses)) != _plain(scope._views)
                or len(scope._view_guards) != len(self.views)
                or any(module is not current or _plain(scope._view_signature(current)) != signature
                    for (module, signature), (current, _old) in zip(self.views, scope._view_guards))):
            raise UltraQualifiedRefinementError("qualified addresses/views/inventory changed outside the held publication")
        for component, result, root, domain, region, parents, complete, runtime, families, regions in self.families:
            if (component.result is not result or component.root is not root or component.domain is not domain
                    or component.region_id != region or component.parent_ids != parents
                    or component.complete_sha256 != complete or component.runtime_sha256 != runtime
                    or result._closed or result._closing or tuple(scope._families(component)) != families
                    or tuple(result.cortical_regions) != regions):
                raise UltraQualifiedRefinementError("qualified component ownership/geometry changed")


class UltraQualifiedRefinementAdvance:
    """One exact inverse publication under the SAME still-held slow leases.

    Issued only after the original metadata publication. It retains that
    preparation's charge and structural proof, not neural bytes or a second
    brain, and cannot authorize a later/new slow transaction or arbitrary SHA.
    """
    def __init__(self, key, proof, before, after):
        if key is not _ADVANCE_KEY: raise TypeError("qualified advance is issued only by its prepared publication")
        self._proof, self._lineage = proof, (before, after)
        self._lease, self._borrower, self._active, self._spent, self._closed = None, None, False, False, False
        self.thread, self.applied = proof.thread, True

    @property
    def before_sha256(self): return self._lineage[0]

    @property
    def after_sha256(self): return self._lineage[1]

    def _activate(self):
        proof = self._proof
        if (self._active or self._closed or proof._state != "applied" or proof._lease is None
                or proof._issued_advance is not None):
            raise UltraQualifiedRefinementError("qualified advance can transfer its original admission only once")
        self._lease, proof._lease = proof._lease, None
        self._active = True

    def _identity(self, decoder, domain, region, expected, target):
        proof = self._proof
        if (type(self) is not UltraQualifiedRefinementAdvance or not self._active or self._closed or self._spent
                or self.thread != threading.get_ident() or proof is None or self._lease is None
                or proof.decoder is not decoder or proof.domain is not domain or proof.region is not region
                or expected != self.after_sha256 or target != self.before_sha256):
            raise UltraQualifiedRefinementError("qualified recovery needs its exact unspent same-publication inverse SHA handoff")
        for leaf, receipt, old in proof._leaves:
            gate = leaf._execution_gate
            with gate._condition:
                if (gate._recovery_owner is not None or gate._writer_stack != ["slow"]
                        or len(gate._writer_receipts) != 1 or gate._writer_receipts[0] is not receipt
                        or receipt.binding.topology_revision != old
                        or leaf._mutation_revision != (proof._new_leaf if leaf is domain else old)):
                    raise UltraQualifiedRefinementError("qualified advance is outside its original actual slow receipt/epoch chain")
                gate.validate_receipt(receipt, "slow")
        return proof

    def _borrow(self, borrower, expected, target):
        if self._borrower is not None: raise UltraQualifiedRefinementError("qualified recovery handoff is already borrowed")
        proof = self._identity(borrower.decoder, borrower.domain, borrower.region, expected, target)
        if proof._state != "closed": raise UltraQualifiedRefinementError("first qualified publication must exit before inverse recovery")
        for record in proof._records:
            record.structure()
            if (record.value._bound_revisions is not record.new_bound
                    or record.value._registry_revision != record.new_revision):
                raise UltraQualifiedRefinementError("qualified advance no longer names its exact published coordinator state")
        for module in proof._modules: module.validate()
        for owner, geometry in proof._owners:
            if _owner_geometry(owner) != geometry: raise UltraQualifiedRefinementError("qualified advance owner geometry changed")
        self._borrower = borrower
        return proof

    def _prepared(self, borrower):
        if self._borrower is not borrower or self._spent: raise UltraQualifiedRefinementError("foreign qualified recovery borrower")
        self._spent = True

    def _returned(self, borrower):
        if self._borrower is borrower: self._borrower = None

    def close(self):
        if self.thread != threading.get_ident() or self._borrower is not None:
            raise UltraQualifiedRefinementError("cannot retire a borrowed/foreign qualified advance")
        proof = self._proof
        if proof is not None and proof._state != "closed":
            raise UltraQualifiedRefinementError("qualified advance still belongs to its active first publication")
        if proof is not None:
            proof._leaves = proof._records = proof._modules = proof._owners = proof._leaf_invariants = ()
        if self._lease is not None:
            try: self._lease.release()
            except BaseException as cause: raise UltraQualifiedRefinementCleanupError(self, cause) from cause
            self._lease = None
        self._proof, self._active, self._closed = None, False, True

    release = close
    retry_cleanup = close


class UltraQualifiedRefinementRevision:
    """Unserializable one-publication metadata owner, not an execution receipt."""
    def __init__(self, decoder, domain, region, *, advance=None, expected_sha=None, target_sha=None):
        scope = decoder.__dict__.get(COMPOSITE_ATTRIBUTE)
        if (type(scope) is not UltraCompositeDomain or scope.root.decoder is not decoder
                or type(domain) is not UltraRegistryDomain or type(region) is not UltraTorchCorticalRegion
                or region.__dict__.get(REGISTRY_DOMAIN) is not domain
                or region not in domain.lifetime.cortical_regions):
            raise UltraQualifiedRefinementError("qualified refinement needs the exact actual decoder, leaf and cortical region")
        if domain._device_adapter is not None:
            raise UltraQualifiedRefinementError("qualified device refinement needs its typed adapter revision publication")
        if ((expected_sha is None) != (target_sha is None)
                or expected_sha is not None and (not _sha(expected_sha) or not _sha(target_sha))
                or advance is not None and type(advance) is not UltraQualifiedRefinementAdvance):
            raise UltraQualifiedRefinementError("qualified publication has an invalid exact SHA/advance declaration")
        self.decoder, self.scope, self.domain, self.region = decoder, scope, domain, region
        self.thread, self._phase, self._state = threading.get_ident(), None, "new"
        self._locks, self._lease, self._marked = None, None, ()
        self._leaves, self._records, self._modules, self._owners = (), (), (), ()
        self._leaf_invariants = ()
        self._advance, self._issued_advance, self._staged_advance = advance, None, None
        self._expected_sha, self._target_sha, self._receipt_origins = expected_sha, target_sha, ()
        self.applied = False

    def __enter__(self):
        if type(self) is not UltraQualifiedRefinementRevision or self._state != "new":
            raise UltraQualifiedRefinementError("qualified revision owner cannot be reused or subclassed")
        self._phase, self._locks = "prepare", ExitStack()
        try:
            leaves = self.scope.domains
            if self.domain not in leaves: raise UltraQualifiedRefinementError("target leaf is outside the actual qualified forest")
            if self._advance is None:
                self._leaves = tuple((leaf, _slow_receipt(leaf), leaf._mutation_revision) for leaf in leaves)
                self._receipt_origins = tuple(revision for _leaf, _receipt, revision in self._leaves)
            else:
                proof = self._advance._identity(self.decoder, self.domain, self.region, self._expected_sha, self._target_sha)
                if tuple(leaf for leaf, _receipt, _revision in proof._leaves) != leaves:
                    raise UltraQualifiedRefinementError("qualified recovery handoff has another actual leaf closure")
                self._leaves = tuple((leaf, receipt, leaf._mutation_revision) for leaf, receipt, _old in proof._leaves)
                self._receipt_origins = proof._receipt_origins
            for leaf in leaves: self._locks.enter_context(leaf._lock)
            self._leaf_invariants = tuple((leaf, leaf._lock, leaf.lifetime, leaf.root) for leaf in leaves)
            scopes = tuple(_composites(self.scope))
            if len({id(scope) for scope in scopes}) != len(scopes):
                raise UltraQualifiedRefinementError("qualified graph shares composite publication authority")
            for scope in sorted(scopes, key=id): self._locks.enter_context(scope._lock)
            for scope in scopes:
                if scope.__dict__.get(_MARKER) is not None:
                    raise UltraQualifiedRefinementError("cannot recursively stage qualified refinement metadata")
                scope._current()
            self._marked = scopes
            for scope in scopes: scope.__dict__[_MARKER] = self
            before = tuple((scope, scope.components, scope._lease, scope._bound_revisions, scope._registry_revision) for scope in scopes)
            size = 65536 + sum(32768 + 8192 * (64 + len(scope._component_nodes) + len(scope._addresses)
                + len(scope._regions) + len(scope._activities) + len(scope._views) + len(scope.components)) for scope in scopes)
            if self._advance is None:
                self._lease = self.scope.resources.acquire(size, "Ultra prepaid nonstructural qualified refinement inventory")
            else:
                self._advance._borrow(self, self._expected_sha, self._target_sha)
            for scope, components, lease, bound, revision in before:
                if (scope.components is not components or scope._lease is not lease or scope._bound_revisions is not bound
                        or scope._registry_revision != revision):
                    raise UltraQualifiedRefinementError("qualified topology changed during metadata admission; retained work was not undone")
            for leaf, receipt, revision in self._leaves:
                _receipt_chain(leaf, receipt, self.domain)
                if leaf._mutation_revision != revision: raise UltraQualifiedRefinementError("leaf revision changed during metadata admission")
                leaf._current()
            self._records = tuple(_Composite.capture(scope, self.domain) for scope in scopes)
            modules, owners = {}, {}
            for root in (*tuple(leaf.root for leaf in leaves), *tuple(scope.root for scope in scopes)):
                for module in root.modules(): modules.setdefault(id(module), module)
            for leaf in leaves:
                for family in (leaf.lifetime.owners, leaf.lifetime.recurrence_owners, leaf.lifetime.cortical_owners, leaf.lifetime.substrate_owners):
                    for owner in family: owners.setdefault(id(owner), owner)
            self._modules = tuple(_Module.capture(module) for module in modules.values())
            self._owners = tuple((owner, _owner_geometry(owner)) for owner in owners.values())
            if self.domain._mutation_revision >= _MAX: raise UltraQualifiedRefinementError("leaf refinement revision exhausted")
            self._old_leaf = self.domain._mutation_revision
            self._new_leaf = self._old_leaf + 1
            self.region_address = (self.scope.qualified_address(self.region.control_owner)[0], self.region.owner_id)
            if self.scope.region_address(self.region) != json.dumps(self.region_address, separators=(",", ":")):
                raise UltraQualifiedRefinementError("actual cortical region lost its qualified address")
            self._state, self._phase = "prepared", None
            self.validate()
            if self._advance is not None:
                self._advance._prepared(self)
            elif self._expected_sha is not None:
                self._staged_advance = UltraQualifiedRefinementAdvance(_ADVANCE_KEY, self, self._expected_sha, self._target_sha)
            return self
        except BaseException as operation:
            self._state = "failed"
            try: self._finish()
            except BaseException as cleanup:
                cleanup.operation_error = operation; raise cleanup from operation
            raise

    def _check(self, advanced):
        if self.thread != threading.get_ident() or self._phase is not None or self._state not in ("prepared", "applied", "rolledback"):
            raise UltraQualifiedRefinementError("qualified publication is foreign, closed or recursively entered")
        if (self.scope.root.decoder is not self.decoder or self.region.__dict__.get(REGISTRY_DOMAIN) is not self.domain
                or self.domain._device_adapter is not None):
            raise UltraQualifiedRefinementError("qualified target decoder/region alias changed")
        for leaf, lock, lifetime, root in self._leaf_invariants:
            if (leaf._lock is not lock or not lock._is_owned() or leaf.lifetime is not lifetime
                    or leaf.root is not root or lifetime._closed or lifetime._closing):
                raise UltraQualifiedRefinementError("qualified leaf lost its real registry lock/lifetime")
        for (leaf, receipt, revision), origin in zip(self._leaves, self._receipt_origins):
            _receipt_chain(leaf, receipt, self.domain, nested_revision=revision)
            if (receipt.binding.topology_revision != origin
                    or leaf._mutation_revision != (self._new_leaf if advanced and leaf is self.domain else revision)):
                raise UltraQualifiedRefinementError("qualified publication refuses an unexpected leaf revision")
        for record in self._records:
            if record.value.__dict__.get(_MARKER) is not self:
                raise UltraQualifiedRefinementError("qualified registry lost this exact metadata staging owner")
            record.structure()
        for module in self._modules: module.validate()
        for owner, geometry in self._owners:
            if _owner_geometry(owner) != geometry: raise UltraQualifiedRefinementError("canonical owner identity or rows/columns changed")
        if ((self.scope.qualified_address(self.region.control_owner)[0], self.region.owner_id) != self.region_address
                or self.region not in self.domain.lifetime.cortical_regions):
            raise UltraQualifiedRefinementError("qualified region changed its actual stable address")

    def validate(self):
        if self._state != "prepared": raise UltraQualifiedRefinementError("only a prepared qualified publication can validate old revisions")
        self._check(False)
        for record in self._records:
            if record.value._bound_revisions is not record.old_bound or record.value._registry_revision != record.old_revision:
                raise UltraQualifiedRefinementError("qualified coordinator changed before byte publication")
        return self

    def apply(self):
        if self._state != "prepared": raise UltraQualifiedRefinementError("qualified revision publication is exactly once")
        self._check(True)
        for record in self._records:
            if record.value._bound_revisions is not record.old_bound or record.value._registry_revision != record.old_revision:
                raise UltraQualifiedRefinementError("qualified coordinator changed before revision publication")
        self._phase = "apply"
        try:
            for record in self._records:
                if record.new_bound is not record.old_bound:
                    record.value.__dict__["_bound_revisions"] = record.new_bound
                    record.value.__dict__["_registry_revision"] = record.new_revision
            self.applied, self._state = True, "applied"
        finally: self._phase = None

    def advance_receipt(self, *, before_sha256, after_sha256):
        if (self._state != "applied" or self._advance is not None or self._staged_advance is None
                or self._issued_advance is not None or before_sha256 != self._expected_sha or after_sha256 != self._target_sha):
            raise UltraQualifiedRefinementError("qualified advance requires its predeclared exact successful first publication")
        self._check(True)
        for record in self._records:
            if record.value._bound_revisions is not record.new_bound or record.value._registry_revision != record.new_revision:
                raise UltraQualifiedRefinementError("qualified advance cannot hand off an incomplete metadata publication")
        self._staged_advance._activate()
        self._issued_advance = self._staged_advance
        return self._issued_advance

    def rollback(self):
        if self._state not in ("prepared", "applied", "rolledback"):
            raise UltraQualifiedRefinementError("qualified rollback needs its same live publication owner")
        # The caller restores only its own native plan and leaf epoch first.
        # Never rewind another learned update or an independently advanced leaf.
        self._check(False)
        for record in self._records:
            if (record.value._bound_revisions is not record.old_bound and record.value._bound_revisions is not record.new_bound
                    or record.value._registry_revision not in (record.old_revision, record.new_revision)):
                raise UltraQualifiedRefinementError("qualified rollback refuses unrelated coordinator work")
        self._phase = "rollback"
        try:
            for record in self._records:
                record.value.__dict__["_bound_revisions"] = record.old_bound
                record.value.__dict__["_registry_revision"] = record.old_revision
            self.applied, self._state = False, "rolledback"
        finally: self._phase = None

    def _finish(self):
        self._phase = "close"
        try:
            for scope in self._marked:
                if scope.__dict__.get(_MARKER) is self: del scope.__dict__[_MARKER]
            self._marked = ()
            if self._locks is not None: self._locks.close(); self._locks = None
            if self._issued_advance is None:
                self._leaves = self._records = self._modules = self._owners = ()
                self._leaf_invariants = ()
            self._state = "closed"
            if self._advance is not None: self._advance._returned(self)
            if self._lease is not None:
                try: self._lease.release()
                except BaseException as cause: raise UltraQualifiedRefinementCleanupError(self, cause) from cause
                self._lease = None
        finally: self._phase = None

    def close(self):
        if self.thread != threading.get_ident() or self._phase is not None:
            raise UltraQualifiedRefinementError("cannot reenter/transfer qualified publication cleanup")
        self._finish()

    release = close
    retry_cleanup = close

    def __exit__(self, kind, operation, traceback):
        try: self.close()
        except BaseException as cleanup:
            if operation is not None: cleanup.operation_error = operation
            raise


def qualified_refinement_revision(decoder, domain, region, *, advance=None, expected_sha=None, target_sha=None):
    return UltraQualifiedRefinementRevision(decoder, domain, region,
        advance=advance, expected_sha=expected_sha, target_sha=target_sha)


__all__ = ["UltraQualifiedRefinementRevision", "UltraQualifiedRefinementAdvance", "UltraQualifiedRefinementError", "qualified_refinement_revision"]
