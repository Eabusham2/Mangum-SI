"""Prepaid connected view/address rollback joined to real native domains.

Native per-domain topology anchors own learned lifetimes and their RNG. This
owner retains ONLY the composite borrowed maps, qualified registries, cached
forest inventory and replacement metadata charges. It publishes in the SAME
callback-free slow rollback window after those actual domains are restored.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from .ultra_connected_native import UltraNativeConnectedForest
from .ultra_connected_ownership import UltraCompositeDomain, COMPOSITE_ATTRIBUTE
from .ultra_native_factory import OWNER_REGISTRY, REGISTRY_DOMAIN, RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY, CORTICAL_REGISTRY


_TAGS = (OWNER_REGISTRY, REGISTRY_DOMAIN, RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY, CORTICAL_REGISTRY, COMPOSITE_ATTRIBUTE)
_CACHE = ("_addresses", "_regions", "_activities", "_component_nodes", "_views", "_view_guards")
_FOREST = ("_owners", "_recurrences", "_cortical", "_substrates")


class _RetiredMetadata:
    def __init__(self, lease, payload): self.lease, self.payload = lease, payload
    def release(self):
        if self.lease is not None: self.lease.release(); self.lease = None
        self.payload = None


@dataclass
class _Stage:
    anchor: object
    before: object
    leases: tuple
    prepaid: bool = False
    committed: bool = False
    def close(self):
        if self.committed: return
        while self.leases:
            self.leases[0].release()
            self.leases = self.leases[1:]


@dataclass
class _Publication:
    stage: object
    changes: tuple
    def apply(self):
        for target, key, _present, _before, after in self.changes:
            if after is _MISSING: target.pop(key, None)
            else: target[key] = after
        self.stage.committed = True
    def rollback(self):
        for target, key, present, before, _after in reversed(self.changes):
            if present: target[key] = before
            else: target.pop(key, None)
        self.stage.committed = False


_MISSING = object()


class UltraConnectedSlowAnchor:
    @classmethod
    def capture(cls, forest, ownership, *, _memory_group=None, _memory_capability=None):
        if type(forest) is not UltraNativeConnectedForest or forest.domain is not ownership or type(ownership) is not UltraCompositeDomain:
            raise ValueError("connected slow rollback requires its exact registered forest lifetime")
        result = cls()
        result.forests, result.domains, result.lease, result.closed = [], [], None, False
        def visit(current):
            for parent in current.parents:
                if type(parent.component.result) is UltraNativeConnectedForest: visit(parent.component.result)
            result.forests.append(current); result.domains.append(current.domain)
        visit(forest)
        result.forests, result.domains = tuple(result.forests), tuple(result.domains)
        result.resources = ownership.resources
        result.size = 65536 + sum(len(tuple(domain.root.modules())) * 3072 + len(domain._addresses) * 512 for domain in result.domains)
        for actual in ownership.domains:
            if not (actual._execution_gate.owns("snapshot") or actual._execution_gate.owns("slow")):
                raise RuntimeError("connected anchor requires every actual source snapshot/slow writer")
        with ownership._admission_fences(_memory_group=_memory_group, _memory_capability=_memory_capability), result.locked(), ExitStack() as phases:
            for domain in result.domains: domain._current()
            for domain in result.domains: phases.enter_context(domain._transition("slow-composite-capture"))
            before = result.boundary()
            result.lease = result.resources.acquire(result.size, "Ultra retained connected maps and qualified slow ownership")
            try:
                if result.boundary() != before: raise RuntimeError("connected slow maps changed through admission")
                modules = {id(module): module for domain in result.domains for module in domain.root.modules()}
                result.maps = tuple((module, dict(module._modules)) for module in modules.values())
                result.tags = tuple((module.__dict__, tuple((key, key in module.__dict__, module.__dict__.get(key)) for key in _TAGS)) for module in modules.values())
                result.caches = tuple(tuple(domain.__dict__[key] for key in _CACHE) for domain in result.domains)
                result.inventories = tuple(tuple(forest.__dict__[key] for key in _FOREST) for forest in result.forests)
                result.sizes = tuple(32768 + len(tuple(domain.root.modules())) * 1024 + len(domain._addresses) * 512 for domain in result.domains)
            except BaseException:
                result.close(); raise
        return result

    @contextmanager
    def locked(self):
        with ExitStack() as locks:
            for domain in sorted(self.domains, key=id): locks.enter_context(domain._lock)
            yield

    def boundary(self):
        return tuple((id(domain._lease), domain._registry_revision,
            tuple(id(domain.__dict__[name]) for name in _CACHE),
            tuple((id(module), id(module._modules), tuple((key, id(value)) for key, value in module._modules.items()),
                tuple((key, id(module.__dict__.get(key))) for key in _TAGS)) for module in domain.root.modules()),
            tuple((id(actual), actual._mutation_revision) for actual in domain.domains)) for domain in self.domains)

    def _stage(self, prepaid):
        if self.closed: raise RuntimeError("connected slow anchor is closed")
        leases = []
        with ExitStack() as phases:
            for domain in self.domains: phases.enter_context(domain._transition("slow-composite-stage"))
            before = self.boundary()
            try:
                for domain, size in zip(self.domains, self.sizes):
                    leases.append(domain.resources.acquire(size, "Ultra prepaid replacement connected registry"))
                if self.boundary() != before: raise RuntimeError("connected slow source changed during replacement admission")
                return _Stage(self, before, tuple(leases), prepaid=prepaid)
            except BaseException as error:
                stage = _Stage(self, before, tuple(leases), prepaid=prepaid)
                try: stage.close()
                except BaseException as cleanup:
                    cleanup.retirement_owner = stage
                    raise cleanup from error
                raise

    def prepay_restore(self): return self._stage(True)
    def stage_restore(self): return self._stage(False)

    def rebase_prepaid(self, stage):
        if type(stage) is not _Stage or stage.anchor is not self or not stage.prepaid or stage.committed:
            raise ValueError("connected rollback lost its original prepaid replacement custody")
        for domain in self.domains:
            for actual in domain.domains:
                if not actual._execution_gate.owns("restore"): raise RuntimeError("connected rebase requires actual restore writers")
        stage.before = self.boundary()

    def joint_publish_plan(self, stage, actual_anchors):
        if type(stage) is not _Stage or stage.anchor is not self or stage.committed or self.boundary() != stage.before:
            raise ValueError("connected source maps changed before joint publication")
        changes = []
        def change(target, key, value): changes.append((target, key, key in target, target.get(key), value))
        for module, mapping in self.maps: change(module.__dict__, "_modules", dict(mapping))
        for target, fields in self.tags:
            for key, present, value in fields: change(target, key, value if present else _MISSING)
        restored = {id(anchor.domain) for anchor in actual_anchors}
        for domain, cache, lease in zip(self.domains, self.caches, stage.leases):
            for key, value in zip(_CACHE, cache): change(domain.__dict__, key, value)
            revisions = tuple((id(actual), actual._mutation_revision + int(id(actual) in restored)) for actual in domain.domains)
            change(domain.__dict__, "_bound_revisions", revisions)
            change(domain.__dict__, "_registry_revision", domain._registry_revision + 1)
            retired = list(domain._retired)
            if domain._lease is not None: retired.append(_RetiredMetadata(domain._lease, tuple(changes)))
            change(domain.__dict__, "_lease", lease)
            change(domain.__dict__, "_retired", retired)
            change(domain.__dict__, "_cleanup_committed", True)
        for forest, values in zip(self.forests, self.inventories):
            for key, value in zip(_FOREST, values): change(forest.__dict__, key, value)
        return _Publication(stage, tuple(changes))

    def retry_cleanup(self):
        for domain in self.domains: domain.retry_cleanup()

    def close(self):
        if self.closed: return
        if self.lease is not None: self.lease.release(); self.lease = None
        self.closed = True


__all__ = ["UltraConnectedSlowAnchor"]
