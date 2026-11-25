"""Non-executable projection checkpoints for an explicitly owned Ultra tree.

This bridges actual packed Torch owners to UltraStateStore. It does not save a
brain, a decoder cursor, growth RNG, working activity, tools, temporal owners or auxiliary
native buffers. The host must join those lifecycles in its own checkpoint.
Module layout is host-quiescent; learned owner transitions may race admission
or file reads and are checked by a final locked compare-and-swap boundary.

Restore validates and stages every owner before publishing any. Canonical
objects, views, executors, resource hooks, training modes and registries stay
in place. Failed resource retirement remains explicitly owned and retryable;
a cleanup error says whether the save/restore already committed.

Resident owner2 and explicit paged-integer owner3 use different validated state
protocols. Owner3 leaves stay paged in the same authorized pool; this bridge
never converts them into full resident credit or connection arrays.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import threading

from torch import nn

from .ultra_connections import UltraConnectionMatrix
from .ultra_state_store import StatePointer, UltraStateCommitUncertain, UltraStateStore, VerifiedBlob
from .ultra_temporal import ResourceHooks
from . import ultra_torch as packed
from . import ultra_torch_ops as ops


FORMAT = "omni-ultra-native-projection-checkpoint"
VERSION = 1
REGISTRY_ATTRIBUTE = "_ultra_native_owner_registry"
_MAX_COUNTER = (1 << 63) - 1
_FIELDS = {"format", "version", "ownerScope", "revision", "owners", "views"}
_OWNER_FIELDS = {"ownerId", "paths", "state"}
_SWAP_FIELDS = ("_matrix", "_bias", "_eligibility", "_bias_eligibility", "_row_stability",
                "_bias_row_stability", "_packed_stability_strength", "_pending_stability_events",
                "_scale", "_learning_rate", "revision", "_resident_lease")
_VIEW_TYPES = (packed.UltraPackedLinear, packed.UltraPackedEmbedding, ops.UltraPackedGain,
               ops.UltraRMSNorm, ops.UltraPackedScalar, ops.UltraPackedConv1d, ops.UltraPackedConv2d,
               ops.UltraPackedConv3d, ops.UltraPackedConvTranspose1d, ops.UltraPackedConvTranspose2d,
               ops.UltraPackedConvTranspose3d)


class UltraNativeCheckpointError(ValueError):
    """The stored projection closure or live publication boundary is invalid."""


class UltraNativeCheckpointCleanupError(RuntimeError):
    """Retired resources are held for retry; committed work must not repeat."""
    def __init__(self, pending_retirements, *, committed, receipt=None, operation_error=None):
        self.pending_retirements = pending_retirements
        self.committed = committed
        self.receipt = receipt
        self.operation_error = operation_error
        super().__init__(f"Ultra projection checkpoint retains {pending_retirements} resources for explicit cleanup retry")


@dataclass
class _Retirement:
    resource: object
    payload: object
    byte_count: int
    close_owner: bool = False


class _SnapshotRetirement:
    def __init__(self, state): self.state = state
    def close(self):
        from .ultra_paged_connections import release_snapshot_readers
        release_snapshot_readers(self.state)
        self.state = None


@contextmanager
def _locked(owners):
    ordered = sorted({id(owner): owner for owner in owners}.values(), key=lambda owner: (owner.owner_id, id(owner)))
    acquired = []
    try:
        for owner in ordered:
            owner._lock.acquire()
            acquired.append(owner._lock)
        yield
    finally:
        for lock in reversed(acquired):
            lock.release()


def _available(owner):
    owner._open()
    mode = owner.activity_state_format
    if (mode not in ("resident-int16-v2", "paged-integer-v3") or
            (mode == "paged-integer-v3") != owner._paged_activity_state):
        raise UltraNativeCheckpointError("projection checkpoint has an unsupported activity protocol")
    if not owner._paged_activity_state and any(callable(getattr(matrix, "resident_tile", None))
            for matrix in (owner.matrix, owner.bias_matrix) if matrix is not None):
        raise UltraNativeCheckpointError("paged contacts require explicit owner3 activity for checkpoint lifecycle")
    if getattr(owner, "_mutation_phase", None) is not None:
        raise UltraNativeCheckpointError("projection checkpoint cannot cross an active owner mutation phase")
    if getattr(owner, "_retired_leases", ()):
        raise UltraNativeCheckpointError("projection checkpoint requires explicit cleanup of pending owner retirements")
    if getattr(owner, "_ultra_native_deferred_step", None) is not None:
        raise UltraNativeCheckpointError("projection checkpoint cannot cross an active deferred learning step")


def _signature(owner):
    _available(owner)
    result = (owner.generation_signature(), owner._pending_stability_events,
            id(owner._eligibility), id(owner._bias_eligibility), id(owner._row_stability),
            id(owner._bias_row_stability), id(owner._resident_lease))
    if owner._paged_activity_state:
        result += (id(owner.paged_state_pool), owner._activity_dirty_page_limit,
            tuple(sorted(owner._credit_binding.items())),
            None if owner._bias_credit_binding is None else tuple(sorted(owner._bias_credit_binding.items())))
    return result


def _snapshot_owner_states(owners, *, staged=None):
    """Fence every authority before any paged snapshot pin invokes admission."""
    with ExitStack() as fences:
        capabilities = {id(owner): fences.enter_context(owner._mutation("projection-closure-snapshot"))
                        for owner in owners}
        states = [] if staged is None else staged
        for owner in owners:
            states.append(owner._extra_state_in_phase(capability=capabilities[id(owner)]))
        return tuple(states)


def _materialize_restore_state(value, owners):
    """Resident2 needs admitted bytes; explicit paged3 consumes verified leaves."""
    result, cache = dict(value), {}
    result["owners"] = tuple({**entry, "state": entry["state"] if owner._paged_activity_state else
        _materialize(entry["state"], cache)} for entry, owner in zip(value["owners"], owners))
    return result


def _resident_restore_inventory(value, owners, store, pointer):
    # Validate every leaf's store/generation even when the paged reader will
    # stream it directly. Do not confuse total disk payload with RAM demand.
    _byte_inventory(value, store, pointer)
    resident = tuple(entry["state"] for entry, owner in zip(value["owners"], owners)
                     if not owner._paged_activity_state)
    return _byte_inventory(resident, store, pointer), _logical_bytes(resident)


def _closure(root, *, max_nodes, metadata_budget):
    domains = tuple(root.__dict__.get("_ultra_native_registry_domains", ()))
    domain = root.__dict__.get("_ultra_native_registry_domain")
    if domain is not None: domains += (domain,)
    domains = tuple(sorted({id(item): item for item in domains}.values(), key=id))
    if not domains:
        return _closure_unlocked(root, max_nodes=max_nodes, metadata_budget=metadata_budget)
    from contextlib import ExitStack
    with ExitStack() as scopes:
        for item in domains: scopes.enter_context(item.registry_read())
        return _closure_unlocked(root, max_nodes=max_nodes, metadata_budget=metadata_budget)


def _closure_unlocked(root, *, max_nodes, metadata_budget):
    """Include every registered alias path rather than deduplicating views."""
    registry = root.__dict__.get(REGISTRY_ATTRIBUTE)
    if type(registry) is not tuple or not registry:
        raise UltraNativeCheckpointError("projection checkpoint needs an explicit nonempty Ultra registry")
    if any(type(owner) is not packed.UltraTorchMatrixOwner for owner in registry):
        raise UltraNativeCheckpointError("projection registry contains a foreign or unsupported owner")
    if len({id(owner) for owner in registry}) != len(registry) or len({owner.owner_id for owner in registry}) != len(registry):
        raise UltraNativeCheckpointError("projection registry repeats an authority or stable identity")
    paths, views, first, visiting, edges = {}, [], {}, set(), []
    count, estimate = 0, 4096
    def visit(module, path):
        nonlocal count, estimate
        if not isinstance(module, nn.Module) or id(module) in visiting:
            raise UltraNativeCheckpointError("projection module closure is cyclic or invalid")
        count += 1
        estimate += 512 + len(path.encode("utf-8")) * 8
        if count > max_nodes or estimate > metadata_budget * 32:
            raise UltraNativeCheckpointError("projection alias closure exceeds declared metadata admission")
        identity = id(module)
        alias = first.setdefault(identity, path)
        children = tuple((name, child) for name, child in module._modules.items() if child is not None)
        edges.append((path, identity, tuple((name, id(child)) for name, child in children)))
        if isinstance(module, packed.UltraTorchMatrixOwner):
            if type(module) is not packed.UltraTorchMatrixOwner:
                raise UltraNativeCheckpointError("projection owner subclasses require an explicit checkpoint protocol")
            paths.setdefault(identity, []).append(path)
        elif type(module) in _VIEW_TYPES:
            # Only repository-defined, exact view types execute this trusted
            # configuration getter. No callable comes from the saved bytes.
            views.append({"path": path, "aliasOf": alias, "type": type(module).__name__,
                          "configuration": module.get_extra_state()})
        elif isinstance(module, _VIEW_TYPES):
            raise UltraNativeCheckpointError("projection view subclasses require an explicit checkpoint protocol")
        visiting.add(identity)
        for name, child in children:
            visit(child, path + "." + name if path else name)
        visiting.remove(identity)
    visit(root, "")
    if set(paths) != {id(owner) for owner in registry}:
        raise UltraNativeCheckpointError("projection registry is missing, extra or no longer matches actual descendants")
    owners = tuple(sorted(registry, key=lambda owner: owner.owner_id))
    owner_paths = tuple((owner.owner_id, tuple(paths[id(owner)])) for owner in owners)
    return owners, owner_paths, tuple(views), tuple(edges)


def _byte_inventory(value, store, pointer, seen=None):
    seen = set() if seen is None else seen
    kind = type(value)
    if kind is bytes:
        if id(value) in seen:
            return 0
        seen.add(id(value))
        return len(value)
    if kind is VerifiedBlob:
        if value.store is not store or value.pointer != pointer:
            raise UltraNativeCheckpointError("projection byte leaf belongs to a foreign store or generation")
        if id(value) in seen:
            return 0
        seen.add(id(value))
        return value.size
    if kind is dict:
        if any(type(key) is not str for key in value):
            raise UltraNativeCheckpointError("projection metadata contains non-string keys")
        return sum(_byte_inventory(item, store, pointer, seen) for item in value.values())
    if kind in (tuple, list):
        return sum(_byte_inventory(item, store, pointer, seen) for item in value)
    if value is None or kind in (str, bool, int, float):
        return 0
    raise UltraNativeCheckpointError("projection state contains an executable or unsupported value")


def _materialize(value, cache):
    kind = type(value)
    if kind is VerifiedBlob:
        if id(value) in cache:
            return cache[id(value)]
        result, offset, digest = bytearray(value.size), 0, hashlib.sha256()
        for chunk in value.iter_chunks():
            if type(chunk) is not bytes or len(chunk) > value.store.chunk_bytes or offset + len(chunk) > value.size:
                raise UltraNativeCheckpointError("projection blob reader exceeded its admitted transfer boundary")
            result[offset:offset + len(chunk)] = chunk
            offset += len(chunk)
            digest.update(chunk)
        if offset != value.size or digest.hexdigest() != value.sha256:
            raise UltraNativeCheckpointError("projection blob materialization does not match its verified inventory")
        cache[id(value)] = bytes(result)
        return cache[id(value)]
    if kind is dict:
        return {key: _materialize(item, cache) for key, item in value.items()}
    if kind is tuple:
        return tuple(_materialize(item, cache) for item in value)
    if kind is list:
        return [_materialize(item, cache) for item in value]
    return value


def _logical_bytes(value):
    """Count each consumer, even when the store deduplicates identical blobs."""
    kind = type(value)
    if kind is bytes: return len(value)
    if kind is VerifiedBlob: return value.size
    if kind is dict: return sum(_logical_bytes(item) for item in value.values())
    if kind in (tuple, list): return sum(_logical_bytes(item) for item in value)
    return 0


def _state_parts(value, canonical):
    if (type(value) is not dict or set(value) != packed._FIELDS or value["format"] != packed.FORMAT
            or type(value["version"]) is not int or value["version"] != packed.VERSION
            or value["owner_id"] != canonical.owner_id):
        raise UltraNativeCheckpointError("projection state has a foreign owner, version or field closure")
    matrix = UltraConnectionMatrix.from_snapshot(value["matrix"])
    bias = None if value["bias"] is None else UltraConnectionMatrix.from_snapshot(value["bias"])
    if matrix.shape != canonical.matrix.shape or (bias is None) != (canonical.bias_matrix is None):
        raise UltraNativeCheckpointError("projection checkpoint geometry does not match the live owner")
    if bias is not None and bias.shape != canonical.bias_matrix.shape:
        raise UltraNativeCheckpointError("projection checkpoint bias geometry does not match the live owner")
    count = matrix.rows * matrix.columns + len(matrix.parallel)
    bias_count = 0 if bias is None else bias.columns + len(bias.parallel)
    return {"matrix": matrix, "bias": bias,
        "credits": packed._read_credits(value["eligibility"], count),
        "biasCredits": packed._read_credits(value["bias_eligibility"], bias_count),
        "rows": packed._read_stability(value["row_stability"], matrix.rows),
        "biasRows": packed._read_stability(value["bias_row_stability"], int(bias is not None)),
        "scale": packed._finite(value["scale"], "Ultra restored projection scale", positive=True),
        "rate": packed._finite(value["learning_rate"], "Ultra restored learning rate"),
        "strength": packed._finite(value["stability_strength"], "Ultra restored metaplastic strength"),
        "pending": packed._counter(value["pending_stability_events"], "Ultra restored pending events"),
        "revision": packed._counter(value["revision"], "Ultra restored projection revision")}


def _prepare_projection_restore(owners, entries, staged, *, _composite_source=None):
    """Validate the whole closure, then stage actual unpublished owners.

    The caller must already hold complete materialization/candidate admission
    and retain each appended candidate for cleanup on every failure path.
    """
    from .ultra_torch_paged_state import _header
    parts = tuple(_header(owner, entry["state"]) if owner._paged_activity_state else
        _state_parts(entry["state"], owner) for entry, owner in zip(entries, owners))
    for canonical, part, entry in zip(owners, parts, entries):
        if canonical._paged_activity_state:
            try:
                candidate = packed.UltraTorchMatrixOwner(canonical.owner_id, canonical.matrix,
                    bias=canonical.bias_matrix, scale=canonical.scale, learning_rate=canonical.learning_rate,
                    resources=canonical.resources, executor=canonical.executor,
                    paged_state_pool=canonical.paged_state_pool,
                    activity_dirty_page_limit=canonical._activity_dirty_page_limit)
            except BaseException as error:
                abandoned = getattr(error, "retirement_owner", None)
                if type(abandoned) is packed.UltraTorchMatrixOwner: staged.append(abandoned)
                raise
            staged.append(candidate)
            # No canonical state changes here. Page readers, bindings and range
            # checks are staged by the owner's explicit version3 protocol.
            grant = None if _composite_source is None else _composite_source.grant(canonical, candidate, entry["state"])
            candidate.set_extra_state(entry["state"], _restore_source=grant)
            continue
        try:
            candidate = packed.UltraTorchMatrixOwner(canonical.owner_id, part["matrix"], bias=part["bias"],
                scale=part["scale"], learning_rate=part["rate"], resources=canonical.resources, executor=canonical.executor)
        except BaseException as error:
            abandoned = getattr(error, "retirement_owner", None)
            if type(abandoned) is packed.UltraTorchMatrixOwner: staged.append(abandoned)
            raise
        staged.append(candidate)
        candidate._eligibility, candidate._bias_eligibility = part["credits"], part["biasCredits"]
        candidate._row_stability, candidate._bias_row_stability = part["rows"], part["biasRows"]
        candidate._packed_stability_strength = part["strength"]
        candidate._pending_stability_events, candidate.revision = part["pending"], part["revision"]


def _publish_projection_restore(root, closure, before, staged, *, max_nodes, metadata_budget):
    """Shared callback-free, all-owner CAS used by durable and batch restore."""
    owners = closure[0]
    if len(staged) != len(owners):
        raise UltraNativeCheckpointError("projection candidate owner closure is incomplete")
    with _locked((*owners, *staged)):
        if (_closure(root, max_nodes=max_nodes, metadata_budget=metadata_budget) != closure
                or tuple(_signature(owner) for owner in owners) != before):
            raise UltraNativeCheckpointError("projection source changed before atomic restoration publication")
        if any(owner._epoch >= _MAX_COUNTER for owner in owners):
            raise UltraNativeCheckpointError("projection restoration epoch is exhausted")
        changes = []
        for canonical, candidate in zip(owners, staged):
            fields = _SWAP_FIELDS
            if canonical._paged_activity_state:
                if (not candidate._paged_activity_state or candidate.paged_state_pool is not canonical.paged_state_pool):
                    raise UltraNativeCheckpointError("paged restoration cannot change the authorized page pool")
                fields += ("_credit_binding", "_bias_credit_binding", "_activity_dirty_page_limit")
            changes.append((canonical.__dict__, candidate.__dict__, canonical._epoch, fields,
                tuple(canonical.__dict__[field] for field in fields),
                tuple(candidate.__dict__[field] for field in fields)))
        try:
            # Existing dictionary slots only. No reservation, release, user
            # hook or neural computation runs in the publication window.
            for target, retiree, epoch, fields, old, new in changes:
                for field, value in zip(fields, new): target[field] = value
                target["_epoch"] = epoch + 1
                for field, value in zip(fields, old): retiree[field] = value
        except BaseException:
            for target, retiree, epoch, fields, old, new in changes:
                for field, value in zip(fields, old): target[field] = value
                target["_epoch"] = epoch
                for field, value in zip(fields, new): retiree[field] = value
            raise


class UltraNativeCheckpoint:
    """Owner-scoped projection lifecycle bridge, not a full-brain checkpoint."""
    def __init__(self, root, store, *, resources=None):
        if not isinstance(root, nn.Module) or type(store) is not UltraStateStore:
            raise TypeError("Ultra projection checkpoint requires a native module tree and actual UltraStateStore")
        if resources is not None and not isinstance(resources, ResourceHooks):
            raise TypeError("Ultra projection checkpoint resources require ResourceHooks")
        self.root, self.store, self.resources = root, store, resources or ResourceHooks()
        self._lock, self._busy, self._closed = threading.RLock(), False, False
        self._retired = []
        self._retirement_committed, self._retirement_receipt, self._retirement_error = False, None, None

    def _retire_lease(self, lease, payload, byte_count):
        self._retired.append(_Retirement(lease, payload, byte_count))

    def _retire_owner(self, owner):
        if owner._closed:
            # An initialization failure can own retryable charges without ever
            # opening a canonical matrix. Its accounting getter rightly rejects
            # live reads; retain its real retirement owner instead of masking
            # the original failure or losing the only cleanup handle.
            size = owner.retired_bytes
        else:
            inventory = owner.owned_payload_accounting()
            size = inventory["ownedPayloadBytes"] + inventory["metadataReserveBytes"]
        self._retired.append(_Retirement(owner, owner, size, True))

    def _cleanup(self, *, committed=None, receipt=None, operation_error=None):
        if committed is not None:
            self._retirement_committed = committed
            self._retirement_receipt, self._retirement_error = receipt, operation_error
        while self._retired:
            entry = self._retired[0]
            try:
                entry.resource.close() if entry.close_owner else entry.resource.release()
            except Exception as error:
                failure = UltraNativeCheckpointCleanupError(len(self._retired), committed=self._retirement_committed,
                    receipt=self._retirement_receipt, operation_error=self._retirement_error)
                failure.retirement_owner = self
                raise failure from error
            entry.payload = None
            self._retired.pop(0)
        self._retirement_committed, self._retirement_receipt, self._retirement_error = False, None, None

    @contextmanager
    def _operation(self):
        with self._lock:
            if self._closed or self._busy:
                raise RuntimeError("Ultra projection checkpoint is closed or already in an operation")
            if self._retired:
                failure = UltraNativeCheckpointCleanupError(len(self._retired), committed=self._retirement_committed,
                    receipt=self._retirement_receipt, operation_error=self._retirement_error)
                failure.retirement_owner = self
                raise failure
            self._busy = True
            try:
                yield
            finally:
                self._busy = False

    def _inspect(self):
        return _closure(self.root, max_nodes=self.store.max_nodes, metadata_budget=self.store.metadata_budget_bytes)

    def _metadata_lease(self):
        size = self.store.metadata_budget_bytes * 32 + self.store.chunk_bytes * 4 + 8192
        return self.resources.acquire(size, "Ultra projection checkpoint metadata closure"), size

    def save(self, revision):
        packed._counter(revision, "Ultra projection checkpoint revision")
        with self._operation():
            leases, committed, receipt, operation_error = [], False, None, None
            snapshot, states = None, []
            try:
                lease, size = self._metadata_lease()
                leases.append((lease, size))
                owners, paths, views, edges = self._inspect()
                with _locked(owners):
                    before = tuple(_signature(owner) for owner in owners)
                    size = sum(owner.owned_payload_accounting()["ownedPayloadBytes"] for owner in owners) * 2 + len(owners) * 8192
                lease = self.resources.acquire(size, "Ultra complete immutable projection checkpoint snapshot")
                leases.append((lease, size))
                with _locked(owners):
                    if self._inspect() != (owners, paths, views, edges) or tuple(_signature(owner) for owner in owners) != before:
                        raise UltraNativeCheckpointError("projection source changed during snapshot admission")
                    _snapshot_owner_states(owners, staged=states)
                    snapshot = {"format": FORMAT, "version": VERSION, "ownerScope": self.store.owner_scope,
                        "revision": revision, "views": views,
                        "owners": tuple({"ownerId": owner.owner_id, "paths": aliases, "state": state}
                                        for owner, (_identity, aliases), state in zip(owners, paths, states))}
                try:
                    pointer = self.store.save(snapshot, revision)
                except UltraStateCommitUncertain as error:
                    committed = True
                    receipt = self._receipt("save", error.pointer, owners, paths)
                    raise
                committed = True
                receipt = self._receipt("save", pointer, owners, paths)
                return receipt
            except BaseException as error:
                operation_error = error
                raise
            finally:
                captured = snapshot if snapshot is not None else states
                if captured:
                    self._retired.append(_Retirement(_SnapshotRetirement(captured), captured, 0, True))
                for lease, size in reversed(leases):
                    self._retire_lease(lease, snapshot, size)
                self._cleanup(committed=committed, receipt=receipt, operation_error=operation_error)

    def restore(self, pointer=None):
        with self._operation():
            leases, staged, committed, receipt, operation_error = [], [], False, None, None
            materialized = None
            try:
                lease, size = self._metadata_lease()
                leases.append((lease, size))
                owners, paths, views, edges = self._inspect()
                with _locked(owners):
                    before = tuple(_signature(owner) for owner in owners)
                    if any(owner._epoch >= _MAX_COUNTER for owner in owners):
                        raise UltraNativeCheckpointError("projection restoration epoch is exhausted")
                if pointer is None:
                    pointer = self.store.current_pointer()
                elif type(pointer) is dict:
                    pointer = StatePointer.from_record(pointer)
                if type(pointer) is not StatePointer or pointer.owner_scope != self.store.owner_scope:
                    raise UltraNativeCheckpointError("projection restore has no matching committed store pointer")
                loaded = self.store.load(pointer, lazy=True)
                if (type(loaded) is not dict or set(loaded) != _FIELDS or loaded["format"] != FORMAT
                        or type(loaded["version"]) is not int or loaded["version"] != VERSION
                        or loaded["ownerScope"] != self.store.owner_scope or type(loaded["revision"]) is not int
                        or loaded["revision"] != pointer.revision
                        or type(loaded["owners"]) is not tuple or loaded["views"] != views):
                    raise UltraNativeCheckpointError("projection checkpoint owner, layout, version or revision differs")
                if len(loaded["owners"]) != len(owners):
                    raise UltraNativeCheckpointError("projection checkpoint owner closure is missing or extra")
                for entry, owner, (_identity, aliases) in zip(loaded["owners"], owners, paths):
                    if (type(entry) is not dict or set(entry) != _OWNER_FIELDS
                            or entry["ownerId"] != owner.owner_id or entry["paths"] != aliases):
                        raise UltraNativeCheckpointError("projection checkpoint stable owners or alias paths differ")
                byte_count, logical_bytes = _resident_restore_inventory(loaded, owners, self.store, pointer)
                size = byte_count * 3 + logical_bytes * 2 + self.store.chunk_bytes * 4 + len(owners) * 16384
                lease = self.resources.acquire(size, "Ultra complete projection restore materialization and candidates")
                leases.append((lease, size))
                materialized = _materialize_restore_state(loaded, owners)
                _prepare_projection_restore(owners, materialized["owners"], staged)
                _publish_projection_restore(self.root, (owners, paths, views, edges), before, staged,
                    max_nodes=self.store.max_nodes, metadata_budget=self.store.metadata_budget_bytes)
                committed = True
                receipt = self._receipt("restore", pointer, owners, paths)
                return receipt
            except BaseException as error:
                operation_error = error
                raise
            finally:
                for candidate in staged:
                    self._retire_owner(candidate)
                for lease, size in reversed(leases):
                    self._retire_lease(lease, materialized, size)
                self._cleanup(committed=committed, receipt=receipt, operation_error=operation_error)

    @staticmethod
    def _receipt(operation, pointer, owners, paths):
        return {"format": FORMAT + "-receipt", "version": VERSION, "operation": operation,
            "committed": True, "pointer": pointer.record(), "ownerCount": len(owners),
            "ownerIds": tuple(owner.owner_id for owner in owners), "aliasPathCount": sum(len(aliases) for _owner, aliases in paths),
            "canonicalObjectIdentityPreserved": True, "growthRngIncluded": False, "fullBrainCheckpoint": False}

    def retry_cleanup(self):
        with self._lock:
            if self._busy:
                raise RuntimeError("cannot reenter Ultra projection checkpoint cleanup")
            self._busy = True
            try:
                count = len(self._retired)
                self._cleanup()
                return count
            finally:
                self._busy = False

    def inventory(self):
        with self._lock:
            return {"pendingRetirements": len(self._retired),
                "retainedCleanupReserveBytes": sum(entry.byte_count for entry in self._retired),
                "pendingCleanupCommitted": self._retirement_committed,
                "fullBrainCheckpoint": False, "processRssMeasured": False}

    def close(self):
        with self._lock:
            if self._busy:
                raise RuntimeError("cannot close an active Ultra projection checkpoint")
            self.retry_cleanup()
            self._closed = True


__all__ = ["UltraNativeCheckpoint", "UltraNativeCheckpointError", "UltraNativeCheckpointCleanupError"]
