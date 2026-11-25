"""Disposable same-format device tiles, owned by the existing Ultra allocator.

Only the sign2/strength5 tensors made by the ordinary projection are retained.
There is no speculative device allocation, decoded learned matrix, serialized
pointer, new admission policy or extra brain. Optional metadata uses the same
RAM ledger; pressure retires this custody before ordinary admission retries.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import threading
import weakref

import torch

from . import ultra_connections as _codec
from .offload import NeuralStateResourcePause


_SLOT = "_ultra_packed_tile_residency"
_ALLOCATORS = weakref.WeakSet()
_REGISTRY_LOCK = threading.RLock()
_RECLAIMING = ContextVar("ultra_packed_tile_retirement", default=False)
_MAX_TILES = 256
# Existing admitted residency is the incumbent. The bounded policy is
# exercised with an explicit slot count only until it qualifies on a real
# workload; uncertain eviction timings do not change ordinary retention.
_ALLOCATOR_TILES = None
_CLOCK_MAX_USES = 3


def _frontier(value):
    if (type(value) is not torch.Tensor or value.dtype != torch.uint8 or value.ndim != 1
            or value.device.type != "mps" or not value.is_contiguous()
            or value.is_conj() or value.is_neg() or torch._is_functional_tensor(value)):
        return None
    try: version = value._version
    except RuntimeError: return None  # Unversioned inference storage is not reused.
    return (id(value), version, value.untyped_storage()._cdata, value.storage_offset(), value.numel())


def _lease(allocator, value):
    identity = value.untyped_storage()._cdata
    return next((entry for entry in allocator._leases.values()
        if not entry.closed and entry.weak == identity and entry.owner is allocator), None)


def _source_supported(value):
    if type(value) is _codec.UltraConnectionMatrix:
        return (_codec._canonical_packed_slice_codec()
            and getattr(value.contact, "__func__", None) is _codec.UltraConnectionMatrix.contact)
    from .ultra_paged_connections import UltraPagedConnectionMatrix, _canonical_packed_slice_source
    return type(value) is UltraPagedConnectionMatrix and _canonical_packed_slice_source(value)


def _dispatch_supported(allocator):
    from .ultra_float_projection_kernel import _owned_dispatch
    if not _owned_dispatch(()): return False
    from .ultra_device_activity import current_device_activity
    activity = current_device_activity()
    return (activity is None or activity.allocator is allocator) and not (
        torch.jit.is_tracing() or torch.jit.is_scripting() or torch.compiler.is_compiling()
        or torch._C._are_functorch_transforms_active())


class _Tile:
    __slots__ = ("values", "frontiers", "leases", "borrowers", "uses")
    def __init__(self, values, frontiers, leases):
        self.values, self.frontiers, self.leases = values, frontiers, leases
        self.borrowers = self.uses = 0

    def valid(self, allocator):
        return (self.frontiers == tuple(_frontier(value) for value in self.values)
            and all(not lease.closed and allocator._leases.get(lease.native.token) is lease
                and lease.owner is allocator and lease.weak == frontier[2]
                for lease, frontier in zip(self.leases, self.frontiers)))


class _PackedTiles:
    """All methods use the allocator lock; eviction never takes owner locks."""
    __slots__ = ("allocator", "owner", "source", "resources", "binding", "device", "capacity",
        "metadata", "entries", "borrowers", "closed", "clock_ref", "__weakref__")
    def __init__(self, allocator, owner, binding, capacity):
        self.allocator, self.owner = allocator, weakref.ref(owner)
        self.source, self.resources, self.binding = None, None, binding
        self.device, self.capacity = "mps", capacity
        self.metadata, self.entries = None, OrderedDict()
        self.borrowers, self.closed = 0, False
        self.clock_ref = weakref.ref(self)

    def _finish_locked(self):
        if self.closed and not self.borrowers and self.metadata is not None:
            self.allocator._retired_ram.append(self.metadata)
            self.metadata = None

    def invalidate_locked(self):
        changed = bool(self.entries) or self.metadata is not None
        if self.entries: self.allocator._packed_tile_retirement_pending.add(self.device)
        self.closed = True
        for key in self.entries:
            self.allocator._packed_tile_clock.pop((self.clock_ref, key), None)
        self.entries.clear()
        self.source = self.resources = self.binding = None
        self._finish_locked()
        return changed

    def remove_locked(self, key):
        entry = self.entries.pop(key, None)
        self.allocator._packed_tile_clock.pop((self.clock_ref, key), None)
        if entry is not None:
            self.allocator._packed_tile_retirement_pending.add(self.device)

    def evict_unused_locked(self, device=None):
        if device is not None and device != self.device: return False
        removed = False
        for key, entry in tuple(self.entries.items()):
            if not entry.borrowers:
                self.remove_locked(key)
                removed = True
        if not self.entries and not self.borrowers:
            removed = self.invalidate_locked() or removed
        return removed

    def __del__(self):
        # No native calls or lease releases from a Python finalizer. Actual
        # storage weak proofs and queued metadata remain with the allocator.
        if getattr(self, "allocator", None) is not None and hasattr(self, "entries"):
            with self.allocator._lock: self.invalidate_locked()


def _room_locked(allocator, incoming):
    """TensorFold-style demand CLOCK over the original exact owner entries.

    Only retention is bounded here. The required ordinary transfer already
    has its own RCC allocation; native weak proof still decides release and
    any physical credit. This does not change the existing pressure retry.
    """
    clock = allocator._packed_tile_clock
    if _ALLOCATOR_TILES is None:
        return True
    if len(clock) < _ALLOCATOR_TILES:
        return True
    for _ in range(len(clock) * (_CLOCK_MAX_USES + 1)):
        if len(clock) < _ALLOCATOR_TILES:
            return True
        node = next(iter(clock))
        root, key = node
        cache = root()
        entry = None if type(cache) is not _PackedTiles or cache.closed else cache.entries.get(key)
        if entry is None or cache.allocator is not allocator:
            del clock[node]
            continue
        clock.move_to_end(node)
        # Returning current tiles or any retained borrower may still be in
        # a native command. Even newly demanded large matrices cannot churn
        # through their own admitted warm subset.
        if cache is incoming or cache.borrowers or entry.borrowers:
            continue
        if entry.uses:
            entry.uses -= 1
            continue
        cache.remove_locked(key)
        if not cache.entries:
            cache.invalidate_locked()
    return len(clock) < _ALLOCATOR_TILES


def _adopt_locked(cache, key, values, frontiers, leases):
    if cache.closed or len(cache.entries) >= cache.capacity or not _room_locked(cache.allocator, cache):
        return None
    node = cache.clock_ref, key
    clock = cache.allocator._packed_tile_clock
    try:
        entry = _Tile(values, frontiers, leases)
        if _ALLOCATOR_TILES is not None:
            clock[node] = None
        cache.entries[key] = entry
    except MemoryError:
        clock.pop(node, None)
        return None  # Required transfer remains the ordinary local result.
    entry.borrowers += 1; cache.borrowers += 1
    return entry


def retire_owner_packed_tiles(owner):
    cache = owner.__dict__.get(_SLOT)
    if type(cache) is not _PackedTiles or cache.owner() is not owner: return False
    with cache.allocator._lock: return cache.invalidate_locked()


def reclaim_optional_packed_tiles(policy):
    """Existing RAM-pressure hook; never imports/creates a new cache scope."""
    if _RECLAIMING.get(): return False
    token = _RECLAIMING.set(True)
    try:
        with _REGISTRY_LOCK: known = tuple(_ALLOCATORS)
        allocators = {allocator for allocator in known if allocator.policy is policy and not allocator._closed}
        return any([allocator._reclaim_packed_tiles() for allocator in allocators])
    finally: _RECLAIMING.reset(token)


def _binding(owner, snapshot, allocator, device, base, transfer, original):
    from .ultra_torch import UltraTorchMatrixOwner, UltraProjectionSnapshot
    from .ultra_device_resources import UltraDeviceResources
    if (type(owner) is not UltraTorchMatrixOwner or type(snapshot) is not UltraProjectionSnapshot
            or type(allocator) is not UltraDeviceResources or device.type != "mps" or owner._closed
            or snapshot.closed or snapshot.retirement_owner is not owner
            or snapshot.authority_matrix is not owner._matrix or snapshot.epoch != owner._epoch
            or snapshot.revision != owner.revision or not _source_supported(owner._matrix)
            or not _source_supported(snapshot.matrix) or not _dispatch_supported(allocator)
            or base is not original[0] or getattr(base, "__code__", None) is not original[1]
            or transfer is not original[2] or getattr(transfer, "__code__", None) is not original[3]):
        return None
    grant = allocator._known_grants.get("mps")
    if grant is None or allocator._closed or allocator.manager is not allocator.policy.device_resources:
        return None
    return (owner._epoch, owner.revision, id(owner._matrix), id(allocator), id(allocator.policy),
        id(allocator.manager), tuple(sorted(grant.items())), original)


def _make_cache(owner, snapshot, allocator, binding):
    capacity = min(_MAX_TILES, ((snapshot.matrix.rows + 31) // 32) * ((snapshot.matrix.columns + 255) // 256))
    # The original cache owns its cleanup before a real RAM promise issues.
    cache = _PackedTiles(allocator, owner, binding, capacity)
    try:
        # Metadata, not device capacity. A refused optional lease simply leaves
        # the original tensors local to this ordinary projection.
        cache.metadata = allocator.policy.reserve_ram(2048 + capacity * 768, "Ultra optional packed tile metadata")
    except NeuralStateResourcePause:
        return None
    try:
        cache.source, cache.resources = owner._matrix, owner.resources
        with allocator._lock:
            with _REGISTRY_LOCK:
                _ALLOCATORS.add(allocator)
            allocator._packed_tile_caches.add(cache)
            owner.__dict__[_SLOT] = cache
    except BaseException as operation:
        # A traceback can keep the failed cache alive. Hand off the exact
        # lease now, without waiting for finalization or crediting it early.
        try:
            with allocator._lock:
                if owner.__dict__.get(_SLOT) is cache: owner.__dict__.pop(_SLOT)
                cache.invalidate_locked()
        except BaseException as cleanup:
            try: operation.cleanup_error, operation.retirement_owner = cleanup, cache
            except BaseException: pass
        raise
    return cache


@contextmanager
def projection_packed_tile(owner, snapshot, allocator, device, row, rows, column, columns, *, base, transfer, original, capability):
    """Yield exact ordinary byte buffers, optionally reusing their live lease."""
    owner._require_capability(capability)
    from .acceleration import acceleration_enabled
    binding = (_binding(owner, snapshot, allocator, device, base, transfer, original)
               if acceleration_enabled() else None)
    cache, entry = owner.__dict__.get(_SLOT), None
    key = (row, rows, column, columns)
    if type(cache) is not _PackedTiles or cache.owner() is not owner:
        # A copied/foreign Python slot is neither read nor retirement authority
        # over its issuer's cache. Keep that other owner's custody untouched.
        cache = None
    if type(cache) is _PackedTiles:
        with cache.allocator._lock:
            if (binding is None or cache.allocator is not allocator or cache.closed
                    or cache.owner() is not owner or cache.source is not owner._matrix
                    or cache.resources is not owner.resources or cache.binding != binding):
                cache.invalidate_locked()
                cache = None
            else:
                entry = cache.entries.pop(key, None)
                if entry is not None:
                    if not entry.valid(allocator):
                        allocator._packed_tile_clock.pop((cache.clock_ref, key), None)
                        allocator._packed_tile_retirement_pending.add(cache.device)
                        entry = None
                    else: cache.entries[key] = entry
                if entry is not None:
                    if _ALLOCATOR_TILES is not None:
                        entry.uses = min(_CLOCK_MAX_USES, entry.uses + 1)
                    entry.borrowers += 1; cache.borrowers += 1
    if entry is None:
        packed = base(snapshot.matrix, row, rows, column, columns)
        signs = transfer(allocator, packed.signs, device, "Ultra device projection packed signs")
        strengths = transfer(allocator, packed.strengths, device, "Ultra device projection packed strengths")
        values = (signs, strengths)
        # Admission may have retired the cache while making these ORIGINAL
        # allocations. Re-check the exact live generation before adoption.
        if binding is not None and _binding(owner, snapshot, allocator, device, base, transfer, original) == binding:
            if cache is None or cache.closed:
                cache = _make_cache(owner, snapshot, allocator, binding)
            if cache is not None:
                with allocator._lock:
                    frontiers = tuple(_frontier(value) for value in values)
                    leases = tuple(_lease(allocator, value) for value in values)
                    if not cache.closed and all(value is not None for value in (*frontiers, *leases)):
                        # A sequential projection wider than this optional
                        # cache must not cycle through and evict every warm
                        # tile before its next use. Retain the bounded warm
                        # subset; all other tiles still run the ordinary path.
                        entry = _adopt_locked(cache, key, values, frontiers, leases)
                        if entry is None and not cache.entries and not cache.borrowers:
                            cache.invalidate_locked()
        if entry is None:
            yield values
            return
    try:
        # Existing byte ownership and cooperative write fences remain live
        # throughout every kernel using the borrowed tile.
        with allocator.read_fence(entry.values): yield entry.values
    finally:
        with allocator._lock:
            entry.borrowers -= 1; cache.borrowers -= 1
            if cache.closed: allocator._packed_tile_retirement_pending.add(cache.device)
            cache._finish_locked()


from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())
