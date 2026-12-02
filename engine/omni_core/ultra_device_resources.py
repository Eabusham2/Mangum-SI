"""Ultra-only main-granted accelerator leases bound to actual Tensor storage.

Device promises are atomic in the existing shared ledger. Unified MPS memory
also uses the existing RAM lease; the device table is a selected-device
constraint, never another physical RAM allowance. Native StorageImpl weak
handles retain charges across views/autograd without retaining Tensor values.
This is cooperative admission, not an OS physical-page reservation.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
import math
import sys
import threading
import weakref

import torch

from .offload import ResourcePolicy, NeuralStateResourcePause, _POLICY_RESOURCE_LEASE_NATIVE_CLASS
from .shared_resource_ledger import SharedQuotaPause, _DeviceReservationReceipt, _SHARED_ALLOCATION_LEASE_NATIVE_CLASS
from .device_resources import DeviceResourceAdmissionError
from .accelerator_storage import (OPTIONAL_STORAGE_BACKENDS, optional_allocator_limit,
    optional_storage_execution, synchronize_optional_device)


_MAX = (1 << 53) - 1
_RUNTIME_LOCK = threading.RLock()
_RUNTIME_CUSTODY = {}
_COMMAND_WINDOW = ContextVar("ultra_owned_device_read_command_window", default=None)
_OPTIONAL_STORAGE_OWNERS = set()
_OPTIONAL_STORAGE_LOCK = threading.RLock()
_STORAGE_TRACE, _STORAGE_PROFILE = sys.gettrace, sys.getprofile
_storage_trace, _storage_profile, _storage_count = partial(_STORAGE_TRACE), partial(_STORAGE_PROFILE), partial(len)
_STORAGE_HINTS_SUPPORTED = (sys.implementation.name == "cpython" and sys.version_info[:2] < (3, 12)
    and all(type(probe) is type(len) and probe.__self__ is sys
        for probe in (_STORAGE_TRACE, _STORAGE_PROFILE)))


class _ProcessRuntimeCustodian:
    """Irreducible backend bytes, with no policy/model/cursor references."""
    def __init__(self, ledger, owner, device, group, records):
        self.ledger, self.owner, self.device, self.group = ledger, owner, device, group
        self.records = list(records)

    def key(self):
        return (str(self.ledger.path), self.ledger.pid, self.ledger.session, self.owner, self.device)

    def take(self):
        records, self.records = self.records, []
        return records

    def status(self):
        return {"owner": self.owner, "executionDevice": self.device,
            "retainedRamBytes": sum(entry["size"] for entry in self.records),
            "basis": "measured-irreducible-process-runtime-until-reclaim-or-process-death",
            "neuralStateRetained": False}


class UltraDeviceCustodyError(RuntimeError):
    def __init__(self, owner, pending, *, operation_error=None):
        self.retirement_owner, self.pending_retirements = owner, pending
        self.operation_error = operation_error
        super().__init__(f"Ultra device storage retains {pending} allocation lifetimes for explicit cleanup")


class _RefusedDeviceOutputs:
    """An already-materialized batch that cannot be published by its caller."""
    __slots__ = ("values", "error")

    def __init__(self, values, error):
        self.values, self.error = values, error


class _UnusedRamRetirement:
    """Keep both original transactions and retry only the unsettled phase."""
    __slots__ = ("ram", "shrunk")

    def __init__(self, ram):
        self.ram, self.shrunk = ram, False

    def finish(self):
        if not self.shrunk:
            self.ram.shrink_pending(0)
            self.shrunk = True
        self.ram.release()


class _DeviceLease:
    def __init__(self, owner, native, ram, ram_size, size, device):
        self.owner, self.native, self.ram = owner, native, ram
        self.ram_size = ram_size
        self.size, self.device = size, device
        self.weak, self.closed, self.bound = None, False, False
        self.unused_ram_retirement = None
        self.read_envelope_held = False
        self.counted_packed = False

    def bind(self, value):
        if self.closed or self.bound or type(value) is not torch.Tensor or str(value.device).split(":")[0] != self.device.split(":")[0]:
            raise ValueError("Ultra device lease needs its own exact Tensor allocation")
        actual = self.owner.canonical(value.device)
        if actual != self.device: raise ValueError("Ultra device tensor was allocated on a different requested device")
        storage = value.untyped_storage()
        if storage.nbytes() != self.size:
            raise ValueError("Ultra device Tensor storage differs from its admitted exact byte inventory")
        self.weak = storage._weak_ref()
        # Keep the actual storage proof before committing; a lost ledger ack
        # cannot erase the already allocated Tensor's ownership.
        self.bound = True
        self.native.bind_allocated()
        self.owner._adopt_ram(self)
        return value

    def expired(self):
        if self.read_envelope_held:
            return False  # Explicit source reader, not a dead Tensor promise.
        return self.weak is None or torch.UntypedStorage._expired(self.weak)

    def release(self):
        if self.closed: return
        if not self.read_envelope_held and not self.expired():
            raise UltraDeviceCustodyError(self.owner, 1)
        if self.read_envelope_held and (self.size != 0 or self.weak is not None):
            raise RuntimeError("read-only envelope cannot release a neural/tensor allocation")
        self.native.release()
        self.owner._adopt_ram(self)
        if self.weak is not None:
            torch.UntypedStorage._free_weak_ref(self.weak)
            self.weak = None
        self.closed = True
        self.read_envelope_held = False
        if self.counted_packed:
            self.owner._execution_counters["corePageOuts"] += 1
            self.counted_packed = False


class _DeviceBatchLease(_DeviceLease):
    """One pre-admitted operation: retain its total until ALL outputs retire."""
    def __init__(self, *args):
        super().__init__(*args)
        self.weaks = []

    def capture(self, values):
        # Publish each native weak handle immediately; validation/ledger acks
        # may fail afterwards without losing actual allocated-storage custody.
        seen = set(self.weaks)
        if type(values) not in (tuple, list): return
        for value in values:
            if type(value) is torch.Tensor:
                storage = value.untyped_storage()
                if storage._cdata not in seen:
                    self.weaks.append(storage._weak_ref())
                    seen.add(storage._cdata)

    def bind_outputs(self, values, sizes):
        self.capture(values)
        if self.closed or self.bound or type(values) is not tuple or len(values) != len(sizes):
            raise ValueError("Ultra device batch needs its exact fresh Tensor output tuple")
        seen = set()
        for value, size in zip(values, sizes):
            if type(value) is not torch.Tensor or self.owner.canonical(value.device) != self.device:
                raise ValueError("Ultra device batch output has a foreign type/device")
            storage = value.untyped_storage()
            if storage.nbytes() != size or storage._cdata in seen:
                raise ValueError("Ultra device batch output storage differs from its exact nonalias byte inventory")
            seen.add(storage._cdata)
        self.bound = True
        self.native.bind_allocated()
        self.owner._adopt_ram(self)
        return values

    def expired(self):
        return all(torch.UntypedStorage._expired(handle) for handle in self.weaks)

    def release(self):
        if self.closed: return
        if not self.expired(): raise UltraDeviceCustodyError(self.owner, 1)
        self.native.release()
        self.owner._adopt_ram(self)
        while self.weaks:
            torch.UntypedStorage._free_weak_ref(self.weaks.pop())
        self.closed = True


class _DeviceCommandWindow:
    """Hold one real allocator-growth promise through a trusted read/CAS.

    Operations may reuse ONLY already-admitted workspace buffers. No new
    Tensor outputs, callbacks or serialized callables are introduced here.
    Ordinary controller allocations pause while this exclusive window is live.
    """
    def __init__(self, owner, device, purpose):
        self.owner, self.device, self.purpose = owner, owner.canonical(device), purpose
        self.lease, self.active, self.thread = None, False, None
        self._token = None

    def __enter__(self):
        owner = self.owner
        lease, previous = None, None
        owner._lock.acquire()
        try:
            owner._begin()
            try:
                lease = self.lease = owner._reserve(0, self.device, self.purpose)
                self.active, self.thread = True, threading.get_ident()
                previous = _COMMAND_WINDOW.get()
                self._token = _COMMAND_WINDOW.set(self)
                return self
            except BaseException as operation:
                self.active, self.thread = False, None
                try:
                    try:
                        if self._token is not None:
                            _COMMAND_WINDOW.reset(self._token)
                        elif _COMMAND_WINDOW.get() is self:
                            # Publication succeeded but its token was not
                            # delivered to the Python owner before Stop.
                            _COMMAND_WINDOW.set(previous)
                    finally:
                        self._token = None
                        if lease is not None:
                            # The body never ran. Release the original
                            # unbound promise, not a newly bound storage.
                            lease.release()
                            owner._leases.pop(lease.native.token, None)
                except BaseException as cleanup:
                    # The original allocation queue still owns a release
                    # refusal (including a lost commit acknowledgement).
                    try:
                        # A failed borrower must not ask a containing
                        # operation to close the shared allocator.
                        operation.device_reservation_retirement_owner = owner
                        operation.cleanup_error = cleanup
                    except BaseException:
                        pass
                finally:
                    owner._busy = False
                raise
        except BaseException:
            owner._lock.release()
            raise

    def execute(self, factory):
        owner = self.owner
        if (not self.active or self.thread != threading.get_ident() or not owner._busy
                or _COMMAND_WINDOW.get() is not self
                or owner._factory_thread is not None or not callable(factory)):
            raise RuntimeError("trusted device command requires its exact held native window")
        owner._factory_thread = self.thread
        try: return factory(self.device)
        finally: owner._factory_thread = None

    def __exit__(self, kind, error, traceback):
        owner = self.owner
        if not self.active or self.thread != threading.get_ident():
            # A rejected foreign/double close must not release somebody else's
            # live RLock or clear its resource-callback reentry protection.
            raise RuntimeError("native device command window cannot transfer or close twice")
        # Admission/retirement callbacks may not borrow an in-flight window.
        # It is visible only to prepared workspaces during its trusted body.
        published = _COMMAND_WINDOW.get() is self
        interrupted = None
        try:
            _COMMAND_WINDOW.reset(self._token); self._token = None
        except BaseException as stop:
            # A rejected token (including a same-thread copied context) is
            # not permission to retire the actual window held elsewhere.
            if not published or type(stop) in (TypeError, ValueError, RuntimeError):
                raise
            if not isinstance(stop, (InterruptedError, KeyboardInterrupt)):
                from .working_attention_paging import WorkingAttentionCancelled
                if not isinstance(stop, WorkingAttentionCancelled): raise
            if _COMMAND_WINDOW.get() is self:
                # Stop preceded the reset. When reset already succeeded its
                # token was consumed; do not present that same token again.
                try: _COMMAND_WINDOW.reset(self._token)
                except BaseException as refusal: raise stop from refusal
            self._token = None
            interrupted = stop
        try:
            # No new GPU Tensor is needed to bind a zero-logical-byte command
            # window. Its real backend-pool growth is independently sampled.
            self.lease.bound = True
            self.lease.native.bind_allocated()
            owner._adopt_ram(self.lease)
            self.lease.release()
            owner._leases.pop(self.lease.native.token, None)
        except BaseException as cleanup:
            if interrupted is None:
                raise UltraDeviceCustodyError(owner, len(owner._leases), operation_error=error or cleanup) from cleanup
            operation = error if error is not None else interrupted
            # Keep the real lease on the existing queue for explicit retry.
            # The saved operation must not offer to close the whole allocator.
            try:
                operation.device_reservation_retirement_owner = owner
                operation.cleanup_error = cleanup
            except BaseException:
                pass
        finally:
            self.active, self.thread = False, None
            owner._factory_thread, owner._busy = None, False
            owner._lock.release()
        if interrupted is not None and error is None:
            raise interrupted
        return False


class UltraDeviceResources:
    """One actual Ultra policy/engine owner's device allocation custody."""
    def __init__(self, policy):
        if not isinstance(policy, ResourcePolicy) or policy.hardware_tier != "ultra-workstation":
            raise ValueError("Ultra device resources require their actual explicit Ultra policy")
        self._initialize_storage_owner(policy)

    def _initialize_storage_owner(self, policy):
        if policy.device_resources is None:
            raise ValueError("Ultra device allocation requires selected DeviceResourceManager settings")
        if not all(hasattr(torch.UntypedStorage, name) for name in ("_weak_ref", "_expired", "_free_weak_ref")):
            raise RuntimeError("Ultra device allocation requires exact native storage-lifetime APIs")
        self.policy, self.manager = policy, policy.device_resources
        self._lock, self._busy, self._closed = threading.RLock(), False, False
        self._leases, self._queue, self._retired_ram = {}, deque(), deque()
        self._cache_ram, self._known_grants, self._host_status, self._observations = [], {}, {}, {}
        self._cache_growth = None
        self._cache_uncertain_shrink = None
        self._cache_zero_retirement = None
        self._runtime_transfers = []
        self._factory_thread = None
        self._read_fences = {}
        self._storage_hints = {}
        self._packed_tile_caches = weakref.WeakSet()
        self._packed_tile_clock = OrderedDict()
        self._packed_tile_retirement_pending = set()
        self._reclaiming_packed_tiles = False
        self._byte_storage_only = False
        self._execution_counters = {"coreTransferBytes": 0, "corePageIns": 0,
            "corePageOuts": 0, "activationTransferBytes": 0}

    @staticmethod
    def canonical(device):
        value = torch.device(device)
        if value.type == "mps" and value.index in (None, 0): return "mps"
        if value.type == "cuda":
            return "cuda:" + str(torch.cuda.current_device() if value.index is None else value.index)
        if value.type in OPTIONAL_STORAGE_BACKENDS and value.index is not None:
            return "%s:%d" % (value.type, value.index)
        raise ValueError("Ultra accelerator allocation requires an exact supported registered device")

    def native_target(self, device=None):
        """Check native math authority separately from optional byte storage."""
        if self._byte_storage_only:
            raise ValueError("optional storage ownership is not native neural execution authority")
        from .optional_native_execution import ultra_native_target
        selected = torch.device(self.policy.execution_device)
        # Existing explicit MPS owners can be used by component callers whose
        # CPU policy has not selected execution. The unchanged Main MPS grant
        # is still mandatory; registered SDK math never borrows this path.
        requested = ("mps" if selected.type == "cpu" else selected) if device is None else device
        target = ultra_native_target(self.policy, requested)
        if not (selected.type == "cpu" and target.type == "mps") and self.canonical(target) != self.canonical(selected):
            raise ValueError("Ultra native activity cannot cross its selected Main-granted device")
        return target

    def _begin(self):
        if self._closed or self._busy: raise RuntimeError("Ultra device allocation is closed or cannot reenter a resource callback")
        self._busy = True

    def _reap(self, limit):
        if self._cache_growth is not None: self._reconcile_cache_growth()
        if self._cache_uncertain_shrink is not None: self._reconcile_cache_shrink()
        while self._retired_ram:
            self._retired_ram[0].release(); self._retired_ram.popleft()
        for _index in range(min(limit, len(self._queue))):
            token = self._queue.popleft()
            lease = self._leases.get(token)
            if lease is None: continue
            if lease.expired():
                try: lease.release()
                except BaseException:
                    self._queue.appendleft(token)
                    raise
                del self._leases[token]
            elif lease.read_envelope_held:
                # No device Tensor output exists to bind. Keep the original
                # pending growth charge until its explicit reader releases it.
                self._queue.append(token)
            else:
                try:
                    if not lease.native.bound: lease.native.bind_allocated()
                    self._adopt_ram(lease)
                except BaseException:
                    self._queue.appendleft(token)
                    raise
                self._queue.append(token)

    def _observation(self, device, host_status, expected_grant, grant, *, retirement=False):
        if grant != expected_grant:
            raise SharedQuotaPause("device selection changed during allocation admission", {"recoverable": True})
        observation = self.manager.device_budget(device, host_status, fresh=True)
        actual, _budget = self.manager._entry(device, host_status, fresh=True)
        allocated, reserved = actual.get("allocatedBytes"), actual.get("reservedBytes")
        if type(allocated) is not int or type(reserved) is not int:
            raise SharedQuotaPause("actual device allocator counters are unavailable", observation)
        observation = {**observation, "allocatedBytes": max(allocated, reserved),
            "reusableAllocatorBytes": max(0, reserved - allocated)}
        if retirement:
            # Cleanup needs actual allocator residency, not permission to make
            # new allocations after a brain's main runtime grant was removed.
            observation["capacityMeasured"] = actual.get("availableBytes") is not None
        self._observations[device] = observation
        return observation

    def _apply_limit(self, device, host_status, grant, maximum_process_bytes):
        # Ordinary allocations keep their selected owner limit. Shared
        # read headroom uses the actual Main process-group bound: actor
        # logical quotas are still checked independently by the transaction.
        actual, budget = self.manager._entry(device, host_status, fresh=True)
        # This is the last actual measurement after the ledger observation.
        # An earlier valid sample or the discovery denominator cannot stand
        # in for missing counters when setting a process-global cap.
        available, allocated, reserved = (actual.get("availableBytes"), actual.get("allocatedBytes"),
            actual.get("reservedBytes"))
        if any(type(value) is not int or not 0 <= value <= _MAX for value in (available, allocated, reserved)):
            raise SharedQuotaPause("device allocator capacity is unavailable at the final limit boundary",
                {"executionDevice": device, "allocatorLimitApplied": False, "allocatorMeasurementVerified": False})
        denominator = actual.get("recommendedLimitBytes") if actual["backend"] == "mps" else actual.get("totalBytes")
        ceiling = min(grant["ceiling"], budget["ceilingBytes"], maximum_process_bytes)
        if actual["backend"] in OPTIONAL_STORAGE_BACKENDS and grant.get("retained_read_envelope_bytes", 0):
            ceiling = min(grant["process_allocator_ceiling"], maximum_process_bytes)
        if type(denominator) is not int or denominator <= 0 or ceiling <= 0:
            raise SharedQuotaPause("device allocator capacity is unavailable or disabled", {"executionDevice": device})
        used = max(allocated, reserved)
        if used > min(ceiling, denominator):
            raise SharedQuotaPause("current device allocator residency exceeds its selected process cap",
                {"executionDevice": device, "allocatorLimitApplied": False, "allocatorMeasurementVerified": True,
                    "allocatorAllocatedBytes": used})
        fraction = min(1., ceiling / denominator)
        try:
            if actual["backend"] == "mps":
                self.manager.torch.mps.set_per_process_memory_fraction(fraction)
            elif actual["backend"] == "cuda":
                self.manager.torch.cuda.set_per_process_memory_fraction(fraction, device)
            elif actual["backend"] in OPTIONAL_STORAGE_BACKENDS:
                optional_allocator_limit(self.manager.torch, device, fraction)
            else:
                raise SharedQuotaPause("Ultra device backend was not qualified", {"executionDevice": device})
        except (AttributeError, RuntimeError, ValueError, OSError) as error:
            raise SharedQuotaPause("Ultra main-granted device allocator limit could not be applied",
                {"executionDevice": device, "allocatorLimitApplied": False}) from error

    def _cache_bytes(self, device):
        total = sum(entry["size"] for entry in self._cache_ram if entry["device"] == device)
        if self._cache_growth is not None:
            entry = self._unlisted_cache_growth()
            if entry is not None and entry["device"] == device: total += entry["size"]
        return total

    def _unlisted_cache_growth(self):
        entry = self._cache_growth
        if entry is not None and not entry.get("shrinkPending") and not any(item is entry for item in self._cache_ram):
            return entry
        return None

    def _reconcile_cache_growth(self):
        growth = self._cache_growth
        source = None if growth is None else growth.get("source")
        if growth is not None and growth.get("shrinkPending"):
            wrapper = growth["lease"]
            native = wrapper._lease if type(wrapper) is _POLICY_RESOURCE_LEASE_NATIVE_CLASS else None
            ledger = self.policy.shared_ledger
            if (type(source) not in (_DeviceLease, _DeviceBatchLease) or source.owner is not self
                    or source.ram is not wrapper or source.device != growth["device"]
                    or source.native.ledger is not ledger or self._leases.get(source.native.token) is not source
                    or type(native) is not _SHARED_ALLOCATION_LEASE_NATIVE_CLASS
                    or native.ledger is not ledger or native.kind != "ram"):
                raise RuntimeError("allocator cache adoption lost its exact original RAM owner")
            with ledger._transaction() as db:
                row = db.execute("SELECT bytes FROM leases WHERE token=? AND owner=? AND kind='ram' "
                    "AND state='pending' AND pid=? AND session=?",
                    (native.token, self.policy.shared_resource_owner_id, ledger.pid, ledger.session)).fetchone()
            if row == (growth["size"],):
                del growth["shrinkPending"]
            elif row == (source.ram_size,):
                # The old shrink did not commit. Reuse the still-held
                # envelope with a new sample, not the stale old target even
                # if the original device row is still marked bound.
                ledger.record_device_sample(source.native.grant["memory_group_id"], observe=source.native.observer)
                self._cache_growth = None
                return
            else:
                raise RuntimeError("allocator cache adoption could not verify its original pending RAM bytes")
        if source is not None:
            if source.ram is growth["lease"]:
                source.ram = None
            elif source.ram is not None:
                raise RuntimeError("allocator cache growth lost its exact original RAM owner")
            del growth["source"]
        entry = self._unlisted_cache_growth()
        if entry is not None: self._cache_ram.append(entry)
        self._cache_growth = None

    def _adopt_ram(self, lease):
        if self._cache_growth is not None: self._reconcile_cache_growth()
        if lease.ram is None: return
        retirement = lease.unused_ram_retirement
        if retirement is not None:
            if retirement.ram is not lease.ram:
                raise RuntimeError("unused allocator RAM retirement lost its original lease")
            retirement.finish()
            lease.ram, lease.unused_ram_retirement = None, None
            return
        observation = self._observations[lease.device]
        needed = max(0, observation["allocatedBytes"] - self._cache_bytes(lease.device))
        if needed > lease.ram_size:
            raise UltraDeviceCustodyError(self, len(self._leases), operation_error=RuntimeError(
                "actual allocator growth exceeded its admitted unified-RAM envelope"))
        if needed:
            entry = {"device": lease.device, "lease": lease.ram, "size": needed, "source": lease, "shrinkPending": True}
            # Own both possible outcomes before calling SQLite. Receipt
            # failure must not turn subsequent growth into a larger shrink.
            self._cache_growth = entry
            entry["lease"].shrink_pending(needed)
            del entry["shrinkPending"]
            lease.ram = None
            del entry["source"]
            self._cache_ram.append(entry)
            self._cache_growth = None
        else:
            retirement = _UnusedRamRetirement(lease.ram)
            lease.unused_ram_retirement = retirement
            retirement.finish()
        lease.ram, lease.unused_ram_retirement = None, None

    def _reconcile_cache_shrink(self):
        entry, previous, target = self._cache_uncertain_shrink
        wrapper = entry["lease"]
        native = wrapper._lease if type(wrapper) is _POLICY_RESOURCE_LEASE_NATIVE_CLASS else None
        ledger = self.policy.shared_ledger
        if (type(native) is not _SHARED_ALLOCATION_LEASE_NATIVE_CLASS or native.ledger is not ledger
                or native.kind != "ram" or entry["size"] != previous
                or not any(item is entry for item in self._cache_ram)):
            raise RuntimeError("allocator cache shrink lost its exact RAM owner")
        # A failed acknowledgement is ambiguous. Inspect the exact pending
        # row before computing a new adjustment; never replay the old smaller
        # request against growth that appeared after an uncommitted shrink.
        with ledger._transaction() as db:
            row = db.execute("SELECT bytes FROM leases WHERE token=? AND owner=? AND kind='ram' "
                "AND state='pending' AND pid=? AND session=?",
                (native.token, self.policy.shared_resource_owner_id, ledger.pid, ledger.session)).fetchone()
        if row == (target,):
            entry["size"] = target
            if target == 0: self._cache_zero_retirement = entry
        elif row != (previous,):
            raise RuntimeError("allocator cache shrink could not verify its original pending RAM bytes")
        self._cache_uncertain_shrink = None

    def _refresh_cache(self, device):
        if self._cache_growth is not None: self._reconcile_cache_growth()
        if self._cache_uncertain_shrink is not None: self._reconcile_cache_shrink()
        retiring = self._cache_zero_retirement
        if retiring is not None:
            # Its zero shrink was already acknowledged. Retire the exact
            # token, even when the next allocator sample shows new growth.
            retiring["lease"].release()
            self._cache_ram.remove(retiring)
            self._cache_zero_retirement = None
        grant = self._known_grants[device]
        used = self.policy.shared_ledger.record_device_sample(grant["memory_group_id"], observe=lambda:
            self._observation(device, self._host_status[device], grant, grant, retirement=True))
        if not grant["shared_with_ram"]: return
        current = self._cache_bytes(device)
        if used > current:
            # Adopt an existing process allocator pool before permitting new
            # GPU activity; this is not a second physical RAM allowance.
            entry = {"device": device, "lease": None, "size": used - current}
            entry["lease"] = self.policy.reserve_ram(entry["size"], "Ultra existing unified allocator pool custody")
            # Own the same pending RAM lease before publishing a list item.
            # Retry only publication; a later sample must not charge it again.
            self._cache_growth = entry
            self._cache_ram.append(entry)
            self._cache_growth = None
            return
        release = current - used
        for entry in tuple(reversed(self._cache_ram)):
            if entry["device"] != device or not release: continue
            previous = entry["size"]
            reduction = min(previous, release)
            target = previous - reduction
            attempt = (entry, previous, target)
            try:
                entry["lease"].shrink_pending(target)
            except BaseException:
                self._cache_uncertain_shrink = attempt
                raise
            entry["size"] = target; release -= reduction
            if target == 0:
                try:
                    entry["lease"].release()
                except BaseException:
                    # The cache still owns this entry; a zero-byte row is
                    # not proof that the release acknowledgement arrived.
                    self._cache_zero_retirement = entry
                    raise
                self._cache_ram.remove(entry)

    def _reclaim_packed_tiles(self, device=None):
        """Drop only unborrowed derived bytes before original admission retries.

        This never calls an owner/model/extension callback or takes an owner
        lock. Existing native weak proofs keep every still-live storage charged.
        The ordinary allocator observation reconciles actual released RAM.
        """
        module = sys.modules.get(__package__ + ".ultra_packed_tile_cache")
        if module is None: return False
        with self._lock:
            if self._closed or self._factory_thread is not None or self._reclaiming_packed_tiles: return False
            self._reclaiming_packed_tiles = True
            try:
                changed = False
                for cache in tuple(self._packed_tile_caches):
                    if type(cache) is module._PackedTiles and cache.allocator is self:
                        changed = module._PackedTiles.evict_unused_locked(cache, device) or changed
                pending = {target for target in self._packed_tile_retirement_pending if device is None or target == device}
                changed = bool(pending) or changed
                if not changed: return False
                for target in tuple(self._known_grants):
                    # Only devices with actual tile retirement to reconcile
                    # need a driver flush. Keep other admitted routes warm.
                    if target not in pending: continue
                    if target == "mps":
                        self.manager.torch.mps.synchronize(); self.manager.torch.mps.empty_cache()
                    elif target.startswith("cuda:"):
                        self.manager.torch.cuda.synchronize(target)
                        with self.manager.torch.cuda.device(target): self.manager.torch.cuda.empty_cache()
                    else:
                        synchronize_optional_device(self.manager.torch, target)
                    self._reap(len(self._queue))
                    self._refresh_cache(target)
                    self._packed_tile_retirement_pending.discard(target)
                return True
            finally: self._reclaiming_packed_tiles = False

    def _reserve(self, size, device, purpose, *, batch=False, byte_storage=False, read_only_envelope=False):
        try:
            return self._reserve_once(size, device, purpose, batch=batch, byte_storage=byte_storage,
                read_only_envelope=read_only_envelope)
        except NeuralStateResourcePause as error:
            # No factory/kernel has run, and _reserve_once has unwound its
            # tentative leases. Retry once only after actual optional custody
            # retired; original errors and cleanup failures are not suppressed.
            if getattr(error, "device_reservation_retirement_owner", None) is self:
                raise  # This already-issued lease is on the original queue.
            if not self._reclaim_packed_tiles(device): raise
            return self._reserve_once(size, device, purpose, batch=batch, byte_storage=byte_storage,
                read_only_envelope=read_only_envelope)

    def _reserve_once(self, size, device, purpose, *, batch=False, byte_storage=False, read_only_envelope=False):
        if type(size) is not int or not 0 <= size <= _MAX or type(purpose) is not str or not purpose or len(purpose) > 512:
            raise ValueError("Ultra device allocation needs a bounded exact byte request and purpose")
        if read_only_envelope and (not self._byte_storage_only or not byte_storage or size != 0
                or not optional_storage_execution(device)):
            raise ValueError("read-only envelope requires an optional zero-output byte owner")
        self._reap(32)
        ledger = self.policy.shared_ledger
        ram, ram_size, receipt = None, 0, None
        try:
            grant = ledger.device_grant(self.policy.shared_resource_owner_id, device)
            previous_grant = self._known_grants.get(device)
            if previous_grant is not None and previous_grant != grant:
                self._reclaim_packed_tiles(device)
            key = (str(ledger.path), ledger.pid, ledger.session, self.policy.shared_resource_owner_id, device)
            with _RUNTIME_LOCK:
                prior = _RUNTIME_CUSTODY.pop(key, None)
                if prior is not None: self._cache_ram.extend(prior.take())
            host_status = self.policy.status(fresh_memory_sample=True)
            self._known_grants[device], self._host_status[device] = grant, host_status
            self._refresh_cache(device)
            host_status = self.policy.status(fresh_memory_sample=True)
            self._host_status[device] = host_status
            observed = self._observation(device, host_status, grant, grant)
            projected_host = self.policy._project_device_ram_demand(device, size, host_status,
                shared_with_ram=observed.get("sharedWithRam"))
            if projected_host is not host_status:
                host_status = projected_host
                self._host_status[device] = host_status
                observed = self._observation(device, host_status, grant, grant)
            from .developmental_growth_allocation import require_developmental_device_allocation
            observed = require_developmental_device_allocation(self.policy, observed, size, purpose, host_status,
                owner_resources=self, expected_grant=grant)
            growth = max(0, min(grant["ceiling"] - observed["allocatedBytes"], observed["remainingBytes"]))
            if grant["shared_with_ram"]:
                growth = min(growth, host_status["ownerRamHeadroomBytes"], host_status["globalRamHeadroomBytes"],
                    host_status["availableSafeRamBytes"])
                if growth:
                    ram, ram_size = self.policy.reserve_ram(growth, purpose + " unified allocator growth envelope"), growth
            # A storage holder (and the batch's weak-reference list) can fail
            # to allocate. Prepare it while only the unwindable RAM promise exists.
            lease = (_DeviceBatchLease if batch else _DeviceLease)(self, None, ram, ram_size, size, device)
            lease.read_envelope_held = read_only_envelope
            retire_observer = lambda: self._observation(device, host_status, grant, grant, retirement=True)
            receipt = _DeviceReservationReceipt()
            native = ledger.reserve_device_allocation(self.policy.shared_resource_owner_id, device, size,
                observe=lambda current: self._observation(device, host_status, grant, current),
                apply_limit=lambda current, maximum: self._apply_limit(device, host_status, current, maximum),
                maximum_growth_bytes=growth, _receipt=receipt, **({"byte_storage": True} if byte_storage else {}),
                **({"read_only_envelope": True} if read_only_envelope else {}))
            native.observer = retire_observer
            lease.native = native
        except BaseException as error:
            if receipt is not None and receipt.issued is not None:
                # The transaction completed but no factory/read scope got
                # the lease. Keep its exact observer and retire device before RAM.
                issued = receipt.issued
                lease.native = issued
                issued.observer = retire_observer
                lease.read_envelope_held = False
                self._leases[issued.token] = lease
                self._queue.appendleft(issued.token)
                # Keep retry custody separate from an owned object that an
                # outer failure handler could close. This allocator is shared.
                error.device_reservation_retirement_owner = self
                raise
            if ram is not None:
                try: ram.release()
                except BaseException as cleanup:
                    self._retired_ram.append(ram)
                    raise UltraDeviceCustodyError(self, len(self._retired_ram), operation_error=error) from cleanup
            if isinstance(error, (SharedQuotaPause, DeviceResourceAdmissionError)):
                raise NeuralStateResourcePause(purpose + ": " + str(error), {**error.status, "recoverable": True}) from error
            raise
        self._leases[native.token] = lease; self._queue.append(native.token)
        return lease

    def _allocate(self, size, device, purpose, factory, *, byte_storage=False, packed_transfer=False):
        if self._byte_storage_only and not byte_storage:
            raise ValueError("optional storage owner cannot dispatch native neural allocations")
        device = self.canonical(device)
        if not byte_storage and optional_storage_execution(device): self.native_target(device)
        with self._lock:
            self._begin()
            lease, value = None, None
            try:
                lease = self._reserve(size, device, purpose, byte_storage=byte_storage)
                self._factory_thread = threading.get_ident()
                try: value = factory(device)
                finally: self._factory_thread = None
                result = lease.bind(value)
                if packed_transfer:
                    lease.counted_packed = True
                    self._execution_counters["corePageIns"] += 1
                return result
            except BaseException as error:
                # If allocation succeeded but binding/acknowledgement failed,
                # capture its real storage lifetime before discarding the local
                # value. The owner remains reachable through this typed error.
                if lease is not None and value is not None and not lease.bound:
                    # Even a mismatched/failed binding may have allocated real
                    # storage. Its native weak proof retains the full promise;
                    # never release merely because validation raised.
                    if type(value) is torch.Tensor and lease.weak is None:
                        lease.weak = value.untyped_storage()._weak_ref()
                if lease is not None and (lease.bound or lease.weak is not None):
                    raise UltraDeviceCustodyError(self, len(self._leases), operation_error=error) from error
                if lease is not None:
                    try: lease.release()
                    except BaseException as cleanup:
                        raise UltraDeviceCustodyError(self, len(self._leases), operation_error=error) from cleanup
                    self._leases.pop(lease.native.token, None)
                raise
            finally: self._busy = False

    def in_owned_factory(self):
        """Exact thread-local trusted op window, NEVER a resource callback."""
        return self._busy and self._factory_thread == threading.get_ident()

    @contextmanager
    def external_activity_transition(self):
        """Serialize a metadata-only mode transition with actual commands.

        A peer thread waits for the real operation's lock. A callback on the
        operation's own thread acquires the RLock recursively and is refused;
        it cannot mistake another lane's `_busy` for its own authority.
        """
        with self._lock:
            if self._closed or self._busy:
                raise RuntimeError("Ultra mode transition cannot reenter its native allocation/resource callback")
            yield

    def record_transfer(self, byte_count, *, kind):
        if type(byte_count) is not int or byte_count < 0 or kind not in ("packed", "activation"):
            raise ValueError("Ultra transfer counters require exact completed byte inventory")
        with self._lock:
            self._execution_counters["coreTransferBytes" if kind == "packed" else "activationTransferBytes"] += byte_count

    def execution_counters(self):
        with self._lock:
            if self._closed: raise RuntimeError("Ultra device counters outlived their actual allocator")
            return dict(self._execution_counters)

    def owns_storage(self, value):
        """Views inherit their actual native storage lease; no new allowance."""
        if type(value) is not torch.Tensor: return False
        backend = value.device.type
        if backend not in {"mps", "cuda"} | OPTIONAL_STORAGE_BACKENDS: return False
        identity = value.untyped_storage()._cdata
        with self._lock:
            if (_STORAGE_HINTS_SUPPORTED and _storage_count(self._leases) >= 64
                    and type(self) is UltraDeviceResources and backend == "mps"
                    and sys.gettrace is _STORAGE_TRACE and sys.getprofile is _STORAGE_PROFILE
                    and _storage_trace() is None and _storage_profile() is None
                    and getattr(sys, "monitoring", None) is None):
                # A hint remembers only which live lease to check first. It
                # retains neither a tensor nor a lease and cannot authorize a
                # recycled address, a retired token, or a mismatched storage.
                hints = self._storage_hints
                lease = self._leases.get(hints.get(identity))
                if lease is not None and not lease.closed and (identity in lease.weaks if type(lease) is _DeviceBatchLease else identity == lease.weak):
                    return True
                for token, lease in self._leases.items():
                    if not lease.closed and (identity in lease.weaks if type(lease) is _DeviceBatchLease else identity == lease.weak):
                        if len(hints) >= 64: hints.clear()
                        try: hints[identity] = token
                        except MemoryError: pass  # The exact proof already succeeded.
                        return True
                return False
            return any(not lease.closed and (identity in lease.weaks if type(lease) is _DeviceBatchLease else identity == lease.weak)
                for lease in self._leases.values())

    def storage_frozen(self, value):
        if type(value) is not torch.Tensor or value.device.type not in {"mps", "cuda"} | OPTIONAL_STORAGE_BACKENDS: return False
        with self._lock: return bool(self._read_fences.get(value.untyped_storage()._cdata))

    @contextmanager
    def read_fence(self, values):
        """Callback-free source setup; pin views and forbid ordinary writes.

        This is cooperative Torch/source ownership, not protection against an
        external process or arbitrary native code writing device addresses.
        """
        if type(values) not in (tuple, list) or len(values) > 4096:
            raise ValueError("Ultra device read fence requires a bounded exact Tensor family")
        pins, identities = [], set()
        with self._lock:
            if self._closed: raise RuntimeError("Ultra device read owner is closed")
            for value in values:
                if not self.owns_storage(value): raise ValueError("Ultra source fence cannot adopt foreign/unowned storage")
                identity = value.untyped_storage()._cdata
                if identity in identities: continue
                # detach is a pure metadata view, no command or allocation.
                # No resource callback runs before ALL family fences exist.
                with torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
                    pins.append(value.detach())
                identities.add(identity)
            for identity in identities: self._read_fences[identity] = self._read_fences.get(identity, 0) + 1
        try: yield tuple(pins)
        finally:
            with self._lock:
                for identity in identities:
                    count = self._read_fences[identity] - 1
                    if count: self._read_fences[identity] = count
                    else: del self._read_fences[identity]

    def _allocate_outputs(self, sizes, device, purpose, factory):
        """Trusted single-op fresh outputs, atomic TOTAL admission before call.

        `factory` returns only a flat tuple of new, independently allocated
        Tensor storages in the exact declared order. Aliases belong to their
        prior leases and must not appear in this tuple. A refused result can
        instead report its actual fresh storages before raising. No callable is saved.
        """
        if type(sizes) is not tuple or not sizes or len(sizes) > 4096 or any(type(size) is not int or not 0 <= size <= _MAX for size in sizes):
            raise ValueError("Ultra device output batch requires bounded exact storage sizes")
        total = sum(sizes)
        if total > _MAX or not callable(factory): raise ValueError("Ultra device output batch exceeds its exact bound")
        if self._byte_storage_only:
            raise ValueError("optional storage owner cannot dispatch native neural output batches")
        device = self.canonical(device)
        if optional_storage_execution(device): self.native_target(device)
        with self._lock:
            self._begin()
            lease, values = None, None
            try:
                lease = self._reserve(total, device, purpose, batch=True)
                self._factory_thread = threading.get_ident()
                try: values = factory(device)
                finally: self._factory_thread = None
                if type(values) is _RefusedDeviceOutputs:
                    values, refusal = values.values, values.error
                    raise refusal
                return lease.bind_outputs(values, sizes)
            except BaseException as error:
                if lease is not None:
                    lease.capture(values)
                    if lease.bound or lease.weaks:
                        raise UltraDeviceCustodyError(self, len(self._leases), operation_error=error) from error
                    try: lease.release()
                    except BaseException as cleanup:
                        raise UltraDeviceCustodyError(self, len(self._leases), operation_error=error) from cleanup
                    self._leases.pop(lease.native.token, None)
                raise
            finally:
                self._factory_thread = None
                self._busy = False

    def command_window(self, device, *, purpose):
        if self._byte_storage_only:
            raise ValueError("optional storage owner cannot dispatch native command windows")
        if optional_storage_execution(str(device)): self.native_target(device)
        return _DeviceCommandWindow(self, device, purpose)

    def current_command_window(self):
        window = _COMMAND_WINDOW.get()
        if window is None: return None
        if (window.owner is not self or not window.active or window.thread != threading.get_ident()):
            raise RuntimeError("a device read/CAS window cannot cross native allocation owners")
        return window

    def empty(self, shape, *, dtype, device, purpose, zero=False):
        shape = tuple(shape)
        if not shape or any(type(value) is not int or value < 0 for value in shape) or type(zero) is not bool:
            raise ValueError("Ultra device Tensor requires exact nonnegative dimensions")
        if dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int8, torch.uint8, torch.int32, torch.int64, torch.bool}:
            raise ValueError("Ultra device Tensor dtype is not mapped")
        widths = {torch.float16: 2, torch.bfloat16: 2, torch.float32: 4, torch.float64: 8,
            torch.int8: 1, torch.uint8: 1, torch.int32: 4, torch.int64: 8, torch.bool: 1}
        size = math.prod(shape) * widths[dtype]
        return self._allocate(size, device, purpose,
            lambda target: (torch.zeros if zero else torch.empty)(shape, dtype=dtype, device=target))

    def from_cpu(self, value, *, device, purpose, transfer_kind="activation"):
        if type(value) is not torch.Tensor or value.device.type != "cpu" or not value.is_contiguous() or value.requires_grad:
            raise ValueError("Ultra device transfer needs an admitted contiguous CPU activity/packed-byte source")
        size = value.numel() * value.element_size()
        if transfer_kind not in ("packed", "activation"): raise ValueError("Ultra upload needs its exact transfer category")
        result = self._allocate(size, device, purpose, lambda target: value.to(device=target, copy=True),
            packed_transfer=transfer_kind == "packed")
        self.record_transfer(size, kind=transfer_kind)
        return result

    def from_cpu_storage(self, value, *, device, purpose):
        """Exact bounded byte/activity copy, not a native math dispatch."""
        if (not optional_storage_execution(str(device)) or type(value) is not torch.Tensor
                or value.device.type != "cpu" or not value.is_contiguous() or value.requires_grad):
            raise ValueError("optional tensor storage requires an exact contiguous CPU source")
        size = value.numel() * value.element_size()
        return self._allocate(size, device, purpose, lambda target: value.to(device=target, copy=True), byte_storage=True)

    def retry_cleanup(self):
        with self._lock:
            if self._closed: return
            self._begin()
            try:
                self._reap(len(self._queue))
                for device in self._known_grants: self._refresh_cache(device)
            except BaseException as error:
                pending = (len(self._leases) + len(self._retired_ram) + int(self._cache_growth is not None)
                    + int(self._cache_zero_retirement is not None) + int(self._cache_uncertain_shrink is not None))
                raise UltraDeviceCustodyError(self, pending, operation_error=error) from error
            finally: self._busy = False

    def _context_capacity(self, device, needed, *, reclaim, cancelled=None):
        """Observe the SAME main grant; never reserve or promise a Tensor."""
        device = self.canonical(device)
        if optional_storage_execution(device) and not self._byte_storage_only: self.native_target(device)
        if type(needed) is not int or not 0 <= needed <= _MAX:
            raise ValueError("Ultra context preflight needs a nonnegative safe byte count")
        with self._lock:
            self._begin()
            try:
                if cancelled is not None and cancelled(): raise InterruptedError("Ultra device context reclaim was cancelled")
                if reclaim: self._reclaim_packed_tiles(device)
                self._reap(len(self._queue))
                grant = self.policy.shared_ledger.device_grant(self.policy.shared_resource_owner_id, device)
                host = self.policy.status(fresh_memory_sample=True)
                self._known_grants[device], self._host_status[device] = grant, host
                if reclaim:
                    if device == "mps":
                        self.manager.torch.mps.synchronize(); self.manager.torch.mps.empty_cache()
                    elif device.startswith("cuda:"):
                        self.manager.torch.cuda.synchronize(device)
                        with self.manager.torch.cuda.device(device): self.manager.torch.cuda.empty_cache()
                    else:
                        synchronize_optional_device(self.manager.torch, device)
                self._refresh_cache(device)
                host = self.policy.status(fresh_memory_sample=True)
                self._host_status[device] = host
                observed = self._observation(device, host, grant, grant)
                reusable = observed["reusableAllocatorBytes"]
                room = max(0, min(grant["ceiling"] - observed["allocatedBytes"], observed["remainingBytes"]))
                if grant["shared_with_ram"]:
                    shared_room = tuple(host.get(key) for key in
                        ("ownerRamHeadroomBytes", "globalRamHeadroomBytes", "availableSafeRamBytes"))
                    if any(type(value) is not int or value < 0 for value in shared_room):
                        raise NeuralStateResourcePause("Ultra context has no verified original shared-RAM headroom",
                            {"paused": True, "executionDevice": device, "capacityPreflightOnly": True, "allocationAdmitted": False})
                    room = min(room, *shared_room)
                result = {"requestedBytes": needed, "executionDevice": device, "observedRoomBytes": room,
                    "reusableAllocatorBytes": reusable, "actualSharedAllocator": True,
                    "capacityPreflightOnly": True, "allocationAdmitted": False, "deviceFitVerified": False,
                    "deviceBudget": observed}
                if (observed.get("enabled") is not True or observed.get("capacityMeasured") is not True
                        or (observed.get("nativeComputeSupported") is not True
                            and not (self._byte_storage_only and observed.get("retainedStorageSupported") is True))
                        or needed > room + reusable):
                    raise NeuralStateResourcePause("Ultra context awaits its actual main-granted device/RAM budget", {"paused": True, **result})
                # Every later physical allocation still enters _reserve and
                # its atomic shared-ledger envelope. This read is no grant.
                return {"targetReached": True, **result}
            except (SharedQuotaPause, DeviceResourceAdmissionError) as error:
                raise NeuralStateResourcePause("Ultra context awaits its original selected device grant",
                    {**error.status, "recoverable": True}) from error
            finally: self._busy = False

    def require_context_capacity(self, device, needed):
        return self._context_capacity(device, needed, reclaim=False)

    def reclaim_for_context(self, device, needed, *, cancelled=None):
        return self._context_capacity(device, needed, reclaim=True, cancelled=cancelled)

    def status(self):
        with self._lock:
            growth = None if self._cache_growth is None else self._unlisted_cache_growth()
            return {"owner": self.policy.shared_resource_owner_id, "retainedStorageLifetimes": len(self._leases),
                "retainedLogicalBytes": sum(lease.size for lease in self._leases.values() if not lease.closed),
                "pendingRamRetirements": (len(self._retired_ram) + int(self._cache_growth is not None)
                    + int(self._cache_zero_retirement is not None) + int(self._cache_uncertain_shrink is not None)),
                "mainDeviceGrantsRequired": True,
                "retainedUnifiedAllocatorRamBytes": (sum(entry["size"] for entry in self._cache_ram)
                    + (0 if growth is None else growth["size"])),
                "processRuntimeTransfers": tuple(dict(item) for item in self._runtime_transfers),
                "unifiedMemoryUsesExistingRamLease": True, "osPhysicalReservation": False}

    def close(self):
        with self._lock:
            if self._closed: return
            self._reclaim_packed_tiles()
            self.retry_cleanup()
            if self._leases or self._retired_ram:
                raise UltraDeviceCustodyError(self, len(self._leases) + len(self._retired_ram))
            for device in self._known_grants:
                if device == "mps":
                    self.manager.torch.mps.synchronize(); self.manager.torch.mps.empty_cache()
                elif device.startswith("cuda:"):
                    self.manager.torch.cuda.synchronize(device)
                    with self.manager.torch.cuda.device(device): self.manager.torch.cuda.empty_cache()
                else:
                    synchronize_optional_device(self.manager.torch, device)
                self._refresh_cache(device)
            if self._cache_ram:
                # MPS can retain real runtime bytes after every Tensor is gone
                # and empty_cache completed. Logical unload must not pretend
                # those bytes vanished or retain the neural/policy graph.
                # Transfer only native ledger leases and backend identities.
                for device in self._known_grants:
                    records = [entry for entry in self._cache_ram if entry["device"] == device]
                    if not records: continue
                    grant = self._known_grants[device]
                    custodian = _ProcessRuntimeCustodian(self.policy.shared_ledger,
                        self.policy.shared_resource_owner_id, device, grant["memory_group_id"], records)
                    with _RUNTIME_LOCK:
                        prior = _RUNTIME_CUSTODY.get(custodian.key())
                        if prior is not None: custodian.records[:0] = prior.take()
                        _RUNTIME_CUSTODY[custodian.key()] = custodian
                    self._runtime_transfers.append(custodian.status())
                self._cache_ram.clear()
            self._closed = True


class OptionalTensorStorageResources(UltraDeviceResources):
    """Shared existing lease machinery, restricted to optional byte copies.

    This does not construct another brain or activate Ultra neural behavior
    in Standard. Native allocation/output/command entry points stay closed.
    """
    def __init__(self, policy):
        if not isinstance(policy, ResourcePolicy):
            raise ValueError("optional tensor storage requires its actual resource policy")
        self._initialize_storage_owner(policy)
        self._byte_storage_only = True
        self._optional_retiring = False


def optional_tensor_storage_owner(policy):
    """Keep exact byte-copy custody through replaced policies and live views."""
    manager = policy.device_resources
    with _OPTIONAL_STORAGE_LOCK:
        current = getattr(manager, "_optional_storage_owner", None)
        if current is not None and not current._closed and not current._optional_retiring:
            return current
        current = OptionalTensorStorageResources(policy)
        manager._optional_storage_owner = current
        _OPTIONAL_STORAGE_OWNERS.add(current)
        return current


def retire_optional_tensor_storage_owner(manager):
    with _OPTIONAL_STORAGE_LOCK:
        owner = getattr(manager, "_optional_storage_owner", None)
        if owner is not None:
            owner._optional_retiring = True
            manager._optional_storage_owner = None
    return retry_optional_tensor_storage_cleanup()


def retry_optional_tensor_storage_cleanup():
    """Metadata/actual allocator retirement only; no tensor or model creates.

    Live StorageImpl views and failed close ACKs keep their original owner
    strongly reachable. Ordinary periodic device status retries dead lifetimes.
    """
    with _OPTIONAL_STORAGE_LOCK:
        owners = tuple(_OPTIONAL_STORAGE_OWNERS)
    for owner in owners:
        if owner._busy:
            continue
        try:
            owner.retry_cleanup()
            if owner._optional_retiring:
                owner.close()
                with _OPTIONAL_STORAGE_LOCK:
                    _OPTIONAL_STORAGE_OWNERS.discard(owner)
        except (RuntimeError, ValueError, OSError):
            # Original lease/counter custody remains in this registry; a
            # failed retirement is not permission to credit those bytes free.
            continue
    with _OPTIONAL_STORAGE_LOCK:
        return len(_OPTIONAL_STORAGE_OWNERS)


__all__ = ["UltraDeviceResources", "UltraDeviceCustodyError", "OptionalTensorStorageResources"]


# Native definition-boundary code metadata only; no owner, grant or Torch probe.
from .exact_prefix_reuse import _register_canonical_pure as _register_direct_activity_resource
_DIRECT_ACTIVITY_RESOURCE_METHODS = ("_adopt_ram","_allocate","_apply_limit","_begin","_cache_bytes","_observation","_reap","_reclaim_packed_tiles","_reconcile_cache_growth","_reconcile_cache_shrink","_refresh_cache","_reserve","_reserve_once","_unlisted_cache_growth","canonical","empty","from_cpu","native_target","owns_storage","read_fence")
_register_direct_activity_resource(UltraDeviceResources, fields=_DIRECT_ACTIVITY_RESOURCE_METHODS)

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_DIRECT_ACTIVITY_NATIVE_OBSERVER_CODE = next(code for code in UltraDeviceResources._reserve_once.__code__.co_consts
    if type(code) is type(UltraDeviceResources._reserve_once.__code__) and code.co_name == "<lambda>" and code.co_argcount == 0)
_register_direct_native_helpers(globals())


