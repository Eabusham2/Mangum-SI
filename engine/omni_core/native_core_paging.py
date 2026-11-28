"""RAM-first mutable residency for the *native packed model*, not replay.

Cold bytes live in private session-owned writable maps. Immutable checkpoint
blobs are never mapped writable. Accelerator working copies have one active
mutable owner and write back before eviction. No FP32 weight master exists.
CPU mmap reclamation is an OS hint, not a promised hard RSS/attention bound.
"""

from __future__ import annotations

import contextvars
import copy
import functools
import gc
import inspect
import math
import mmap
import os
import stat
import sys
import threading
import tempfile
import time
import uuid
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import torch

from .acceleration import acceleration_enabled
from .bounded_tensor_io import (TRANSFER_BYTES, BoundedTensorFile, atomic_save_tensors_bounded,
    _OwnedTensorPublication, _begin_owned_tensor_publication)
from .packed_collective_hooks import packed_row_owner
from .regional_execution import canonical_device, regional_group_admission, transient_regional_limits
from .native_projection_construction import construct_native_projection
from .trusted_backend_extensions import ordinary_native_observers_qualified


_CONSTRUCTION = contextvars.ContextVar("omni_native_core_construction", default=None)
_ALLOCATION_CENSUS = contextvars.ContextVar("omni_native_core_allocation_census", default=None)
_ACTIVITY_OBSERVATION = contextvars.ContextVar("omni_native_activity_observation", default=True)
_ROUTER_TRANSMISSION_OBSERVATION = contextvars.ContextVar("omni_router_transmission_observation", default=True)
_MAPPED_PAGERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_TENSOR = torch.Tensor
_TENSOR_NBYTES = getattr(_TENSOR, "nbytes", None)
_TENSOR_CENSUS = tuple((name, getattr(_TENSOR, name)) for name in ("numel", "element_size", "_version"))
_TORCH_MODE_QUERIES = tuple((module, name, getattr(module, name, None)) for module, name in (
    (torch._C, "_len_torch_dispatch_stack"), (torch._C, "_len_torch_function_stack"),
    (torch._C, "_are_functorch_transforms_active"), (torch._ops, "_len_torch_dispatch_stack_pre_dispatch"),
    (torch.autograd, "_profiler_enabled")))
_PROFILE, _TRACE = sys.getprofile, sys.gettrace
_MODULE_GETATTR = torch.nn.Module.__getattr__
_MODULE_GETATTR_CODE = _MODULE_GETATTR.__code__
_GETSET_DESCRIPTOR = type(torch.nn.Module.__dict__["__dict__"])
_MMAP, _PATH_TYPE = mmap.mmap, type(Path())
_OS_STAT, _PATH_STAT = os.stat, _PATH_TYPE.stat


def _quiet_native_census():
    # Preserve observer dispatch and tensor size callbacks, including factory
    # and pre-dispatch modes. Use the literal path on PEP 669 runtimes until
    # the complete local monitoring closure of this sweep is qualified.
    return (sys.getprofile is _PROFILE and sys.gettrace is _TRACE
        and _PROFILE() is None and _TRACE() is None and getattr(sys, "monitoring", None) is None
        and not gc.callbacks and ordinary_native_observers_qualified() and torch.Tensor is _TENSOR
        and all(getattr(_TENSOR, name) is original for name, original in _TENSOR_CENSUS)
        and all(query is not None and getattr(module, name, None) is query and not query()
                for module, name, query in _TORCH_MODE_QUERIES))


def _stock_pager_methods(pager, definitions):
    return type(pager) is NativeCorePager and all(name not in pager.__dict__
        and NativeCorePager.__dict__.get(name) is entry and method.__code__ is code
        for name, entry, method, code in definitions)


def _sparse_promises_unused(pager):
    # Only the legacy disk-reserve callback reads these advisory stat totals.
    # Custom placements can fall back and install/read that callback, so
    # keep the original *pre-placement* sample for any policy.
    return (pager.reserve_disk is None and pager.shared_resource_policy is None
        and type(pager.directory) is _PATH_TYPE and type(pager._owners) is weakref.WeakKeyDictionary
        and os.stat is _OS_STAT and _PATH_TYPE.stat is _PATH_STAT
        and _stock_pager_methods(pager, _SPARSE_CENSUS_METHODS) and _quiet_native_census()
        and pager.reserve_disk is None and pager.shared_resource_policy is None)


@contextmanager
def suppress_native_activity_observation():
    """A private arithmetic comparison is not visible brain-map activity."""
    token = _ACTIVITY_OBSERVATION.set(False)
    try:
        yield
    finally:
        _ACTIVITY_OBSERVATION.reset(token)


@contextmanager
def suppress_router_transmission_observation():
    """Only this calibration lane (including joined workers) is invisible."""
    token = _ROUTER_TRANSMISSION_OBSERVATION.set(False)
    try: yield
    finally: _ROUTER_TRANSMISSION_OBSERVATION.reset(token)


def router_transmission_observation_enabled():
    return _ROUTER_TRANSMISSION_OBSERVATION.get()


def shared_native_residency_budget(readings, *, baseline_bytes: int, current_core_heap_bytes: int = 0):
    """Partition one measured RAM envelope; never change neural dimensions."""
    selected = max(0, int(readings.get("systemRamBudgetBytes") or 0))
    resident = readings.get("admissionResidentMemoryBytes", readings.get("processMemoryBytes"))
    worker = readings.get("processMemoryBytes")
    other_managed = max(0, int(resident) - int(worker)) if resident is not None and worker is not None else 0
    baseline = min(selected, max(0, int(baseline_bytes)) + other_managed)
    residual = max(0, selected - baseline)
    core = residual * 55 // 100
    activity = residual * 30 // 100
    training = residual - core - activity
    live = int(readings.get("availableSafeRamBytes") or 0)
    if readings.get("availableMemoryBytes") is not None:
        live = int(readings["availableMemoryBytes"]) - int(readings.get("ramReserveBytes") or 0)
    if resident is not None:
        live = min(live, selected - int(resident))
    if readings.get("separateOwnerMemoryAccounting"):
        global_room, owner_room = readings.get("globalRamHeadroomBytes"), readings.get("ownerRamHeadroomBytes")
        if (readings.get("globalMemoryAccountingVerified") is not True
                or type(global_room) is not int or type(owner_room) is not int):
            live = 0
        else:
            live = min(live, max(0, global_room), max(0, owner_room))
    if readings.get("ramAdmissionVerified") is False:
        live = 0
    return {
        "selectedEnvelopeBytes": selected,
        "measuredBaselineBytes": baseline,
        "otherManagedProcessResidentBytes": other_managed,
        "residualEnvelopeBytes": residual,
        "corePartitionBytes": core,
        "workingActivityPartitionBytes": activity,
        "trainingTransferPartitionBytes": training,
        "liveCoreHotBytes": max(0, min(core, live + max(0, int(current_core_heap_bytes)))),
        "memoryPressure": bool(readings.get("memoryPressure")),
        "capacityPersistsAcrossPressure": True,
    }


@dataclass
class _Map:
    path: Path
    mapping: mmap.mmap
    byte_count: int
    dirty: bool = False


def _native_file_identity(info):
    birth = getattr(info, "st_birthtime_ns", None)
    if birth is None and hasattr(info, "st_birthtime"):
        birth = int(info.st_birthtime * 1e9)
    return info.st_dev, info.st_ino, birth


def _native_no_link(info, *, directory=False):
    return (not stat.S_ISLNK(info.st_mode)
        and not int(getattr(info, "st_file_attributes", 0)) & 0x400
        and (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1))


def _native_open_file_proof(path, *, parent=None):
    """Read-only no-link validation; NT proofs must share rename/deletion."""
    if os.name == "nt":
        import msvcrt
        from .root_metadata_publication import _nt_open, _nt_close
        api, handle = _nt_open(path, directory=False)
        try: return msvcrt.open_osfhandle(int(handle), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        except BaseException:
            _nt_close(api, handle)
            raise
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    return os.open(path.name, flags, dir_fd=parent) if parent is not None else os.open(path, flags)


@contextmanager
def _native_parent(path):
    """Anchor this specific parent without banning legitimate ancestor aliases."""
    before = path.parent.lstat()
    if not _native_no_link(before, directory=True):
        raise ValueError("native spill parent is not a real directory")
    descriptor = None
    try:
        if os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd and os.unlink in os.supports_dir_fd:
            descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
            if _native_file_identity(os.fstat(descriptor)) != _native_file_identity(before):
                raise ValueError("native spill parent changed during open")
        yield descriptor, _native_file_identity(before)
    finally:
        if descriptor is not None: os.close(descriptor)


@dataclass
class _NativeFileReceipt:
    """Private create-FD receipt; serialized paths cannot issue one."""
    path: Path
    identity: Optional[tuple] = None
    parent_identity: Optional[tuple] = None
    size: Optional[int] = None
    unlinked: bool = False
    mapping_closed: bool = False
    backing_acknowledged: bool = False
    unopened_lease_only: bool = False

    def capture(self, descriptor):
        info = os.fstat(descriptor)
        if not _native_no_link(info):
            raise ValueError("created native spill is not a single-link regular file")
        self.identity, self.size = _native_file_identity(info), info.st_size
        with _native_parent(self.path) as (parent, identity):
            self.parent_identity = identity
            current = os.stat(self.path.name, dir_fd=parent, follow_symlinks=False) if parent is not None else self.path.lstat()
            if not self.matches(current):
                raise ValueError("created native spill path no longer names its original file")

    def matches(self, info):
        return (self.identity is not None and _native_no_link(info)
            and _native_file_identity(info) == self.identity and info.st_size == self.size)

    def resized(self, descriptor, expected):
        info = os.fstat(descriptor)
        if not _native_no_link(info) or _native_file_identity(info) != self.identity or info.st_size != expected:
            raise ValueError("native spill allocation changed its created file")
        self.size = expected

    def current(self):
        try:
            with _native_parent(self.path) as (parent, identity):
                if identity != self.parent_identity or self.unlinked: return False
                current = os.stat(self.path.name, dir_fd=parent, follow_symlinks=False) if parent is not None else self.path.lstat()
                return self.matches(current)
        except InterruptedError: raise
        except (OSError, ValueError): return False

    def unlink(self):
        if self.identity is None or self.parent_identity is None: return False
        if self.unlinked:
            # A retry only releases the original quota; it can never delete a
            # new file subsequently installed at this already-unlinked name.
            try: self.path.lstat()
            except FileNotFoundError: return True
            except OSError: return False
            return False
        try:
            with _native_parent(self.path) as (parent, identity):
                if identity != self.parent_identity: return False
                try:
                    current = os.stat(self.path.name, dir_fd=parent, follow_symlinks=False) if parent is not None else self.path.lstat()
                except FileNotFoundError:
                    # Absence is not evidence that our inode was unlinked:
                    # it may have been renamed outside its original namespace.
                    return False
                if self.unlinked or not self.matches(current): return False
                descriptor = _native_open_file_proof(self.path, parent=parent)
                observed_unlink = False
                try:
                    observed = os.stat(self.path.name, dir_fd=parent, follow_symlinks=False) if parent is not None else self.path.lstat()
                    if not self.matches(os.fstat(descriptor)) or not self.matches(observed): return False
                    if parent is None and _native_file_identity(self.path.parent.lstat()) != identity: return False
                    try:
                        if parent is not None: os.unlink(self.path.name, dir_fd=parent)
                        else: self.path.unlink()
                    except BaseException as error:
                        # An interrupted return can follow a completed unlink.
                        # An absent name is insufficient: only the original
                        # held inode can distinguish that from a rename.
                        try:
                            original = os.fstat(descriptor)
                            observed_unlink = (_native_file_identity(original) == self.identity
                                and original.st_nlink == 0)
                        except BaseException as observation:
                            try: error.cleanup_error = observation
                            except BaseException: pass
                        raise
                    self.unlinked = True
                    return True
                finally:
                    os.close(descriptor)
                    # This newly observed path grants no retirement if the
                    # proof descriptor itself did not acknowledge closure.
                    if observed_unlink: self.unlinked = True
        except InterruptedError: raise
        except (OSError, ValueError): return False


def _keep_native_spill_stop(error, cleanup, owner):
    if not isinstance(error, InterruptedError):
        from .working_attention_paging import WorkingAttentionCancelled
        if not isinstance(error, WorkingAttentionCancelled): return False
    error.cleanup_error = cleanup
    error.cleanup_retirement_owner = owner
    return True


def _native_mapping_closed(receipt, quota):
    receipt.mapping_closed = True
    # Closing an mmap is not proof that an externally moved backing file no
    # longer exists. Keep its held ledger charge on an unknown/replaced path.
    if receipt.unlinked or receipt.current():
        quota.backing_closed()
        receipt.backing_acknowledged = True


@dataclass
class _Owner:
    cold: dict[str, torch.Tensor] = field(default_factory=dict)
    maps: dict[str, _Map] = field(default_factory=dict)
    versions: dict[str, int] = field(default_factory=dict)
    dirty_names: set[str] = field(default_factory=set)
    device: Optional[torch.device] = None
    pins: int = 0
    heat: int = 0
    name: str = "<unbound>"
    loaded: bool = False
    # Logical learned versions exclude disposable sort/cache buffers. Known
    # exact representation moves rebind these tokens without changing epoch.
    learned_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)
    scoped_learning_revision: int = 0
    scoped_learning_observers: int = 0
    # Strong, private receipts keep an explicitly borrowed CPU owner pinned
    # until its actual caller closes it; garbage collection is not an ACK.
    cpu_source_pins: set = field(default_factory=set)


_CPU_SOURCE_PIN_KEY = object()


def _cpu_source_bindings(module, owner):
    buffers = module.__dict__.get("_buffers")
    excluded = module.__dict__.get("_non_persistent_buffers_set")
    cached = module.__dict__.get("_native_cached_buffers", ())
    if (type(buffers) is not dict or type(excluded) is not set
            or type(cached) not in (tuple, list, set, frozenset)
            or any(type(name) is not str for name in buffers)):
        raise RuntimeError("CPU source pin lost its registered buffer dictionary")
    current = {name: value for name, value in buffers.items()
        if isinstance(value, torch.Tensor) and (name not in excluded or name in cached)}
    if set(current) != set(owner.cold):
        raise RuntimeError("CPU source pin lost its exact registered buffer closure")
    values, bindings = [], []
    for name in sorted(current):
        value = current[name]
        if (type(value) is not torch.Tensor or value is not owner.cold[name]
                or value.device.type != "cpu" or value.layout != torch.strided
                or not value.is_contiguous() or value.is_conj() or value.is_neg()):
            raise RuntimeError("CPU source pin requires the original contiguous CPU buffers")
        storage = value.untyped_storage()
        values.append((name, value))
        bindings.append((name, id(value), storage._cdata, storage.nbytes(), str(value.dtype),
            tuple(value.shape), tuple(value.stride()), value.storage_offset(), int(value._version)))
    return tuple(values), tuple(bindings)


class _NativeCpuSourcePin:
    """Residency receipt only, not raw-byte integrity or a neural grant.

    No method refreshes budgets, allocates tensors, invokes resource callbacks
    or changes residency. The caller must separately fence and authenticate
    the bytes before callback-producing admission or native computation.
    """
    def __init__(self, key, pager, module, owner, name, policy, buffers, bindings):
        if key is not _CPU_SOURCE_PIN_KEY:
            raise TypeError("CPU source pins require their actual pager issuer")
        self._pager, self._module, self._owner = pager, module, owner
        self._name, self._policy, self._buffers, self._bindings = name, policy, buffers, bindings
        self._thread, self._active, self._closed = threading.get_ident(), False, False

    @property
    def buffers(self):
        self.require()
        return self._buffers

    @property
    def owner_name(self):
        self.require()
        return self._name

    def _registered(self):
        if (not self._active or self._closed or threading.get_ident() != self._thread
                or self._pager._closed or self._pager._owners.get(self._module) is not self._owner
                or self not in self._owner.cpu_source_pins or self._owner.pins < 1
                or self._pager.shared_resource_policy is not self._policy):
            raise RuntimeError("CPU source pin lost its original registered residency receipt")

    def require(self):
        with self._pager._lock:
            self._registered()
            if (not self._owner.loaded or self._owner.device is not None or self._owner.name != self._name
                    or self._module.__dict__.get("_native_core_pager") is not self._pager
                    or _cpu_source_bindings(self._module, self._owner)[1] != self._bindings):
                raise RuntimeError("CPU source pin changed its original loaded owner/buffers")
        return self

    def close(self):
        if self._closed: return
        try:
            with self._pager._lock:
                self._registered()
                # Cleanup retires only THIS receipt, even if the bytes have
                # drifted. It never qualifies the source or unpins a peer.
                remaining = self._owner.pins - 1
                self._owner.cpu_source_pins.remove(self)
                self._owner.pins = remaining
                self._active, self._closed = False, True
        except BaseException as error:
            error.retirement_owner = self
            raise

    def __enter__(self): return self.require()

    def __exit__(self, *_error): self.close()


def current_native_core_pager() -> Optional["NativeCorePager"]:
    value = _CONSTRUCTION.get()
    return None if value is None else value[0]


def release_native_tensor_chunk(value: torch.Tensor, start: int, count: int) -> None:
    """Release mapped pages after streaming I/O, including detached state views."""
    if value.device.type != "cpu":
        return
    pointer = value.untyped_storage().data_ptr()
    pager = _MAPPED_PAGERS.get(pointer)
    if pager is not None:
        pager.release_chunk(value, start, count)


def paged_projection_call(method):
    """Admit the packed owner for any tensor-driven projection entry point."""
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        activity = next((value for value in args if isinstance(value, torch.Tensor)), None)
        if activity is None:
            activity = next((value for value in kwargs.values() if isinstance(value, torch.Tensor)), None)
        device = activity.device if activity is not None else self._native_compute_device
        with self._packed_residency_scope(device), packed_row_owner(self):
            result = method(self, *args, **kwargs)
            pager = getattr(self, "_native_core_pager", None)
            if method.__name__ == "forward" and pager is not None:
                # Retain the original call even with no viewport. Python
                # observers can attach effects at this exact entry point;
                # proving their absence costs more than the tiny old elision.
                pager.observe_output(self, activity, result)
            return result
    return wrapped


class NativePackedModuleMixin:
    """Projection allocation/movement hooks, inert outside native construction."""

    def __new__(cls, *arguments, **keywords):
        if getattr(cls, "ternary_eligible", False):
            replacement = construct_native_projection(cls, arguments, keywords)
            if replacement is not NotImplemented:
                return replacement
        return super().__new__(cls)

    def _init_native_paging(self) -> None:
        context = _CONSTRUCTION.get()
        self._native_core_pager = None if context is None else context[0]
        self._native_loading_checkpoint = bool(context is not None and context[1])
        self._native_compute_device = torch.device("cpu")

    def _native_buffer(self, name: str, shape: tuple[int, ...], *, fill: Optional[int] = None) -> torch.Tensor:
        pager = self._native_core_pager
        if pager is None:
            value = torch.empty(shape, dtype=torch.uint8)
            if fill is not None:
                value.fill_(fill)
            return value
        return pager.allocate(self, name, shape, fill=fill)

    def _finish_native_paging(self) -> None:
        if self._native_core_pager is not None:
            self._native_core_pager.attach(self, loaded=not self._native_loading_checkpoint)

    def _packed_residency_scope(self, device: torch.device):
        pager = getattr(self, "_native_core_pager", None)
        return nullcontext() if pager is None else pager.use(self, device)

    def __deepcopy__(self, memo):
        """Isolated same-weight region snapshot; never copy a live pager/lock.

        Snapshot buffers are CPU packed bytes and independent leaf controls.
        The caller may move that private region to its admitted job device.
        This is not initialization or a float-weight master.
        """
        if getattr(self, "_online_transaction", None) is not None:
            raise RuntimeError("cannot snapshot an active packed online step")
        pager = getattr(self, "_native_core_pager", None)
        if pager is not None:
            pager.flush()
            total = sum(value.numel() * value.element_size() for value in self._buffers.values()
                        if isinstance(value, torch.Tensor))
            if pager.reserve_admission is not None:
                pager.reserve_admission(total, torch.device("cpu"))
        result = object.__new__(type(self))
        memo[id(self)] = result
        for name, value in self.__dict__.items():
            if name == "_native_core_pager":
                result.__dict__[name] = None
            elif name == "_native_compute_device":
                result.__dict__[name] = torch.device("cpu")
            elif name == "_buffers":
                buffers = {}
                for key, tensor in value.items():
                    if tensor is None:
                        buffers[key] = None
                        continue
                    cloned = memo.get(id(tensor))
                    if cloned is None:
                        cloned = torch.empty_like(tensor, device="cpu", requires_grad=False)
                        if pager is not None:
                            pager._copy_bounded(tensor.detach(), cloned)
                        else:
                            cloned.copy_(tensor.detach())
                        cloned.requires_grad_(tensor.requires_grad)
                        memo[id(tensor)] = cloned
                    buffers[key] = cloned
                result.__dict__[name] = buffers
            else:
                result.__dict__[name] = copy.deepcopy(value, memo)
        for name in ("_packed_validated_version", "_bias_validated_version", "_scale_validated_version",
                     "_row_stability_validated_version", "_bias_row_stability_validated_version",
                     "_connection_state_validated_version", "_bias_connection_state_validated_version"):
            if hasattr(result, name):
                setattr(result, name, -1)
        result._validated_device = None
        return result

    def _apply(self, fn):
        pager = getattr(self, "_native_core_pager", None)
        if pager is None:
            return super()._apply(fn)
        # nn.Module.to must not eager-load the entire cold core onto a device.
        # Keep persistent owners cold; move derived trigger/index state only.
        pager.evict(self)
        saved = {name: value for name, value in self._buffers.items()
                 if name not in self._non_persistent_buffers_set or name in getattr(self, "_native_cached_buffers", ())}
        try:
            for name in saved:
                self._buffers[name] = None
            result = super()._apply(fn)
        finally:
            self._buffers.update(saved)
        trigger = getattr(self, "_autograd_trigger", None)
        if isinstance(trigger, torch.Tensor):
            self._native_compute_device = trigger.device
        return result


class NativeCorePager:
    """Access-ranked packed projection admission with bounded cold transfers.

    This bounds model **weight** residency. Saved activations, attention KV,
    online derivative scratch and arbitrary non-projection control registries
    have separate owners and are explicitly excluded from this contract.
    """

    def __init__(
        self,
        directory: Path,
        *,
        cpu_hot_bytes: int = 64 * 1024 * 1024,
        accelerator_hot_bytes: int = 64 * 1024 * 1024,
        reserve_disk: Optional[Callable[[int, str], Any]] = None,
        reserve_admission: Optional[Callable[[int, torch.device], Any]] = None,
        resource_pause: Optional[Callable[[str, dict[str, Any]], BaseException]] = None,
        budget_provider: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
        resource_policy: Optional[Any] = None,
        chunk_bytes: int = TRANSFER_BYTES,
    ):
        self.directory = Path(directory)
        self.cpu_hot_bytes = max(0, int(cpu_hot_bytes))
        self.accelerator_hot_bytes = max(0, int(accelerator_hot_bytes))
        self.reserve_disk = reserve_disk
        self.reserve_admission = reserve_admission
        self.resource_pause = resource_pause
        self.budget_provider = budget_provider
        self.shared_resource_policy = resource_policy
        # Process-local manual regional consumer; never checkpointed or armed
        # from saved/imported hardware preferences alone.
        self.regional_device_budget_provider = None
        self._regional_device_limits = None
        self._quota_leases: dict[Path, Any] = {}
        self.chunk_bytes = max(8, int(chunk_bytes))
        self._owners: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._map_by_pointer: dict[int, Any] = {}
        self._lock = threading.RLock()
        self._clock = 0
        self._revision = 0
        self._learning_revision = 0
        self._learning_revision_active = False
        self._learning_tracking_lease = None
        self._logical_read_bytes = 0
        self._logical_write_bytes = 0
        self._transfer_bytes = 0
        self._peak_transfer_bytes = 0
        self._page_ins = 0
        self._page_outs = 0
        self._writeback_bytes = 0
        self._spill_bytes = 0
        self._advice_calls = 0
        self._trace: list[dict[str, Any]] = []
        self._last_budget_refresh = 0.0
        self._budget_status: dict[str, Any] = {}
        self._owned_files: set[Path] = set()
        self._owned_file_receipts: dict[Path, _NativeFileReceipt] = {}
        self._pending_mapping_closes: list[tuple[Any, _NativeFileReceipt]] = []
        self._pending_promotion_ram = None
        self._releasing_promotion_ram = False
        self._session_directory_identity = None
        self._mapping_handles: list[tuple[Any, int, Path]] = []
        self._closed = False
        self._close_status: dict[str, Any] = {}
        self._observation_requests: dict[str, tuple[int, int]] = {}
        self._observation_scopes: dict[str, Optional[str]] = {}
        self._observations: dict[str, dict[str, Any]] = {}
        if self.budget_provider is not None:
            self.refresh_budget(force=True)

    @contextmanager
    def construction(self, *, from_checkpoint: bool = False) -> Iterator[None]:
        prior_owners = set(self._owners)
        prior_files = set(self._owned_files)
        token = _CONSTRUCTION.set((self, bool(from_checkpoint)))
        try:
            yield
        except BaseException:
            # Partial owners may still have exported tensor references. Unlink
            # only this session's files; never force-close an accessible map.
            try:
                for module in list(self._owners):
                    if module in prior_owners:
                        continue
                    owner = self._owners[module]
                    if owner.pins:
                        raise RuntimeError("failed construction still has active packed jobs")
                    for name in owner.cold:
                        module._buffers[name] = None
                    owner.cold.clear()
                    owner.maps.clear()
                    del self._owners[module]
                unlinked = sum(int(self._unlink_owned_page(path)) for path in tuple(self._owned_files - prior_files)
                    if not getattr(self._owned_file_receipts.get(path), "unopened_lease_only", False))
                self._close_status["failedConstructionCleanup"] = {
                    "filesUnlinked": unlinked, "checkpointDeleted": False,
                    "mappingForceClosed": False,
                    "osHeldFiles": len(self._owned_files - prior_files),
                }
            except Exception as cleanup_error:
                self._close_status["failedConstructionCleanup"] = {"cleanupError": str(cleanup_error)}
            raise
        finally:
            _CONSTRUCTION.reset(token)

    def _event(self, kind: str, owner: _Owner, byte_count: int) -> None:
        self._trace.append({"event": kind, "owner": owner.name, "bytes": int(byte_count)})
        del self._trace[:-64]

    def _pause(self, message: str) -> None:
        if self.resource_pause is not None:
            raise self.resource_pause(message, self.status())
        raise RuntimeError(message)

    def _heap_bytes(self) -> int:
        if _ALLOCATION_CENSUS.get() is self:
            heap = self._allocation_heap_snapshot()
            if heap is not None:
                return heap
        return sum(value.numel() * value.element_size()
                   for owner in self._owners.values()
                   for name, value in owner.cold.items() if name not in owner.maps)

    def _allocation_heap_snapshot(self) -> Optional[int]:
        """Read live logical heap bytes for an ordinary all-heap inventory."""
        # The literal path already skips mapped tensors' size reads. Don't
        # charge them a second examination just to select this hot lane.
        if type(_TENSOR_NBYTES) is not _GETSET_DESCRIPTOR or _TENSOR.nbytes is not _TENSOR_NBYTES:
            return None
        total = 0
        try:
            for owner in self._owners.values():
                if type(owner) is not _Owner:
                    return None
                cold, maps = owner.cold, owner.maps
                if type(cold) is not dict or type(maps) is not dict or maps:
                    return None
                for name, value in cold.items():
                    if type(name) is not str or type(value) is not _TENSOR:
                        return None  # Preserve foreign key and tensor subclass callbacks.
                    total += value.nbytes  # Logical view bytes, not backing storage size.
        except RuntimeError:
            # E.g. nbytes rejects sparse layouts. The original logical size
            # computation remains authoritative for anything unsupported.
            return None
        return total

    def _cooling_heap_snapshot(self) -> Optional[int]:
        """One exact census for a locked, ordinary cooling pass; never saved."""
        if (not _stock_pager_methods(self, _COOLING_CENSUS_METHODS) or _MODULE_GETATTR.__code__ is not _MODULE_GETATTR_CODE
                or not _quiet_native_census() or type(self._owners) is not weakref.WeakKeyDictionary
                or type(self._quota_leases) is not dict or type(self.cpu_hot_bytes) is not int
                or self._learning_revision_active):
            return None
        total = 0
        module_types = set()
        for module, owner in self._owners.items():
            cls = type(module)
            if type(cls) is not type:
                return None
            if cls not in module_types:
                if (inspect.getattr_static(cls, "__getattr__", None) is not _MODULE_GETATTR
                        or inspect.getattr_static(cls, "__getattribute__") is not object.__getattribute__
                        or any("_buffers" in vars(base) or ("__dict__" in vars(base)
                               and type(vars(base)["__dict__"]) is not _GETSET_DESCRIPTOR) for base in cls.__mro__)):
                    return None
                module_types.add(cls)
            buffers = module.__dict__.get("_buffers")
            if (type(owner) is not _Owner or type(owner.cold) is not dict or type(owner.maps) is not dict
                    or type(owner.versions) is not dict or type(owner.dirty_names) is not set
                    or type(owner.pins) is not int or type(owner.loaded) is not bool
                    or type(owner.scoped_learning_observers) is not int or owner.scoped_learning_observers
                    or type(buffers) is not dict
                    or any(type(name) is not str for name in buffers)
                    or any(type(page) is not _Map or type(page.mapping) is not _MMAP
                           or type(page.path) is not _PATH_TYPE or type(page.dirty) is not bool
                           for page in owner.maps.values())):
                return None
            for name, source in owner.cold.items():
                if type(name) is not str or type(source) is not _TENSOR or type(buffers.get(name)) is not _TENSOR:
                    return None
                if name not in owner.maps:
                    total += source.numel() * source.element_size()
        return total

    def _accelerator_bytes(self, device=None) -> int:
        return sum(self._owner_bytes(owner) for owner in self._owners.values()
                   if owner.device is not None and (device is None or canonical_device(owner.device) == canonical_device(device)))

    def _accelerator_usage(self):
        result = {}
        for owner in self._owners.values():
            if owner.device is not None:
                name = canonical_device(owner.device)
                result[name] = result.get(name, 0) + self._owner_bytes(owner)
        return result

    def _regional_limits(self):
        transient = transient_regional_limits(self.shared_resource_policy)
        provider = self.regional_device_budget_provider
        limits = transient if transient is not None else provider(self.status()) if callable(provider) else None
        self._regional_device_limits = limits
        return limits

    @staticmethod
    def _owner_bytes(owner: _Owner) -> int:
        return sum(value.numel() * value.element_size() for value in owner.cold.values())

    @staticmethod
    def _page_allocated_bytes(page: _Map) -> tuple[int, str]:
        try:
            stored = page.path.stat()
            blocks = getattr(stored, "st_blocks", None)
            if isinstance(blocks, int):
                return max(0, blocks * 512), "posix-st_blocks-times-512"
        except OSError:
            pass
        return page.byte_count, "conservative-logical-bytes-unmeasured"

    def _map_tensor(self, owner: _Owner, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        byte_count = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if byte_count == 0:
            return torch.empty(shape, dtype=dtype)
        # Allocate the holder before asking for a spill promise. Until the
        # actual returned descriptor is captured, it authorizes no unlink.
        receipt = _NativeFileReceipt(self.directory.absolute())
        # Account for sparse-file promises, not just currently allocated
        # blocks. This is conservative while a load is still filling maps.
        promised = 0
        if not acceleration_enabled() or not _sparse_promises_unused(self):
            promised = sum(max(0, page.byte_count - self._page_allocated_bytes(page)[0])
                           for entry in self._owners.values() for page in entry.maps.values())
        place = getattr(self.shared_resource_policy, "allocate_spill_file", None)
        quota = place(byte_count, "native packed model spill", ".packed-page") if callable(place) else None
        if quota is not None:
            path = quota.path
        else:
            if self.reserve_disk is not None:
                self.reserve_disk(byte_count + promised, "native packed model spill")
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / (uuid.uuid4().hex + ".packed-page")
            reserve = getattr(self.shared_resource_policy, "reserve_spill", None)
            quota = reserve(((byte_count + 65535) // 65536) * 65536, "native packed model spill") if callable(reserve) else None
        receipt.path = path.absolute()
        self._owned_files.add(path)
        self._owned_file_receipts[path] = receipt
        if quota is not None: self._quota_leases[path] = quota
        open_attempted = False
        try:
            if quota is not None: quota.bind_path(path)
            opener = getattr(quota, "open", None)
            open_attempted = True
            descriptor = opener() if callable(opener) else os.open(str(path),
                os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        except BaseException as error:
            try: path.lstat()
            except FileNotFoundError:
                # Only an admission known to have failed BEFORE open may
                # retry as a lease-only holder. Absence after an unknown
                # opener is not a returned inode or a deletion proof.
                receipt.unopened_lease_only = quota is not None and not open_attempted
                try:
                    if receipt.unopened_lease_only:
                        retired = self._release_unopened_page_lease(path, quota)
                    else:
                        if quota is not None: quota.release()
                        retired = True
                except BaseException as cleanup:
                    cleanup.retirement_owner = self
                    if not _keep_native_spill_stop(error, cleanup, self): raise cleanup from error
                else:
                    if retired: self._forget_owned_page(path)
                    else: error.retirement_owner = self
            except OSError:
                error.retirement_owner = self
            else:
                # A failed opener supplied no genuine file descriptor. Keep
                # any promise, but never infer deletion authority from a path.
                error.retirement_owner = self
            raise
        mapping = None
        try:
            try:
                receipt.capture(descriptor)
                if path.parent.absolute() == self.directory.absolute() and self._session_directory_identity is None:
                    self._session_directory_identity = receipt.parent_identity
                if hasattr(os, "posix_fallocate"):
                    os.posix_fallocate(descriptor, 0, byte_count)
                else:
                    os.ftruncate(descriptor, byte_count)
                receipt.resized(descriptor, byte_count)
                mapping = mmap.mmap(descriptor, byte_count, access=mmap.ACCESS_WRITE)
                if quota is not None: weakref.finalize(mapping, _native_mapping_closed, receipt, quota)
            except BaseException:
                # Partial truncation is still the same actual created inode.
                # Refresh its known size from that FD, never from pathname data.
                if receipt.identity is not None:
                    receipt.resized(descriptor, os.fstat(descriptor).st_size)
                raise
            finally: os.close(descriptor)
            if not receipt.current(): raise ValueError("native spill changed before page publication")
            if quota is not None:
                quota.commit(path=path, promised_bytes=byte_count, retain_open_backing=True)
            if not receipt.current(): raise ValueError("native spill changed during quota publication")
        except BaseException as error:
            if mapping is not None:
                try: mapping.close()
                except BaseException as cleanup:
                    self._pending_mapping_closes.append((mapping, receipt))
                    cleanup.retirement_owner = self
                    raise cleanup from error
            try:
                if not self._unlink_owned_page(path): error.retirement_owner = self
            except BaseException as cleanup:
                cleanup.retirement_owner = self
                raise cleanup from error
            raise
        owner.maps[name] = _Map(path, mapping, byte_count)
        self._mapping_handles.append((weakref.ref(mapping), byte_count, path))
        value = torch.frombuffer(mapping, dtype=dtype).reshape(shape)
        pointer = value.untyped_storage().data_ptr()
        self._map_by_pointer[pointer] = weakref.ref(owner.maps[name])
        _MAPPED_PAGERS[pointer] = self
        return value

    def allocate(self, module: torch.nn.Module, name: str, shape: tuple[int, ...], *, fill: Optional[int] = None) -> torch.Tensor:
        self.refresh_budget()
        with self._lock:
            if self._closed:
                raise RuntimeError("native packed model pager is closed")
            owner = self._owners.setdefault(module, _Owner())
            byte_count = math.prod(shape)
            if (acceleration_enabled() and type(self) is NativeCorePager
                    and type(self._owners) is weakref.WeakKeyDictionary and len(self._owners) >= 64
                    and type(self._owned_files) is set and not self._owned_files
                    and "_heap_bytes" not in self.__dict__
                    and NativeCorePager.__dict__.get("_heap_bytes") is _STOCK_HEAP_BYTES
                    and _quiet_native_census()):
                # Still invoke the real method, without an audited __code__
                # read. The hint ends before either admission callback.
                token = _ALLOCATION_CENSUS.set(self)
                try:
                    heap = self._heap_bytes()
                finally:
                    _ALLOCATION_CENSUS.reset(token)
            else:
                heap = self._heap_bytes()
            if heap + byte_count <= self.cpu_hot_bytes:
                reserve_ram = getattr(self.shared_resource_policy, "reserve_ram", None)
                lease = reserve_ram(byte_count, "native packed hot owner") if callable(reserve_ram) else nullcontext()
                with lease as held:
                    value = torch.empty(shape, dtype=torch.uint8)
                    if fill is not None:
                        value.fill_(fill)
                    if held is not None:
                        held.mark_allocated(byte_count)
            else:
                value = self._map_tensor(owner, name, shape, torch.uint8)
                self._spill_bytes += byte_count
            owner.cold[name] = value
            if fill is not None and name in owner.maps:
                value.fill_(fill)
                owner.maps[name].dirty = True
            return value

    def attach(self, module: torch.nn.Module, *, loaded: bool) -> None:
        with self._lock:
            owner = self._owners.setdefault(module, _Owner())
            owner.cold = {name: value for name, value in module._buffers.items()
                          if isinstance(value, torch.Tensor)
                          and (name not in module._non_persistent_buffers_set or name in getattr(module, "_native_cached_buffers", ())) }
            owner.versions = {name: int(value._version) for name, value in owner.cold.items()}
            if self._learning_revision_active or getattr(owner, "scoped_learning_observers", 0): self._rebind_learned_tokens(module, owner)
            if getattr(owner, "scoped_learning_observers", 0): owner.scoped_learning_revision += 1
            self._learning_revision += 1
            owner.loaded = bool(loaded)
            self._clock += 1
            owner.heat = self._clock
            # Initialization touches cold bytes once; promptly make them
            # reclaimable instead of accumulating a full physical model.
            for page in owner.maps.values():
                page.dirty = bool(loaded)
                self._release_page(page)

    def bind_names(self, roots) -> None:
        for prefix, root in roots:
            for name, module in root.named_modules():
                owner = self._owners.get(module)
                if owner is not None:
                    owner.name = prefix + name

    def observation(self, module_name: str, *, enabled: bool, start: int = 0, count: int = 64,
                    capture_id: Optional[str] = None) -> dict[str, Any]:
        """Retarget one bounded viewer viewport; never represent all rows as seen."""
        with self._lock:
            if start < 0 or count < 1:
                raise ValueError("invalid observed activation viewport")
            if capture_id is not None and (not isinstance(capture_id, str) or not capture_id or len(capture_id) > 128):
                raise ValueError("invalid observed activation capture identity")
            from .cortical_activity_descriptor import describe_forward_output
            module = next((module for module, owner in self._owners.items() if owner.name == module_name), None)
            descriptor = describe_forward_output(module) if module is not None else None
            if descriptor is None:
                return {"available": False, "enabled": False, "module": module_name,
                        "observed": False, "observation": None,
                        "reason": "selected-storage-owner-has-no-observable-forward-output"}
            if start >= descriptor["outputSize"]:
                return {"available": False, "enabled": False, "module": module_name,
                        "observed": False, "observation": None, **descriptor,
                        "reason": "requested-viewport-exceeds-actual-forward-output"}
            # Transfer envelope is resource-derived and can be retargeted to
            # any row; it is not a model/neuron cardinality restriction.
            limit = max(1, min(count, descriptor["outputSize"] - start, max(1, self.chunk_bytes // 32)))
            if "basicViewKind" in descriptor:
                limit = min(limit, 256)  # Same exact inspection viewport; not a population-size cap.
            if enabled:
                if (self._observation_requests.get(module_name) != (int(start), int(limit))
                        or self._observation_scopes.get(module_name) != capture_id):
                    if "_basic_observation_custody" in self.__dict__:
                        from .basic_cortical_inspection import retire_basic_observation
                        retire_basic_observation(self)
                    self._observations.clear()
                self._observation_requests = {module_name: (int(start), int(limit))}
                self._observation_scopes = {module_name: capture_id}
            elif module_name in self._observation_requests and self._observation_scopes.get(module_name) == capture_id:
                if "_basic_observation_custody" in self.__dict__:
                    from .basic_cortical_inspection import retire_basic_observation
                    retire_basic_observation(self, module_name)
                self._observation_requests.pop(module_name)
                self._observation_scopes.pop(module_name, None)
            value = self._observations.get(module_name)
            return {"available": True, "enabled": enabled, "module": module_name,
                    **descriptor,
                    "requestedStart": start, "requestedCount": count, "admittedCount": limit,
                    "observation": value, "observed": value is not None,
                    "evidence": "actual-forward-output-viewport-not-confidence-or-all-neuron-firing"}

    def observe_output(self, module, inputs, output) -> None:
        if not _ACTIVITY_OBSERVATION.get():
            return
        owner = self._owners.get(module)
        if owner is None or owner.name not in self._observation_requests or not isinstance(output, torch.Tensor):
            return
        start, count = self._observation_requests[owner.name]
        if output.numel() == 0:
            return
        axis_size = int(output.shape[1]) if getattr(module, "dimensions", 0) in (1, 2, 3) and hasattr(module, "out_channels") else int(output.shape[-1])
        if start >= axis_size:
            return
        if getattr(module, "dimensions", 0) in (1, 2, 3) and hasattr(module, "out_channels"):
            stop = min(int(output.shape[1]), start + count)
            selected = output.detach()[0, start:stop].reshape(stop - start, -1)[:, -1]
            axis, input_row = "output-channel", None
        else:
            stop = min(int(output.shape[-1]), start + count)
            selected = output.detach().reshape(-1, int(output.shape[-1]))[-1, start:stop]
            axis = "embedding-column" if hasattr(module, "num_embeddings") else "output-row"
            input_row = int(inputs.detach().reshape(-1)[-1].item()) if hasattr(module, "num_embeddings") and isinstance(inputs, torch.Tensor) else None
        if stop <= start:
            return
        values = selected.to(device="cpu", dtype=torch.float32).tolist()
        self._observations[owner.name] = {"observedAtUnix": time.time(), "axis": axis,
            "start": start, "end": stop, "values": [value if math.isfinite(value) else None for value in values],
            "embeddingRowObserved": input_row, "sample": "last-forward-token-or-spatial-position",
            "fullPopulationObserved": False, "firingClassification": None}

    def finish_load(self) -> None:
        with self._lock:
            for module, owner in self._owners.items():
                validate = getattr(module, "_validate_packed", None)
                if callable(validate):
                    validate()
                owner.loaded = True
                module._native_loading_checkpoint = False
                owner.versions = {name: int(value._version) for name, value in owner.cold.items()}
                if self._learning_revision_active or getattr(owner, "scoped_learning_observers", 0): self._rebind_learned_tokens(module, owner)
                if getattr(owner, "scoped_learning_observers", 0): owner.scoped_learning_revision += 1
                for page in owner.maps.values():
                    page.dirty = True
                    self._release_page(page)
            self._learning_revision += 1
            self.refresh_budget(force=True)

    def _invalidate_validation(self, module) -> None:
        for name in ("_packed_validated_version", "_bias_validated_version", "_scale_validated_version",
                     "_row_stability_validated_version", "_bias_row_stability_validated_version",
                     "_connection_state_validated_version", "_bias_connection_state_validated_version"):
            if hasattr(module, name):
                setattr(module, name, -1)
        if hasattr(module, "_validated_device"):
            module._validated_device = None

    @staticmethod
    def _rebind_learned_tokens(module, owner: _Owner) -> None:
        owner.learned_tokens = {name: (id(value), int(value._version))
            for name, value in module._buffers.items() if name in owner.cold
            and isinstance(value, torch.Tensor) and name not in module._non_persistent_buffers_set}

    def _observe_mutations(self, module, owner: _Owner) -> None:
        if self._learning_revision_active or getattr(owner, "scoped_learning_observers", 0):
            learned = {name: (id(value), int(value._version))
                for name, value in module._buffers.items() if name in owner.cold
                and isinstance(value, torch.Tensor) and name not in module._non_persistent_buffers_set}
            if learned != owner.learned_tokens:
                if self._learning_revision_active: self._learning_revision += 1
                owner.scoped_learning_revision = getattr(owner, "scoped_learning_revision", 0) + 1
                owner.learned_tokens = learned
        changed = False
        for name in owner.cold:
            value = module._buffers.get(name)
            if not isinstance(value, torch.Tensor):
                continue
            version = int(value._version)
            if owner.versions.get(name) != version:
                changed = True
                owner.versions[name] = version
                if owner.device is None and name in owner.maps:
                    owner.maps[name].dirty = True
                elif owner.device is not None:
                    owner.dirty_names.add(name)
        if changed:
            self._revision += 1

    @property
    def mutation_revision(self) -> int:
        with self._lock:
            for module, owner in self._owners.items():
                self._observe_mutations(module, owner)
            return self._revision

    @property
    def learning_revision(self) -> int:
        """Same-owner live learned epoch, not a device/cache identity.

        Persistent signs, strengths, stability and repeated-contact metadata
        participate. Disposable sort indices and our exact moves do not.
        This is process-local evidence, never a checkpoint content hash.
        """
        with self._lock:
            if not self._learning_revision_active:
                size = sum(256 + len(owner.cold) * 192 for owner in self._owners.values())
                reserve = getattr(self.shared_resource_policy, "reserve_ram", None)
                lease = reserve(size, "opt-in live packed-owner version metadata") if callable(reserve) else None
                try:
                    for module, owner in self._owners.items():
                        if getattr(owner, "scoped_learning_observers", 0): self._observe_mutations(module, owner)
                        else: self._rebind_learned_tokens(module, owner)
                    if lease is not None: lease.mark_allocated(size)
                except BaseException:
                    if lease is not None: lease.release()
                    raise
                self._learning_tracking_lease = lease
                self._learning_revision_active = True
                self._learning_revision += 1
            for module, owner in self._owners.items():
                self._observe_mutations(module, owner)
            return self._learning_revision

    def retire_learning_observation(self):
        """Serialized Auto retirement; default forwards retain their old loop."""
        with self._lock:
            self._learning_revision_active = False
            for owner in self._owners.values():
                if not getattr(owner, "scoped_learning_observers", 0): owner.learned_tokens.clear()
            if self._learning_tracking_lease is not None:
                self._learning_tracking_lease.release()
                self._learning_tracking_lease = None

    def observe_learning_owners(self, modules):
        """Admitted independent epoch scope; global observers cannot retire it."""
        from .scoped_owner_observation import ScopedLearningOwners
        return ScopedLearningOwners(self, modules)

    def execution_counters(self) -> dict[str, int]:
        with self._lock:
            return {"coreReadBytes": self._logical_read_bytes,
                    "coreWriteBytes": self._logical_write_bytes,
                    "coreTransferBytes": self._transfer_bytes,
                    "corePageIns": self._page_ins, "corePageOuts": self._page_outs}

    def pin_cpu_source(self, module, *, expected_name, expected_policy):
        """Pin existing loaded CPU buffers BEFORE any budget/RCC callback.

        This is not ``use``: no refresh, migration, load, observation or quota
        grant occurs. The actual read owner supplies its own byte fence and
        memory admission after this callback-free residency receipt exists.
        """
        from .offload import ResourcePolicy
        if (type(expected_name) is not str or not expected_name or expected_name == "<unbound>"
                or type(expected_policy) is not ResourcePolicy):
            raise ValueError("CPU source pin needs its actual bound name and resource policy")
        with self._lock:
            owner = self._owners.get(module)
            if (self._closed or self.shared_resource_policy is not expected_policy
                    or owner is None or not owner.loaded or owner.device is not None
                    or owner.name != expected_name or module.__dict__.get("_native_core_pager") is not self):
                raise RuntimeError("CPU source pin requires its actual loaded, bound CPU owner")
            buffers, bindings = _cpu_source_bindings(module, owner)
            pin = _NativeCpuSourcePin(_CPU_SOURCE_PIN_KEY, self, module, owner,
                expected_name, expected_policy, buffers, bindings)
            next_count = owner.pins + 1
            owner.cpu_source_pins.add(pin)
            owner.pins = next_count
            pin._active = True
            return pin

    @contextmanager
    def use(self, module: torch.nn.Module, device: torch.device) -> Iterator[None]:
        device = torch.device(device)
        self.refresh_budget()
        with self._lock:
            if self._closed:
                raise RuntimeError("native packed model pager is closed")
            owner = self._owners[module]
            if not owner.loaded:
                raise RuntimeError("native packed owner used before its checkpoint load completed")
            if owner.pins and owner.device != (None if device.type == "cpu" else device):
                raise RuntimeError("cannot change a pinned packed owner's device")
            self._observe_mutations(module, owner)
            # Logical mapped-owner visits, NOT measured physical disk reads.
            if self._learning_revision_active or getattr(owner, "scoped_learning_observers", 0):
                self._logical_read_bytes += sum(page.byte_count for page in owner.maps.values())
            self._clock += 1
            owner.heat = self._clock
            if device.type == "cpu":
                if owner.device is not None:
                    self.evict(module)
            elif owner.device != device:
                self.evict(module)
                required = self._owner_bytes(owner)
                regional_limits = self._regional_limits()
                target_name = canonical_device(device)
                if regional_limits is not None and target_name not in regional_limits:
                    self._pause("regional packed target is not a current enabled execution interface")
                maximum = (regional_limits.get(target_name, {}).get("hotBytes", 0)
                           if regional_limits is not None else self.accelerator_hot_bytes)
                if required > maximum:
                    self._pause("one packed projection exceeds the accelerator residency budget; use CPU or a larger safe budget")
                def fits():
                    return (regional_group_admission(self._accelerator_usage(), regional_limits, target_name, required)
                            if regional_limits is not None else self._accelerator_bytes() + required <= self.accelerator_hot_bytes)
                for other, cold in sorted(list(self._owners.items()), key=lambda pair: pair[1].heat):
                    if fits():
                        break
                    same_group = (regional_limits is None or canonical_device(cold.device) not in regional_limits
                                  or regional_limits[canonical_device(cold.device)]["memoryGroupId"] == regional_limits[target_name]["memoryGroupId"])
                    if other is not module and cold.device is not None and not cold.pins and same_group:
                        self.evict(other)
                if not fits():
                    self._pause("pinned packed projections exhaust the accelerator residency budget")
                if self.reserve_admission is not None:
                    self.reserve_admission(required, device)
                admitted: dict[str, torch.Tensor] = {}
                try:
                    reserve_ram = getattr(self.shared_resource_policy, "reserve_ram", None)
                    from .optional_native_execution import is_discrete_optional_device
                    separate = device.type == "cuda" or is_discrete_optional_device(self.shared_resource_policy, device)
                    reservation = reserve_ram(required, "native unified-memory packed admission") if callable(reserve_ram) and not separate else nullcontext()
                    with reservation as held:
                        for name, value in owner.cold.items():
                            admitted[name] = torch.empty_like(value, device=device)
                            self._copy_bounded(value, admitted[name])
                        if held is not None:
                            held.mark_allocated(required)
                except BaseException:
                    admitted.clear()
                    raise
                module._buffers.update(admitted)
                owner.device = device
                owner.versions = {name: int(value._version) for name, value in admitted.items()}
                if self._learning_revision_active or getattr(owner, "scoped_learning_observers", 0): self._rebind_learned_tokens(module, owner)
                owner.dirty_names.clear()
                self._invalidate_validation(module)
                self._page_ins += 1
                self._event("accelerator-admit", owner, required)
            owner.pins += 1
        try:
            yield
        finally:
            with self._lock:
                owner.pins -= 1
                self._observe_mutations(module, owner)
                # Hot device owners are retained under budget. Writeback is
                # on eviction/save, not on every fitting forward invocation.
                if owner.device is None:
                    self.cool_to_budget()

    @torch.no_grad()
    def _copy_bounded(self, source: torch.Tensor, target: torch.Tensor, *, cancelled=None) -> int:
        source_flat, target_flat = source.reshape(-1), target.reshape(-1)
        elements = max(1, self.chunk_bytes // source.element_size())
        copied = 0
        for start in range(0, source.numel(), elements):
            if cancelled is not None:
                cancelled()
            end = min(source.numel(), start + elements)
            target_flat[start:end].copy_(source_flat[start:end], non_blocking=False)
            count = (end - start) * source.element_size()
            copied += count
            self._transfer_bytes += count
            self._peak_transfer_bytes = max(self._peak_transfer_bytes, count)
        return copied

    def evict(self, module: torch.nn.Module, *, cancelled=None) -> None:
        with self._lock:
            owner = self._owners.get(module)
            if owner is None or owner.device is None:
                return
            if owner.pins:
                raise RuntimeError("cannot evict a pinned packed projection")
            self._observe_mutations(module, owner)
            for name, target in owner.cold.items():
                source = module._buffers[name]
                if name in owner.dirty_names or int(source._version) != owner.versions.get(name):
                    copied = (self._copy_bounded(source, target) if cancelled is None
                              else self._copy_bounded(source, target, cancelled=cancelled))
                    self._writeback_bytes += copied
                    if name in owner.maps:
                        owner.maps[name].dirty = True
                    self._revision += 1
            # Blocking copies completed before the mutable owner changes.
            module._buffers.update(owner.cold)
            owner.device = None
            owner.dirty_names.clear()
            owner.versions = {name: int(value._version) for name, value in owner.cold.items()}
            if self._learning_revision_active or getattr(owner, "scoped_learning_observers", 0): self._rebind_learned_tokens(module, owner)
            self._invalidate_validation(module)
            self._page_outs += 1
            self._event("accelerator-evict", owner, self._owner_bytes(owner))

    def reclaim_device_for_context(self, device, needed: int, *, core_minimum_bytes: int, cancelled) -> None:
        """Manual context borrows only safely evictable packed hot residency.

        No learned bytes are dropped or reinitialized. Refuse before eviction
        when a pinned/current learning owner prevents changing this partition.
        An interrupted bounded writeback leaves the accelerator authoritative.
        """
        name = canonical_device(device)
        with self._lock:
            owners = [(module, owner) for module, owner in self._owners.items()
                      if owner.device is not None and canonical_device(owner.device) == name]
            if (any(owner.pins for _module, owner in owners)
                    or any(getattr(module, "_online_transaction", None) is not None for module in self._owners)):
                self._pause("manual context allocation awaits pinned or learning packed owners")
            for module, owner in sorted(owners, key=lambda pair: pair[1].heat):
                cancelled()
                current = self.shared_resource_policy.device_budget(device, fresh=True)
                if (current and current.get("enabled") and current.get("capacityMeasured")
                        and current.get("remainingBytes", 0) >= needed
                        and self._accelerator_usage().get(name, 0) <= core_minimum_bytes):
                    return
                self.evict(module, cancelled=cancelled)

    def _release_page(self, page: _Map) -> None:
        if page.dirty:
            page.mapping.flush()
            self._logical_write_bytes += page.byte_count
            refresh = getattr(self._quota_leases.get(page.path), "refresh_physical", None)
            receipt = self._owned_file_receipts.get(page.path)
            if callable(refresh) and receipt is not None and receipt.current():
                refresh()
            page.dirty = False
        if hasattr(page.mapping, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
            page.mapping.madvise(mmap.MADV_DONTNEED)
            self._advice_calls += 1

    def release_chunk(self, value: torch.Tensor, start: int, count: int) -> None:
        """Make completed byte ranges reclaimable during a long load/save."""
        with self._lock:
            reference = self._map_by_pointer.get(value.untyped_storage().data_ptr())
            page = None if reference is None else reference()
            if page is None or count <= 0:
                return
            alignment = max(mmap.PAGESIZE, mmap.ALLOCATIONGRANULARITY)
            begin = max(0, int(start) // alignment * alignment)
            end = min(page.byte_count, int(start) + int(count))
            if end <= begin:
                return
            page.mapping.flush(begin, end - begin)
            if hasattr(page.mapping, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                page.mapping.madvise(mmap.MADV_DONTNEED, begin, end - begin)
                self._advice_calls += 1

    def cool_to_budget(self, cpu_hot_bytes: Optional[int] = None, *, cancelled=None) -> None:
        """Spill cold heap owners on pressure; never drop/update learned bytes."""
        with self._lock:
            if cpu_hot_bytes is not None:
                self.cpu_hot_bytes = max(0, int(cpu_hot_bytes))
            owners = sorted(list(self._owners.items()), key=lambda pair: pair[1].heat)
            census_pending = (cancelled is None and acceleration_enabled() and type(self) is NativeCorePager
                              and len(owners) >= 8)
            heap = None
            for module, owner in owners:
                if cancelled is not None:
                    cancelled()
                if owner.pins or not owner.loaded:
                    continue
                self._observe_mutations(module, owner)
                if census_pending:
                    heap = self._cooling_heap_snapshot()
                    census_pending = False
                if (self._heap_bytes() if heap is None else heap) > self.cpu_hot_bytes:
                    if owner.device is not None:
                        heap = None  # Reentrant writeback/admission need not preserve this census.
                        if cancelled is None:
                            self.evict(module)
                        else:
                            self.evict(module, cancelled=cancelled)
                    for name, source in list(owner.cold.items()):
                        if name in owner.maps or source.numel() == 0:
                            continue
                        # Do not churn tiny controls onto disk. The few bytes
                        # stay explicit in heap accounting above the target.
                        if source.numel() * source.element_size() < 1024:
                            continue
                        # Even a local open/mmap can invoke ad hoc Python audit
                        # hooks; their effects cannot be reduced to this size.
                        heap = None
                        target = self._map_tensor(owner, name, tuple(source.shape), source.dtype)
                        try:
                            if cancelled is None:
                                self._copy_bounded(source, target)
                            else:
                                self._copy_bounded(source, target, cancelled=cancelled)
                        except BaseException as error:
                            # The original heap tensor is still authoritative.
                            # Never leave an incomplete mapping registered as
                            # if future calls could skip copying this owner.
                            pending = owner.maps.pop(name, None)
                            del target
                            if pending is not None:
                                try:
                                    if not self._unlink_owned_page(pending.path): error.retirement_owner = self
                                except BaseException as cleanup:
                                    cleanup.retirement_owner = self
                                    if not _keep_native_spill_stop(error, cleanup, self): raise
                            raise
                        owner.cold[name] = target
                        owner.maps[name].dirty = True
                        self._spill_bytes += target.numel() * target.element_size()
                        if owner.device is None:
                            module._buffers[name] = target
                            owner.versions[name] = int(target._version)
                            if self._learning_revision_active or getattr(owner, "scoped_learning_observers", 0): self._rebind_learned_tokens(module, owner)
                            self._invalidate_validation(module)
                        self._event("cpu-cold-spill", owner, target.numel() * target.element_size())
                for page in owner.maps.values():
                    if heap is not None and page.dirty and page.path in self._quota_leases:
                        heap = None  # A dirty-page quota refresh can call back into residency.
                    self._release_page(page)

    def refresh_budget(self, *, force: bool = False) -> None:
        """Refresh live partitions, spill cold bytes and recover safe hot RAM."""
        if self.budget_provider is None or self._closed:
            return
        now = time.monotonic()
        if not force and now - self._last_budget_refresh < 1.0:
            return
        with self._lock:
            self._last_budget_refresh = now
            budget = dict(self.budget_provider(self.status()))
            self._budget_status = budget
            self.cpu_hot_bytes = max(0, int(budget["liveCoreHotBytes"]))
            self.accelerator_hot_bytes = max(0, int(budget.get("acceleratorCoreHotBytes", self.accelerator_hot_bytes)))
            regional_limits = self._regional_limits()
            for module, owner in sorted(list(self._owners.items()), key=lambda pair: pair[1].heat):
                if regional_limits is None:
                    if self._accelerator_bytes() <= self.accelerator_hot_bytes:
                        break
                elif owner.device is None or (canonical_device(owner.device) in regional_limits
                        and regional_group_admission(self._accelerator_usage(), regional_limits, canonical_device(owner.device), 0)):
                    continue
                if owner.device is not None and not owner.pins:
                    self.evict(module)
            self.cool_to_budget()
            self.promote_hot_to_budget()

    def _forget_owned_page(self, path: Path) -> None:
        self._quota_leases.pop(path, None)
        self._owned_files.discard(path)
        self._owned_file_receipts.pop(path, None)

    @staticmethod
    def _release_unopened_page_lease(path, quota) -> bool:
        release = getattr(quota, "release_unopened_spill", None)
        return callable(release) and release(path) is True

    def _unlink_owned_page(self, path: Path) -> bool:
        quota = self._quota_leases.get(path)
        placed = getattr(quota, "owns_path", None)
        if path not in self._owned_files:
            raise ValueError("refusing cleanup of a non-session native spill file")
        receipt = self._owned_file_receipts.get(path)
        if type(receipt) is not _NativeFileReceipt or receipt.path != path.absolute(): return False
        if any(pending is receipt for _mapping, pending in self._pending_mapping_closes): return False
        if receipt.unopened_lease_only:
            if self._release_unopened_page_lease(path, quota): self._forget_owned_page(path)
            # No file was opened or unlinked by this retry. An occupied or
            # inaccessible pathname never grants cleanup authority.
            return False
        if callable(placed) or path.parent.resolve() != self.directory.resolve():
            try:
                if not (callable(placed) and placed(path)):
                    raise ValueError("refusing cleanup of an unverified native spill file")
            except InterruptedError: raise
            except (OSError, ValueError):
                # A completed placed release can also retire its session
                # directory before losing the ACK. Do not require that now
                # gone directory to discard *only* known settled metadata.
                if receipt.unlinked and receipt.mapping_closed and receipt.parent_identity is not None:
                    from .drive_pool import PlacedSpillLease
                    from .shared_resource_ledger import SharedAllocationLease, SharedResourceLedger
                    if (type(quota) is PlacedSpillLease and quota.path == path
                            and quota.directory == path.parent
                            and quota.identity == tuple(str(value) for value in receipt.parent_identity[:2])):
                        lease = quota.quota
                        if (type(lease) is SharedAllocationLease and lease.kind == "spill" and lease._path == path
                                and type(lease.ledger) is SharedResourceLedger
                                and quota.manager.policy is self.shared_resource_policy
                                and lease.ledger is self.shared_resource_policy.shared_ledger):
                            import sqlite3
                            try:
                                with lease.ledger._transaction() as db:
                                    settled = db.execute("SELECT 1 FROM leases WHERE token=?", (lease.token,)).fetchone() is None
                            except InterruptedError: raise
                            except (OSError, ValueError, sqlite3.Error): settled = False
                            if settled and self._quota_leases.get(path) is quota and self._owned_file_receipts.get(path) is receipt:
                                try: path.lstat()
                                except FileNotFoundError:
                                    self._forget_owned_page(path)
                                    return True
                                except InterruptedError: raise
                                except OSError: pass
                return False  # Detached/replaced drive: report and retain its charge.
        if not receipt.unlink():
            # Windows may retain a mapped file. No force-close: exported
            # tensors and uncertain/replaced entries retain their real custody.
            return False
        if quota is not None:
            if receipt.mapping_closed and not receipt.backing_acknowledged:
                quota.backing_closed()
                receipt.backing_acknowledged = True
            quota.release()
        # No quota-release exception may lose the only retry receipt/lease.
        self._forget_owned_page(path)
        return True

    def _cleanup_owned_files(self):
        # Only unpublished partial mappings are closed explicitly. Published
        # mmap objects continue to belong to their actual exported Tensor views.
        for mapping, receipt in tuple(self._pending_mapping_closes):
            try: mapping.close()
            except BaseException as error:
                error.retirement_owner = self
                raise
            self._pending_mapping_closes.remove((mapping, receipt))
        unlinked = sum(int(self._unlink_owned_page(path)) for path in tuple(self._owned_files))
        residue = []
        for path in self._owned_files:
            try: size = path.lstat().st_size
            except OSError: size = None
            residue.append({"path": str(path), "bytes": size})
        removed_directory = False
        try:
            value = self.directory.lstat()
            if (_native_no_link(value, directory=True) and self._session_directory_identity is not None
                    and _native_file_identity(value) == self._session_directory_identity):
                self.directory.rmdir()
                removed_directory = True
        except OSError: pass
        return {"filesUnlinked": unlinked, "directoryRemoved": removed_directory,
            "osHeldResidue": residue, "osHeldResidueBytes": sum(int(item["bytes"] or 0) for item in residue),
            "mappedBytesRetainedByTensorViews": sum(byte_count for reference, byte_count, _ in self._mapping_handles
                if reference() is not None)}

    def _hold_failed_promotion_ram(self, node, reservation, target) -> bool:
        from .exact_prefix_reuse import canonical_pure_type
        from .offload import _POLICY_RESOURCE_LEASE_NATIVE_CLASS
        from .shared_resource_ledger import _SHARED_ALLOCATION_LEASE_NATIVE_CLASS

        wrapped = type(reservation) is _POLICY_RESOURCE_LEASE_NATIVE_CLASS
        actual = reservation._lease if wrapped else reservation
        if (type(actual) is not _SHARED_ALLOCATION_LEASE_NATIVE_CLASS or actual.kind != "ram" or actual.allocated
                or "release" in vars(actual) or not canonical_pure_type(type(actual), "release")):
            return False
        if wrapped and ("release" in vars(reservation) or "_call" in vars(reservation)
                or not canonical_pure_type(type(reservation), "release")
                or not canonical_pure_type(type(reservation), "_call")):
            return False
        # Transfer the actual unpublished result and original loan into the
        # preallocated holder; do not invoke a consumed context again.
        node[0].lease = reservation
        node[1] = target
        node[2] = self._pending_promotion_ram
        self._pending_promotion_ram = node
        return True

    def _retry_failed_promotion_ram(self):
        if self._releasing_promotion_ram: raise RuntimeError("native promotion RAM cleanup cannot reenter")
        self._releasing_promotion_ram = True
        try:
            while self._pending_promotion_ram is not None:
                node = self._pending_promotion_ram
                promise, target, following = node
                if target is not None:
                    if type(target) is not torch.Tensor or target.device.type != "cpu":
                        raise RuntimeError("unpublished promotion awaits its exact CPU storage proof")
                    promise.bind(target)
                    node[1] = None
                    del target
                # Surviving native storage, including views held by a Stop
                # traceback, keeps the charge on the existing storage owner.
                promise.close()
                self._pending_promotion_ram = following
        finally: self._releasing_promotion_ram = False

    def promote_hot_to_budget(self) -> None:
        """Restore fitting access-hot packed bytes to heap without a master."""
        with self._lock:
            if self._pending_promotion_ram is not None: self._retry_failed_promotion_ram()
            heap = self._heap_bytes()
            growth = self.cpu_hot_bytes - heap
            total = heap + sum(page.byte_count for owner in self._owners.values() for page in owner.maps.values())
            # Small availability jitter must not repeatedly rewrite cold
            # weights. Recover a whole fitting core immediately; otherwise
            # require meaningful headroom before moving cold bytes back.
            if total > self.cpu_hot_bytes and growth < max(self.chunk_bytes, self.cpu_hot_bytes // 10):
                return
            for module, owner in sorted(list(self._owners.items()), key=lambda pair: -pair[1].heat):
                if owner.pins or owner.device is not None or not owner.loaded:
                    continue
                self._observe_mutations(module, owner)
                for name, page in list(owner.maps.items()):
                    source = owner.cold[name]
                    byte_count = source.numel() * source.element_size()
                    if self._heap_bytes() + byte_count > self.cpu_hot_bytes:
                        continue
                    if self.reserve_admission is not None:
                        self.reserve_admission(byte_count, torch.device("cpu"))
                    reserve_ram = getattr(self.shared_resource_policy, "reserve_ram", None)
                    retirement = None
                    if callable(reserve_ram):
                        from .generation_history import _HistoryPromise
                        retirement = [_HistoryPromise(None), None, None]
                        reservation = reserve_ram(byte_count, "native cold-to-hot packed promotion")
                    else:
                        reservation = nullcontext()
                    target = operation_error = None
                    try:
                        with reservation as held:
                            try:
                                target = torch.empty_like(source, device="cpu")
                                self._copy_bounded(source, target)
                                if held is not None:
                                    held.mark_allocated(byte_count)
                            except BaseException as error:
                                operation_error = error
                                raise
                    except BaseException as cleanup:
                        if (operation_error is None or cleanup is operation_error or retirement is None
                                or not self._hold_failed_promotion_ram(retirement, reservation, target)):
                            raise
                        if not _keep_native_spill_stop(operation_error, cleanup, self): raise
                        raise operation_error from None
                    if operation_error is not None: raise operation_error
                    owner.cold[name] = target
                    module._buffers[name] = target
                    del owner.maps[name]
                    owner.versions[name] = int(target._version)
                    if self._learning_revision_active or getattr(owner, "scoped_learning_observers", 0): self._rebind_learned_tokens(module, owner)
                    self._invalidate_validation(module)
                    self._unlink_owned_page(page.path)
                    self._event("cpu-hot-promote", owner, byte_count)

    def flush(self) -> None:
        """Quiesce device copies before checksum/snapshot/save/export."""
        with self._lock:
            if any(owner.pins for owner in self._owners.values()):
                raise RuntimeError("cannot checkpoint a pinned packed projection")
            for module, owner in list(self._owners.items()):
                self._observe_mutations(module, owner)
                self.evict(module)
                for page in owner.maps.values():
                    self._release_page(page)

    def retire(self, module: torch.nn.Module) -> None:
        """Drop an explicit removed owner and its session-owned spill files.

        Existing tensor views keep their mappings valid. Only this pager's
        temporary backing files are unlinked; checkpoint files are untouched.
        """
        with self._lock:
            owner = self._owners.get(module)
            if owner is None:
                return
            if owner.pins:
                raise RuntimeError("cannot retire a pinned packed projection")
            if "_basic_observation_custody" in self.__dict__:
                from .basic_cortical_inspection import retire_basic_observation
                retire_basic_observation(self, owner.name)
            self.evict(module)
            pages = tuple(owner.maps.values())
            owner.maps.clear()
            owner.cold.clear()
            del self._owners[module]
            module._native_core_pager = None
            for page in pages:
                self._unlink_owned_page(page.path)
            self._revision += 1
            self._learning_revision += 1

    def status(self) -> dict[str, Any]:
        with self._lock:
            mapped = sum(page.byte_count for owner in self._owners.values() for page in owner.maps.values())
            allocations = [self._page_allocated_bytes(page) for owner in self._owners.values() for page in owner.maps.values()]
            return {
                "mode": "ram-first-native-packed-projection-paging",
                "weightAuthority": "mutable-packed-bytes-with-immutable-checkpoint-generations",
                "checkpointWritableMapped": False,
                "fp32WeightMaster": False,
                "cpuHeapBytes": self._heap_bytes(),
                "cpuMappedLogicalBytes": mapped,
                "cpuMappedAllocatedBytes": sum(count for count, _basis in allocations),
                "cpuMappedAllocationBasis": "posix-st_blocks-times-512" if all(basis == "posix-st_blocks-times-512" for _count, basis in allocations) else "mixed-or-conservative-logical-bytes",
                "cpuHotTargetBytes": self.cpu_hot_bytes,
                "cpuReclamation": "os-madvise-hint" if hasattr(mmap.mmap, "madvise") else "os-file-backed-reclamation",
                "hardCpuRssBound": False,
                "acceleratorAdmittedBytes": self._accelerator_bytes(),
                "acceleratorAdmittedByDevice": self._accelerator_usage(),
                "regionalDevicePackedLimits": copy.deepcopy(self._regional_device_limits),
                "acceleratorPackedBudgetBytes": self.accelerator_hot_bytes,
                "acceleratorPageIns": self._page_ins,
                "acceleratorPageOuts": self._page_outs,
                "acceleratorWritebackBytes": self._writeback_bytes,
                "cpuSpillBytes": self._spill_bytes,
                "reclaimAdviceCalls": self._advice_calls,
                "peakTransferScratchBytes": self._peak_transfer_bytes,
                "registeredPackedOwners": len(self._owners),
                "maximumPackedOwnerBytes": max((self._owner_bytes(owner) for owner in self._owners.values()), default=0),
                "totalPackedOwnerBytes": sum(self._owner_bytes(owner) for owner in self._owners.values()),
                "pinnedOwners": sum(owner.pins > 0 for owner in self._owners.values()),
                "attentionKvIncluded": False,
                "savedAutogradActivationsIncluded": False,
                "trace": list(self._trace),
                "sharedBudget": dict(self._budget_status),
                "closed": self._closed,
                "cleanup": dict(self._close_status),
                "sessionOwnedFiles": len(self._owned_files),
            }

    def close(self) -> dict[str, Any]:
        """After job cleanup, retire exactly these scratch files, not checkpoints.

        Do not call mmap.close(): exported Tensor views own mappings until their
        references disappear. POSIX unlink preserves those views; OS-held files
        on other systems remain reported and can be cleaned after process exit.
        """
        with self._lock:
            if self._pending_promotion_ram is not None: self._retry_failed_promotion_ram()
            if self._closed:
                if self._owned_files or self._pending_mapping_closes:
                    cleanup = self._cleanup_owned_files()
                    cleanup["filesUnlinked"] += self._close_status.get("filesUnlinked", 0)
                    self._close_status.update(cleanup)
                return dict(self._close_status)
            if any(owner.pins for owner in self._owners.values()):
                raise RuntimeError("native spill cleanup requires all packed jobs to finish")
            if "_basic_observation_custody" in self.__dict__:
                from .basic_cortical_inspection import retire_basic_observation
                retire_basic_observation(self)
            self.retire_learning_observation()
            self.flush()
            # Drop only the pager's packed owners after all scoped jobs ended.
            # Exported tensor/storage views retain their own raw mmap objects.
            for module, owner in list(self._owners.items()):
                for name in owner.cold:
                    module._buffers[name] = None
                owner.cold.clear()
                owner.maps.clear()
            self._owners.clear()
            cleanup = self._cleanup_owned_files()
            self._closed = True
            self.budget_provider = None
            self.reserve_admission = None
            self.resource_pause = None
            self.reserve_disk = None
            self._close_status = {
                "closed": True, **cleanup,
                "mappingForceClosed": False, "checkpointDeleted": False,
            }
            return dict(self._close_status)


_DEFAULT_OUTPUT_OBSERVER = NativeCorePager.observe_output
_DEFAULT_OUTPUT_OBSERVER_CODE = _DEFAULT_OUTPUT_OBSERVER.__code__
_STOCK_HEAP_BYTES = NativeCorePager._heap_bytes


def _pager_method_definitions(*names):
    return tuple((name, NativeCorePager.__dict__[name], getattr(NativeCorePager, name),
                  getattr(NativeCorePager, name).__code__) for name in names)


_COOLING_CENSUS_METHODS = _pager_method_definitions("_heap_bytes", "_observe_mutations", "_release_page")
_SPARSE_CENSUS_METHODS = _pager_method_definitions("_page_allocated_bytes")


class _RollbackFileRetirement:
    """Only issued writer-file/lease cleanup; no data-load or restore API."""
    def __init__(self, publication, placed):
        self.publication, self.placed, self.closed = publication, placed, False

    def close(self):
        if self.closed: return
        try:
            self.publication.close()
            if self.placed is not None:
                self.placed.backing_closed()
                self.placed.release()
                self.placed = None
            self.closed = True
        except BaseException as error:
            error.retirement_owner = self
            raise

    def __reduce_ex__(self, _protocol): raise TypeError("rollback deletion custody cannot be serialized")


class BoundedPackedRollback:
    """Private disk rollback for packed codes/resistance, without heap clones.

    Restore resolves registered buffer names after paging has changed tensor
    objects. Snapshot writes are whole packed-state checkpoints, not a claimed
    dirty-row journal; their I/O cost is reported by ``byte_count``.
    """

    def __init__(self, directory: Path, path: Path, entries, byte_count: int, *, chunk_bytes: int = TRANSFER_BYTES,
                 placed_lease=None, _publication=None, _file_retirement=None):
        self.directory = directory
        self.path = path
        self.entries = entries
        self.byte_count = int(byte_count)
        self.chunk_bytes = max(8, int(chunk_bytes))
        self._placed_lease = placed_lease
        if _publication is not None and (type(_publication) is not _OwnedTensorPublication
                or _publication.path != Path(path).absolute()):
            raise TypeError("rollback file needs its actual original writer publication")
        if _file_retirement is not None and (type(_file_retirement) is not _RollbackFileRetirement
                or _file_retirement.publication is not _publication or _file_retirement.placed is not placed_lease):
            raise TypeError("rollback cleanup needs its original actual file-retirement owner")
        self._file_retirement = (_file_retirement if _file_retirement is not None else
            _RollbackFileRetirement(_publication, placed_lease) if _publication is not None else None)
        self._topology_boundaries = tuple(module.capture_packed_topology_boundary()
            for module, _names, _pending in entries
            if callable(getattr(module, "capture_packed_topology_boundary", None)))
        from .parameter_diagnostics import active_diagnostic_scopes
        self._diagnostic_scopes = active_diagnostic_scopes()

    @classmethod
    def capture(cls, roots, *, directory: Path, reserve_disk=None, chunk_bytes: int = TRANSFER_BYTES,
                include_all_uint8: bool = False, allocate_spill=None):
        roots = tuple(roots)
        pagers = {getattr(module, "_native_core_pager", None)
                  for root in roots for module in root.modules()}
        for pager in pagers - {None}:
            pager.flush()
        entries = []
        tensors = {}
        seen = set()
        for root in roots:
            for module in root.modules():
                if id(module) in seen:
                    continue
                seen.add(id(module))
                getter = getattr(module, "authoritative_packed_tensors", None)
                if not callable(getter) and not include_all_uint8:
                    continue
                identities = {id(value) for value in getter()} if callable(getter) else set()
                names = []
                for name, value in module.named_buffers(recurse=False):
                    if id(value) in identities or name in {"_row_stability", "_bias_row_stability"} or (include_all_uint8 and value.dtype == torch.uint8 and name not in getattr(module, "_non_persistent_buffers_set", ())):
                        if value.dtype != torch.uint8:
                            raise ValueError("packed rollback contains non-uint8 state")
                        key = "%d.%s" % (len(entries), name)
                        names.append((name, key))
                        tensors[key] = value
                if len(identities) > len(names):
                    raise ValueError("packed rollback owner is not a registered buffer")
                if names or callable(getter):
                    entries.append((module, names, int(getattr(module, "_pending_stability_events", 0))))
        byte_count = sum(value.numel() for value in tensors.values()) + 4096 + len(tensors) * 256
        # New local picker grants select the actual volume, not merely a
        # global quota on the instance's primary cache drive. With no selected
        # volumes the allocator returns None and preserves the prior path.
        placed = allocate_spill(byte_count, "native packed rollback snapshot", ".packed-rollback") if callable(allocate_spill) else None
        private = None
        if placed is not None:
            path = placed.path
        else:
            if reserve_disk is not None:
                reserve_disk(byte_count, "native packed rollback snapshot")
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            private = Path(tempfile.mkdtemp(prefix="packed-rollback-", dir=str(directory)))
            path = private / "packed.safetensors"
        publication = retirement = None
        try:
            if placed is not None:
                placed.bind_path(path)  # Revalidate the exact authorized root.
            publication = _begin_owned_tensor_publication(path, private_directory=private)
            retirement = _RollbackFileRetirement(publication, placed)
            atomic_save_tensors_bounded(path, tensors, metadata={"format": "omni-packed-rollback"},
                chunk_bytes=chunk_bytes, spill_lease=placed, _publication=publication)
            return cls(path.parent, path, entries, byte_count, chunk_bytes=chunk_bytes, placed_lease=placed,
                _publication=publication, _file_retirement=retirement)
        except BaseException as original:
            try:
                if retirement is not None: retirement.close()
                elif placed is not None: placed.release()
            except BaseException as cleanup:
                cleanup.retirement_owner = retirement if retirement is not None else placed
                raise cleanup from original
            raise

    def restore(self) -> None:
        if self._file_retirement is not None: self._file_retirement.publication.require_published()
        for owner, keys in self._topology_boundaries:
            owner.restore_topology_boundary(keys)
        pagers = {getattr(module, "_native_core_pager", None) for module, _, _ in self.entries}
        for pager in pagers - {None}:
            pager.flush()
        reader = BoundedTensorFile(self.path, chunk_bytes=self.chunk_bytes)
        for module, names, pending in self.entries:
            for name, key in names:
                target = module._buffers.get(name)
                if not isinstance(target, torch.Tensor):
                    raise RuntimeError("packed rollback target disappeared")
                spec = reader.specs[key]
                if target.dtype != spec.dtype or tuple(target.shape) != spec.shape or not target.is_contiguous():
                    raise RuntimeError("packed rollback target changed shape, dtype or contiguity")
                from .parameter_diagnostics import packed_diagnostic_restore
                flat = target.reshape(-1)
                offset = 0
                for source in reader.chunks(key):
                    with packed_diagnostic_restore(module, target, source, start=offset, captured_scopes=self._diagnostic_scopes):
                        flat[offset:offset + source.numel()].copy_(source)
                    release_native_tensor_chunk(target, offset, source.numel())
                    offset += source.numel()
            if hasattr(module, "_pending_stability_events"):
                module._pending_stability_events = pending
            validate = getattr(module, "_validate_packed", None)
            if callable(validate):
                validate()
        for pager in pagers - {None}:
            pager.flush()

    def close(self) -> None:
        if self._file_retirement is not None:
            self._file_retirement.close()
            return
        # External legacy constructor compatibility. Every in-repository
        # writer supplies its genuine pre-write holder instead of this path.
        self.path.unlink(missing_ok=True)
        if self._placed_lease is not None:
            self._placed_lease.release()
        elif self.directory.exists():
            self.directory.rmdir()


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
