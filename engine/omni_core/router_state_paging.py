"""RAM-first, exact mutable router storage and bounded before-image rollback.

Only private session files are writable. Registered checkpoint tensor names,
shapes and dtypes stay ordinary tensors; the bounded loader/writer can stream
them without adopting an immutable checkpoint as mutable backing.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import math
import mmap
import os
import struct
import sys
import tempfile
import threading
import uuid
import weakref
from contextlib import contextmanager, nullcontext
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import torch
from .bounded_tensor_io import TRANSFER_BYTES
from .native_core_paging import _NativeFileReceipt, _keep_native_spill_stop, _native_file_identity, _native_no_link, _native_parent
from .offload import NeuralStateResourcePause, _POLICY_RESOURCE_LEASE_NATIVE_CLASS
from .shared_resource_ledger import SharedAllocationLease

MATRIX_FIELDS = ("_packed_weights", "eligibility_accumulator", "stability", "uses")
WEIGHTED_MATRIX_FIELDS = (*MATRIX_FIELDS, "_connection_state")
ROUTER_CELL_SCRATCH_BYTES = 192
MIN_ROUTER_TILE_BYTES = 1024 + 4*ROUTER_CELL_SCRATCH_BYTES
_CONSTRUCTION = contextvars.ContextVar("omni_router_state_construction", default=None)
_MAPPED: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def current_router_state_construction():
    return _CONSTRUCTION.get()


def release_router_tensor_chunk(value: torch.Tensor, start: int, count: int) -> None:
    if value.device.type == "cpu":
        pager = _MAPPED.get(value.untyped_storage().data_ptr())
        if pager is not None:
            pager.release_chunk(value, start, count)


def allocated_bytes(path: Path, logical: int) -> int:
    try:
        return max(0, int(path.stat().st_blocks) * 512)
    except (OSError, AttributeError):
        return int(logical)


def promised_bytes(logical: int) -> int:
    # Mutable sparse files need filesystem block rounding even before their
    # first nonzero write. A tiny mapped field is not physically a one-byte
    # promise merely because ftruncate initially reports zero allocated blocks.
    return math.ceil(logical / mmap.ALLOCATIONGRANULARITY) * mmap.ALLOCATIONGRANULARITY


def tile_ranges(rows: int, columns: int, budget_bytes: int) -> Iterator[tuple[int, int, int, int]]:
    # Includes controls, decoded codes, elementwise temporaries and old bytes.
    elements = (int(budget_bytes) - 1024) // ROUTER_CELL_SCRATCH_BYTES
    if elements < 4:
        raise NeuralStateResourcePause("one exact router tile exceeds its admitted scratch", {"requiredBytes": MIN_ROUTER_TILE_BYTES})
    if rows <= 0 or columns <= 0:
        return
    row_block = min(64, rows, max(1, elements // min(columns, 64)))
    column_block = max(4, (elements // row_block // 4) * 4)
    for r0 in range(0, rows, row_block):
        for c0 in range(0, columns, column_block):
            yield r0, min(rows, r0 + row_block), c0, min(columns, c0 + column_block)


def unpack_tile(packed: torch.Tensor, r0: int, r1: int, c0: int, c1: int) -> torch.Tensor:
    if c0 % 4:
        raise ValueError("router packed tile must start at a byte boundary")
    block = packed[r0:r1, c0 // 4:(c1 + 3) // 4].detach().to(device="cpu", copy=True)
    lanes = torch.stack(tuple((block >> shift) & 3 for shift in (0, 2, 4, 6)), dim=-1)
    if bool(lanes.eq(3).any()):
        raise ValueError("router tile contains reserved ternary codes")
    return (lanes.reshape(r1 - r0, -1)[:, :c1 - c0].to(torch.int8) - 1).contiguous()


def pack_tile(levels: torch.Tensor) -> torch.Tensor:
    if levels.dtype != torch.int8 or levels.ndim != 2 or not bool(((levels >= -1) & (levels <= 1)).all()):
        raise ValueError("router tile levels are not exact ternary int8")
    rows, columns = levels.shape
    codes = torch.ones((rows, ((columns + 3) // 4) * 4), dtype=torch.uint8)
    codes[:, :columns].copy_((levels.to(device="cpu", dtype=torch.int16) + 1).to(torch.uint8))
    lanes = codes.reshape(rows, -1, 4)
    return (lanes[:, :, 0] | (lanes[:, :, 1] << 2) | (lanes[:, :, 2] << 4) | (lanes[:, :, 3] << 6)).contiguous()


def iter_row_major_ternary_chunks(owner):
    """Virtual decoded-int8 matrix bytes, with no whole matrix allocation.

    Consume each yielded block before continuing; a caller retaining every
    block is deliberately not a bounded-memory use of this iterator. A full
    row block is used only when it fits. Otherwise each row is traversed left
    to right before the next row, unlike a two-dimensional compute-tile walk.
    """
    with owner._operation():
        owner._validate_packed()
        rows, columns = owner.post_neurons, owner.pre_neurons
        elements = (owner._tile_budget() - 1024) // 16
        if elements < 4:
            raise NeuralStateResourcePause("decoded router checksum exceeds its admitted tile", {"requiredBytes": 1088})
        row_block = max(1, elements // columns)
        column_block = columns if columns <= elements else max(4, elements // 4 * 4)
        packed = owner._packed_weights
        for r0 in range(0, rows, row_block):
            r1 = min(rows, r0 + row_block)
            for c0 in range(0, columns, column_block):
                c1 = min(columns, c0 + column_block)
                owner._check()
                try:
                    with owner._ram((r1-r0)*(c1-c0)*16 + 1024, "historical decoded router checksum tile"):
                        yield unpack_tile(packed, r0, r1, c0, c1).reshape(-1)
                finally:
                    if c0 == 0 and c1 == columns:
                        release_router_tensor_chunk(packed, r0 * packed.shape[1], (r1-r0) * packed.shape[1])
                    else:
                        for row in range(r0, r1):
                            release_router_tensor_chunk(packed, row * packed.shape[1] + c0//4, (c1+3)//4 - c0//4)


def update_historical_tensor_checksum(digest, tensor, owner):
    """Append persistence.tensor_checksum's exact dtype/shape/C-order format."""
    value = tensor.detach()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(str(value.dtype).encode("ascii"))
    elements = max(1, (owner._tile_budget() - 1024) // (value.element_size() * 3))

    def blocks(part):
        if part.numel() <= elements:
            yield part.contiguous().reshape(-1)
        elif part.is_contiguous():
            flat = part.reshape(-1)
            for start in range(0, flat.numel(), elements):
                yield flat[start:start+elements]
        else:
            tail = math.prod(part.shape[1:])
            if tail <= elements:
                rows = max(1, elements // max(1, tail))
                for start in range(0, part.shape[0], rows):
                    yield part[start:start+rows].contiguous().reshape(-1)
            else:
                for row in part:
                    yield from blocks(row)

    position = 0
    iterator = iter(blocks(value))
    while True:
        owner._check()
        source = None
        try:
            # A strided source may compact itself while advancing the block
            # iterator. Admit BEFORE next(), not after that allocation.
            with owner._ram(min(elements, value.numel()) * value.element_size() * 3 + 1024, "historical router control checksum tile"):
                try:
                    source = next(iterator)
                except StopIteration:
                    return
                block = source.to(device="cpu").contiguous()
                if block.numel() and block.stride(-1) != 1:
                    compact = torch.empty((block.numel(),), dtype=block.dtype, device="cpu")
                    compact.copy_(block)
                    block = compact
                digest.update(memoryview(block.view(torch.uint8).numpy()))
        finally:
            if source is not None and value.is_contiguous():
                release_router_tensor_chunk(value, position * value.element_size(), source.numel() * value.element_size())
        position += source.numel()


@dataclass(eq=False)
class _RouterBackingReceipt:
    file: _NativeFileReceipt
    lease: Any = None
    mapped: bool = False
    committed: bool = False
    release_acknowledged: bool = False
    retiring: bool = False


@dataclass
class _Backing:
    owner: Any
    name: str
    logical: int
    path: Optional[Path] = None
    mapping: Optional[mmap.mmap] = None
    lease: Any = None
    version: int = 0
    loaded: bool = True
    pointer: int = 0
    receipt: Optional[_RouterBackingReceipt] = None


class RouterStatePager:
    """Caller supplies residual budgets shared with core/activity, not extra RAM."""
    def __init__(self, directory: Path, *, hot_bytes: int, tile_bytes: int,
                 journal_ram_bytes: int, resource_policy=None, budget_provider=None,
                 cancelled: Optional[Callable[[], bool]] = None):
        parent = Path(directory)
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="router-session-", dir=str(parent)))
        self._directory_identity = _native_file_identity(self.directory.lstat())
        self.hot_bytes, self.tile_bytes = max(0, int(hot_bytes)), max(0, int(tile_bytes))
        self.journal_ram_bytes = max(0, int(journal_ram_bytes))
        self.policy, self.budget_provider, self.cancelled = resource_policy, budget_provider, cancelled
        self._entries: dict[tuple[int, str], _Backing] = {}
        self._mapped_entries: dict[int, _Backing] = {}
        self._heap_owned_bytes = 0
        self._lock = threading.RLock()
        self._active = 0
        self._closing = False
        self._closed = False
        self.mutation_revision = 0
        self._cleanup: dict[str, Any] = {}
        self._hot_ranges = OrderedDict()
        self._hot_page_bytes = 0
        self._mapping_handles = []
        self._retiring_backings: dict[Path, _RouterBackingReceipt] = {}
        self._journals = weakref.WeakSet()
        self._retiring_journals = set()

    @property
    def resource_policy(self):
        """Same writable policy binding as other native/activity pagers."""
        return self.policy

    @resource_policy.setter
    def resource_policy(self, value):
        self.policy = value

    def check(self):
        if self._closed or self._closing:
            raise RuntimeError("router state pager is closed")
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("router operation cancelled at an exact tile boundary")

    def ram(self, amount: int, operation: str):
        reserve = getattr(self.policy, "reserve_ram", None)
        if callable(reserve):
            return reserve(int(amount), operation)
        if self.policy is not None:
            status = self.policy.status(estimated_ram_bytes=int(amount))
            if status.get("memoryPressure"):
                raise NeuralStateResourcePause(operation + " paused before allocation", status)
        return nullcontext()

    def spill(self, amount: int, operation: str, path: Path, *, _bind_path=True):
        reserve = getattr(self.policy, "reserve_spill", None)
        if callable(reserve):
            lease = reserve(int(amount), operation)
            if _bind_path: lease.bind_path(path)
            return lease
        if self.policy is not None:
            self.policy.require_disk(int(amount), operation)
        return None

    @staticmethod
    def _mark(lease, amount):
        if hasattr(lease, "mark_allocated"):
            lease.mark_allocated(int(amount))

    def _register_entry(self, entry):
        key = (id(entry.owner), entry.name)
        prior = self._entries.get(key)
        if prior is not None and prior.path is None:
            self._heap_owned_bytes -= prior.logical
        self._entries[key] = entry
        if entry.path is None:
            self._heap_owned_bytes += entry.logical

    def _remove_entry(self, key):
        entry = self._entries.pop(key, None)
        if entry is not None and entry.path is None:
            self._heap_owned_bytes -= entry.logical
        return entry

    @contextmanager
    def construction(self, *, loading: bool = False):
        prior = set(self._entries)
        token = _CONSTRUCTION.set((self, bool(loading)))
        try:
            yield self
        except BaseException as error:
            for key in tuple(set(self._entries) - prior):
                entry = self._remove_entry(key)
                entry.owner._buffers[entry.name] = None
                self._retire_after_error(entry, error)
            raise
        finally:
            _CONSTRUCTION.reset(token)

    @contextmanager
    def operation(self, owner=None, *, validating=False):
        with self._lock:
            self.check()
            if owner is not None and getattr(owner, "_router_failed_journal", None) is not None:
                raise RuntimeError("router rollback was incomplete; reload its committed checkpoint")
            if owner is not None and not validating and any(not entry.loaded for entry in self._entries.values() if entry.owner is owner):
                raise RuntimeError("router used before its bounded checkpoint load completed")
            if not self._active and self.budget_provider is not None:
                budget = self.budget_provider(self.status())
                self.hot_bytes = max(0, int(budget["hotBytes"]))
                self.tile_bytes = max(0, int(budget["tileBytes"]))
                self.journal_ram_bytes = max(0, int(budget["journalRamBytes"]))
                self.cool_to_budget()
                self.warm_to_budget()
            self._active += 1
            try:
                yield self
            finally:
                self._active -= 1
                if not self._active:
                    self._observe_mutations()

    def allocate(self, owner, name: str, shape, dtype, *, fill, loading=False):
        self.check()
        if (id(owner), name) in self._entries:
            raise RuntimeError("router buffer is already registered with this pager")
        count = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        entry = _Backing(owner, name, count, loaded=not loading)
        self._register_entry(entry)
        try:
            value = None
            # The pending entry is already included in heap_bytes(). Do not
            # count its destination twice and spill a fitting hot matrix.
            if self.heap_bytes() <= self.hot_bytes:
                try:
                    with self.ram(count, "router resident " + name) as lease:
                        value = torch.empty(shape, dtype=dtype, device="cpu")
                        if not loading:
                            value.fill_(fill)
                        self._mark(lease, count)
                except NeuralStateResourcePause:
                    value = None
            if value is None:
                value = self._map(entry, shape, dtype)
                if not loading and fill != 0:
                    flat = value.reshape(-1)
                    step = max(1, min(TRANSFER_BYTES, self.tile_bytes // 8) // value.element_size())
                    for start in range(0, flat.numel(), step):
                        self.check()
                        flat[start:start + step].fill_(fill)
                        self.release_chunk(value, start * value.element_size(), min(step, flat.numel() - start) * value.element_size())
                # Sparse newly truncated pages already contain zero bytes.
            entry.version = int(value._version)
            return value
        except BaseException as error:
            self._remove_entry((id(owner), name))
            self._retire_after_error(entry, error)
            raise

    def _map(self, entry, shape, dtype):
        custody = _RouterBackingReceipt(_NativeFileReceipt(self.directory.absolute()))
        place = getattr(self.policy, "allocate_spill_file", None)
        purpose = "mutable router/control backing"
        lease = place(entry.logical, purpose, ".router-page", cancelled=self.check) if callable(place) else None
        placed = lease is not None
        if placed:
            path = lease.path
        else:
            info = self.directory.lstat()
            if not _native_no_link(info, directory=True) or _native_file_identity(info) != self._directory_identity:
                raise ValueError("router session directory identity changed before allocation")
            path = self.directory / (uuid.uuid4().hex + ".router-page")
            allocation_upper_bound = promised_bytes(entry.logical) + 65536
            reserve = getattr(self.policy, "reserve_spill", None)
            if callable(reserve): lease = reserve(allocation_upper_bound, purpose)
            elif self.policy is not None: self.policy.require_disk(allocation_upper_bound, purpose)
        custody.file.path, custody.lease = path.absolute(), lease
        mapping = None
        was_current_heap = False
        open_attempted = False
        try:
            if not placed and lease is not None: lease.bind_path(path)
            opener = getattr(lease, "open", None)
            open_attempted = True
            descriptor = opener() if callable(opener) else os.open(path,
                os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                custody.file.capture(descriptor)
                if not placed and custody.file.parent_identity != self._directory_identity:
                    custody.file.parent_identity = self._directory_identity  # No authority in a replacement directory.
                    raise ValueError("router session directory identity changed during allocation")
                try: os.ftruncate(descriptor, entry.logical)
                except BaseException as error:
                    try: custody.file.resized(descriptor, os.fstat(descriptor).st_size)
                    except BaseException as cleanup:
                        if not _keep_native_spill_stop(error, cleanup, self): raise cleanup from error
                    raise
                custody.file.resized(descriptor, entry.logical)
                mapping = mmap.mmap(descriptor, entry.logical, access=mmap.ACCESS_WRITE)
                if lease is not None:
                    weakref.finalize(mapping, self._mapped_backing_closed, weakref.ref(self), custody)
                    custody.mapped = True
            except BaseException as error:
                try: os.close(descriptor)
                except BaseException as cleanup:
                    if not _keep_native_spill_stop(error, cleanup, self): raise cleanup from error
                raise
            else: os.close(descriptor)
            self._require_backing(custody)
            if lease is not None:
                lease.commit(allocated_bytes(path, entry.logical), path=path, promised_bytes=promised_bytes(entry.logical), retain_open_backing=True)
                custody.committed = True
            self._require_backing(custody)
            value = torch.frombuffer(mapping, dtype=dtype).reshape(shape)
            was_current_heap = self._entries.get((id(entry.owner), entry.name)) is entry and entry.path is None
            if was_current_heap:
                self._heap_owned_bytes -= entry.logical
            entry.path, entry.mapping, entry.lease, entry.receipt = path, mapping, lease, custody
            entry.pointer = value.untyped_storage().data_ptr()
            self._mapped_entries[entry.pointer] = entry
            _MAPPED[value.untyped_storage().data_ptr()] = self
            self._mapping_handles.append((weakref.ref(mapping), entry.logical, path))
            return value
        except BaseException as error:
            if entry.pointer:
                _MAPPED.pop(entry.pointer, None)
                self._mapped_entries.pop(entry.pointer, None)
            if was_current_heap:
                self._heap_owned_bytes += entry.logical
            entry.path = entry.mapping = entry.lease = entry.receipt = None
            entry.pointer = 0
            # A returned descriptor is the only authority to remove a name.
            # Keep even an ambiguous failed opener without adopting its path.
            custody.file.unopened_lease_only = not open_attempted
            self._retiring_backings[custody.file.path] = custody
            try:
                self._finish_backing_retirement(custody)
                if custody.file.path in self._retiring_backings: error.retirement_owner = self
            except BaseException as cleanup:
                cleanup.retirement_owner = self
                if not _keep_native_spill_stop(error, cleanup, self): raise cleanup from error
            raise

    def heap_bytes(self):
        return self._heap_owned_bytes

    def release_chunk(self, value, start: int, count: int):
        pointer = value.untyped_storage().data_ptr()
        entry = self._mapped_entries.get(pointer)
        if entry is None:
            return
        granularity = mmap.ALLOCATIONGRANULARITY
        begin = max(0, start // granularity * granularity)
        end = min(entry.logical, math.ceil((start + count) / granularity) * granularity)
        if end <= begin:
            return
        entry.mapping.flush(begin, end - begin)
        self._require_backing(entry.receipt)
        refresh = getattr(entry.lease, "refresh_physical", None)
        if callable(refresh):
            refresh()
        for position in range(begin, end, granularity):
            length = min(granularity, entry.logical - position)
            key = (pointer, position)
            if key in self._hot_ranges:
                self._hot_ranges.move_to_end(key)
            else:
                self._hot_ranges[key] = (entry, length)
                self._hot_page_bytes += length + 128
        self._evict_hot(max(0, self.hot_bytes - self.heap_bytes()))

    def _evict_hot(self, budget):
        while self._hot_ranges and self._hot_page_bytes > budget:
            (_, position), (entry, length) = self._hot_ranges.popitem(last=False)
            self._hot_page_bytes -= length + 128
            if hasattr(entry.mapping, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                entry.mapping.madvise(mmap.MADV_DONTNEED, position, length)

    def release_tile(self, owner, r0, r1, c0, c1):
        for name in WEIGHTED_MATRIX_FIELDS:
            value = getattr(owner, name, None)
            if value is None:
                continue  # Read-only native migration fixtures predate strength bytes.
            a, b = (c0 // 4, (c1 + 3) // 4) if name == "_packed_weights" else (c0, c1)
            for row in range(r0, r1):
                self.release_chunk(value, (row * value.shape[1] + a) * value.element_size(), (b - a) * value.element_size())

    def finish_owner_load(self, owner, *, flush=True):
        for name in WEIGHTED_MATRIX_FIELDS:
            entry = self._entries.get((id(owner), name))
            if entry is not None:
                entry.loaded = True
                entry.version = int(getattr(owner, entry.name)._version)
        if flush:
            self.flush()

    def _observe_mutations(self):
        for entry in self._entries.values():
            value = getattr(entry.owner, entry.name, None)
            if value is None:
                continue
            version = int(value._version)
            if version != entry.version:
                self.mutation_revision += 1
                entry.version = version

    def flush(self):
        self._observe_mutations()
        for entry in self._entries.values():
            self._flush_backing(entry)

    def _flush_backing(self, entry, *, closing=False):
        if entry.mapping is None: return
        # mmap.flush still targets the actual open descriptor. Quota uses a
        # pathname, so a lost name must not rebind it to a replacement inode.
        entry.mapping.flush()
        if not entry.receipt.file.current():
            if closing: return
            raise ValueError("router backing lost its original named file")
        if entry.lease is not None:
            entry.lease.commit(allocated_bytes(entry.path, entry.logical), path=entry.path,
                promised_bytes=promised_bytes(entry.logical), retain_open_backing=True)

    def cool_to_budget(self):
        if self._active:
            return
        self._observe_mutations()
        for entry in tuple(self._entries.values()):
            if self.heap_bytes() <= self.hot_bytes:
                break
            if entry.path is not None or not entry.loaded:
                continue
            source = getattr(entry.owner, entry.name)
            pending = _Backing(entry.owner, entry.name, entry.logical, loaded=entry.loaded)
            target = self._map(pending, tuple(source.shape), source.dtype)
            self._register_entry(pending)
            try:
                step = max(1, min(TRANSFER_BYTES, self.tile_bytes // 8) // source.element_size())
                for start in range(0, source.numel(), step):
                    self.check()
                    target.reshape(-1)[start:start + step].copy_(source.reshape(-1)[start:start + step])
                    self.release_chunk(target, start * source.element_size(), min(step, source.numel() - start) * source.element_size())
                    # The old heap destination is still live until publication.
                    # Do not retain an additional mmap hot working set here.
                    self._evict_hot(0)
            except BaseException as error:
                self._register_entry(entry)
                self._retire_after_error(pending, error)
                raise
            entry.owner._buffers[entry.name] = target
            pending.version = int(target._version)
        self._evict_hot(max(0, self.hot_bytes - self.heap_bytes()))

    def warm_to_budget(self):
        """Recover fitting hot controls at a quiescent, admitted boundary."""
        if self._active:
            return
        self._observe_mutations()
        for entry in tuple(self._entries.values()):
            if entry.path is None or not entry.loaded or self.heap_bytes() + entry.logical > self.hot_bytes:
                continue
            self._evict_hot(0)
            source = getattr(entry.owner, entry.name)
            try:
                with self.ram(entry.logical, "recover hot router " + entry.name) as lease:
                    target = torch.empty_like(source, device="cpu")
                    step = max(1, min(TRANSFER_BYTES, self.tile_bytes // 8) // source.element_size())
                    for start in range(0, source.numel(), step):
                        self.check()
                        target.reshape(-1)[start:start + step].copy_(source.reshape(-1)[start:start + step])
                        self.release_chunk(source, start * source.element_size(), min(step, source.numel() - start) * source.element_size())
                        self._evict_hot(0)
                    self._mark(lease, entry.logical)
            except NeuralStateResourcePause:
                continue
            replacement = _Backing(entry.owner, entry.name, entry.logical, loaded=True,
                                   version=int(target._version))
            entry.owner._buffers[entry.name] = target
            self._register_entry(replacement)
            self._retire(entry)

    def release_owner(self, owner):
        """Retire an exact replaced population only after all jobs quiesce."""
        with self._lock:
            if self._active or self._closing:
                raise RuntimeError("router owner retirement requires all operations to finish")
            for name in WEIGHTED_MATRIX_FIELDS:
                entry = self._remove_entry((id(owner), name))
                if entry is not None:
                    owner._buffers[entry.name] = None
                    self._retire(entry)

    def discard_unpublished_owner(self, owner):
        """Unwind only a newly staged sparse block under the operation lock.

        Existing owners may not be retired during an update. A sparse update
        marks its newly allocated block unpublished until its transaction
        commits; failed admission can therefore retire it without touching a
        previously learned connection or another operation's tensor exports.
        """
        with self._lock:
            if not getattr(owner, "_router_unpublished", False):
                raise RuntimeError("only an unpublished router block may be discarded during an operation")
            for name in WEIGHTED_MATRIX_FIELDS:
                entry = self._remove_entry((id(owner), name))
                if entry is not None:
                    owner._buffers[name] = None
                    self._retire(entry)

    def status(self):
        self._mapping_handles = [handle for handle in self._mapping_handles if handle[0]() is not None]
        allocated = unknown = 0
        for entry in self._entries.values():
            if entry.path is None: continue
            try: info = entry.path.lstat()
            except OSError: info = None
            if info is None or not entry.receipt.file.matches(info): unknown += entry.logical
            else: allocated += max(0, int(info.st_blocks) * 512) if hasattr(info, "st_blocks") else entry.logical
        cleanup = dict(self._cleanup)
        if self._retiring_backings:
            cleanup["pendingMappedBackingRetirements"] = len(self._retiring_backings)
            held = [str(path) for path, custody in self._retiring_backings.items() if not custody.file.unlinked]
            if held: cleanup["osHeldFiles"] = list(dict.fromkeys([*cleanup.get("osHeldFiles", ()), *held]))
        if self._retiring_journals:
            cleanup["pendingJournalRetirements"] = len(self._retiring_journals)
            held = sorted(str(journal.path) for journal in self._retiring_journals
                if journal.path is not None and not journal._receipt.unlinked)
            if held: cleanup["osHeldFiles"] = list(dict.fromkeys([*cleanup.get("osHeldFiles", ()), *held]))
        return {"mode": "ram-first-tiled-router-mutable-controls", "cpuHeapBytes": self.heap_bytes(),
                "registeredFieldOwners": len({key[0] for key in self._entries}),
                "registeredStateBytes": sum(entry.logical for entry in self._entries.values()),
                "mappedLogicalBytes": sum(entry.logical for entry in self._entries.values() if entry.path),
                "mappedAllocatedBytes": allocated, "mappedUnknownBackingLogicalBytes": unknown,
                "mappedPromisedBytes": sum(promised_bytes(entry.logical) for entry in self._entries.values() if entry.path),
                "tileBytes": self.tile_bytes, "journalRamBytes": self.journal_ram_bytes,
                "mappedHotRetainedBytesEstimate": self._hot_page_bytes,
                "mappedHotResidencyIsOsHint": True,
                "mappedBytesStillReferencedAfterClose": sum(size for ref, size, _ in self._mapping_handles if self._closed and ref() is not None),
                "hotTargetBytes": self.hot_bytes, "activeOperations": self._active,
                "rollbackJournalBytes": sum(journal.bytes_written for journal in self._journals),
                "rollbackFailureRetained": any(journal.rollback_failed for journal in self._journals),
                "checkpointWritableMapped": False, "closed": self._closed, "cleanup": cleanup}

    @staticmethod
    def _require_backing(custody):
        if custody is None or not custody.file.current():
            raise ValueError("router backing lost its original named file")

    def _finish_backing_retirement(self, custody):
        receipt, lease = custody.file, custody.lease
        if self._retiring_backings.get(receipt.path) is not custody or custody.retiring: return False
        custody.retiring = True
        try:
            if receipt.unopened_lease_only:
                release = getattr(lease, "release_unopened_spill", None)
                if lease is not None and (not callable(release) or release(receipt.path) is not True): return False
            else:
                owns = getattr(lease, "owns_path", None)
                if not receipt.unlinked and callable(owns):
                    try:
                        if not owns(receipt.path): return False
                    except InterruptedError: raise
                    except (OSError, ValueError): return False
                if not receipt.unlink(): return False
                if custody.mapped and not receipt.mapping_closed and not custody.committed:
                    return True  # Failed or unacknowledged commit: hold the exact promise until the mmap dies.
                if custody.mapped and receipt.mapping_closed and not receipt.backing_acknowledged:
                    closed = getattr(lease, "backing_closed", None)
                    if callable(closed): closed()
                    receipt.backing_acknowledged = True
                if lease is not None and not custody.release_acknowledged:
                    lease.release()
                    custody.release_acknowledged = True
                if custody.mapped and not receipt.backing_acknowledged:
                    return True  # Positively unlinked; its live mapping still owns the charge.
            self._retiring_backings.pop(receipt.path)
            if not self._retiring_backings: self._cleanup.pop("mappedBackingRetirementError", None)
            return True
        finally:
            custody.retiring = False

    @staticmethod
    def _mapped_backing_closed(pager_ref, custody):
        receipt = custody.file
        receipt.mapping_closed = True
        # Losing the mmap is not proof that an externally moved file is gone.
        if not receipt.unlinked: return
        pager = pager_ref()
        if pager is None:
            closed = getattr(custody.lease, "backing_closed", None)
            if callable(closed): closed()
            return
        with pager._lock:
            try: pager._finish_backing_retirement(custody)
            except Exception as error:
                # The original receipt survives for a subsequent close().
                pager._cleanup["mappedBackingRetirementError"] = type(error).__name__

    def _retire(self, entry):
        if entry.pointer:
            _MAPPED.pop(entry.pointer, None)
            self._mapped_entries.pop(entry.pointer, None)
        if entry.pointer:
            for position in range(0, entry.logical, mmap.ALLOCATIONGRANULARITY):
                cached = self._hot_ranges.pop((entry.pointer, position), None)
                if cached is not None:
                    self._hot_page_bytes -= cached[1] + 128
        if entry.receipt is not None:
            self._retiring_backings[entry.receipt.file.path] = entry.receipt
            self._finish_backing_retirement(entry.receipt)
        # Tensor exports keep their mmap alive. Never force-close it.

    def _retire_after_error(self, entry, error):
        try: self._retire(entry)
        except BaseException as cleanup:
            cleanup.retirement_owner = self
            if not _keep_native_spill_stop(error, cleanup, self): raise cleanup from error

    def close(self):
        with self._lock:
            if self._active or self._closing:
                raise RuntimeError("router cleanup requires all operations to finish")
            self._closing = True
            try:
                for custody in tuple(self._retiring_backings.values()):
                    self._finish_backing_retirement(custody)
                self._observe_mutations()
                for entry in self._entries.values():
                    self._flush_backing(entry, closing=True)
                for journal in tuple(self._journals):
                    journal.discard_after_quiescence()
                for key in tuple(self._entries):
                    entry = self._remove_entry(key)
                    entry.owner._buffers[entry.name] = None
                    self._retire(entry)
                    # Do not count the last close-loop local as an export.
                    del entry
                self._mapped_entries.clear()
                self._hot_ranges.clear(); self._hot_page_bytes = 0
                self._closed = True
                try:
                    info = self.directory.lstat()
                    if not _native_no_link(info, directory=True) or _native_file_identity(info) != self._directory_identity:
                        raise OSError("router session directory identity changed")
                    self.directory.rmdir()
                except FileNotFoundError:
                    self._cleanup.pop("sessionDirectoryRetained", None)
                except OSError:
                    self._cleanup["sessionDirectoryRetained"] = str(self.directory)
                else:
                    self._cleanup.pop("sessionDirectoryRetained", None)
                return self.status()
            finally:
                self._closing = False


class RouterMutationJournal:
    """Bounded old-byte blocks, RAM-first and sparse dirty-tile disk fallback."""
    def __init__(self, owner, pager: Optional[RouterStatePager], *, ram_bytes: int):
        from .operation_auto_registry import PRIVATE_OPERATION
        if PRIVATE_OPERATION.get(): raise RuntimeError("private native Auto cannot journal a recurrent learned write")
        from .parameter_diagnostics import active_diagnostic_scopes
        self._diagnostic_scopes = active_diagnostic_scopes()
        self.owner, self.pager, self.ram_limit = owner, pager, max(0, int(ram_bytes))
        self.records = []
        self.ram_used = 0
        self.path = None
        self.file = None
        self._receipt = None
        self._opening_started = False
        self._anchor_lease = None
        self._retiring = self._closing_requested = self._closed = False
        self.last_lease = None
        self.failed_lease = None
        self.bytes_written = 0
        self.rollback_failed = False
        if pager is not None:
            pager._journals.add(self)

    def _resolve(self, name):
        # Sparse blocks use their registered, stable module path. Resolve the
        # current buffer on replay instead of retaining an old heap/mmap alias.
        if "." in name:
            path, field = name.rsplit(".", 1)
            return getattr(self.owner.get_submodule(path), field)
        return getattr(self.owner, name)

    def _capture(self, name, r0, r1, c0=None, c1=None):
        source = self._resolve(name)
        view = source.reshape(1) if source.ndim == 0 else source[r0:r1] if c0 is None else source[r0:r1, c0:c1]
        amount = view.numel() * view.element_size() + 256
        if self.pager is not None and amount > self.pager.tile_bytes + 256:
            raise NeuralStateResourcePause("router before-image requires a bounded tile", {"requiredBytes": amount})
        if self.pager is not None:
            lease = self.pager.ram(amount, "router rollback old bytes")
        else:
            lease = nullcontext()
        with lease as claim:
            before = view.detach().to(device="cpu", copy=True).contiguous()
            record = (name, r0, r1, c0, c1, before)
            if self.path is None and self.ram_used + amount <= self.ram_limit:
                self.records.append(record); self.ram_used += amount
                RouterStatePager._mark(claim, before.numel() * before.element_size())
            else:
                if self.pager is None:
                    raise NeuralStateResourcePause("router rollback exceeds bounded RAM without designated spill", {"requiredBytes": amount})
                self._ensure_file()
                for pending in self.records:
                    self._append(pending)
                self.records.clear(); self.ram_used = 0
                self._append(record)

    def capture(self, name, r0=0, r1=1, c0=None, c1=None):
        if self._closing_requested or self.failed_lease is not None or self.rollback_failed:
            raise RuntimeError("router rollback capture cannot replace a closed or failed journal")
        return self._capture(name, r0, r1, c0, c1)

    def _ensure_file(self):
        if self.path is None:
            path = (self.pager.directory / (uuid.uuid4().hex + ".rollback")).absolute()
            self.path, self._receipt = path, _NativeFileReceipt(path)

    def _require_original(self):
        if self._receipt.parent_identity != self.pager._directory_identity or not self._receipt.current():
            raise ValueError("router rollback lost its original named backing")

    def _open_backing(self):
        descriptor = None
        try:
            with _native_parent(self.path) as (parent, identity):
                if identity != self.pager._directory_identity:
                    raise ValueError("router rollback lost its original parent before open")
                self._opening_started = True
                flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
                try:
                    descriptor = (os.open(self.path.name, flags, 0o600, dir_fd=parent)
                                  if parent is not None else os.open(self.path, flags, 0o600))
                except FileExistsError:
                    self._opening_started = False  # The exclusive opener did not create this name.
                    raise
            self._receipt.capture(descriptor)
            if self._receipt.parent_identity != self.pager._directory_identity:
                raise ValueError("router rollback parent changed during open")
            self.file = os.fdopen(descriptor, "w+b", buffering=0)
            descriptor = None  # The original open file object owns it now.
        finally:
            if descriptor is not None: os.close(descriptor)

    @staticmethod
    def _native_lease(claim):
        if type(claim) is _POLICY_RESOURCE_LEASE_NATIVE_CLASS: claim = claim._lease
        return claim if type(claim) is SharedAllocationLease else None

    def _append(self, record):
        name, r0, r1, c0, c1, value = record
        header = json.dumps([name, r0, r1, c0, c1, list(value.shape), str(value.dtype)], separators=(",", ":")).encode()
        payload = memoryview(value.reshape(-1).view(torch.uint8).numpy())
        body_size = 4 + len(header) + len(payload) + 32 + 8
        if self.file is not None:
            self._require_original()
            old_size = self.file.seek(0, os.SEEK_END)
            if old_size != self._receipt.size: raise ValueError("router rollback backing extent changed")
        else:
            old_size = 0
        self.failed_lease = claim = self.pager.spill(body_size + 65536, "router dirty-tile rollback", self.path,
            _bind_path=False)
        writing = False
        try:
            if claim is not None: claim.bind_path(self.path)
            if self.file is None: self._open_backing()
            self._require_original()
            digest = hashlib.sha256(header); digest.update(payload)
            writing = True
            for block in (struct.pack("<I", len(header)), header, payload,
                          digest.digest(), struct.pack("<Q", body_size)):
                remaining = memoryview(block)
                while remaining:
                    written = self.file.write(remaining)
                    if written is None or written <= 0:
                        raise OSError("router rollback old-byte write was incomplete")
                    remaining = remaining[written:]
            self._receipt.resized(self.file.fileno(), old_size + body_size)
            if claim is not None:
                if self._native_lease(claim) is not None:
                    # Keep one held anchor for the original inode, even if
                    # its name disappears. Later append rows remain non-held
                    # and the ledger continues superseding them as before.
                    if self._anchor_lease is None: self._anchor_lease = claim
                    claim.commit(path=self.path, retain_open_backing=claim is self._anchor_lease,
                        _expected_file=self._receipt)
                else:
                    self._require_original()
                    info = os.fstat(self.file.fileno())
                    actual = int(info.st_blocks) * 512 if hasattr(info, "st_blocks") else info.st_size
                    claim.commit(actual, path=self.path)
            self._require_original()
            if claim is not None:
                self.last_lease = claim
            self.bytes_written += body_size
            self.failed_lease = None
        except BaseException as error:
            if writing:
                try:
                    self.file.truncate(old_size)
                    self._receipt.resized(self.file.fileno(), old_size)
                except BaseException as cleanup:
                    self.rollback_failed = True
                    cleanup.retirement_owner = self
                    if not _keep_native_spill_stop(error, cleanup, self): raise cleanup from error
            raise

    def _restore(self, record):
        name, r0, r1, c0, c1, value = record
        target = self._resolve(name)
        view = target.reshape(1) if target.ndim == 0 else target[r0:r1] if c0 is None else target[r0:r1, c0:c1]
        if view.shape != value.shape or view.dtype != value.dtype:
            raise RuntimeError("router rollback target geometry changed")
        if target.dtype == torch.uint8:
            from .parameter_diagnostics import packed_diagnostic_restore
            module = self.owner.get_submodule(name.rsplit(".", 1)[0]) if "." in name else self.owner
            if target.ndim == 2 and c0 is not None:
                for row in range(r0, r1):
                    piece = value[row-r0].reshape(-1)
                    with packed_diagnostic_restore(module, target, piece,
                            start=row*target.shape[1]+c0, captured_scopes=self._diagnostic_scopes):
                        target[row, c0:c1].copy_(piece.to(target.device))
            else:
                start = 0 if target.ndim == 0 else r0 * math.prod(target.shape[1:])
                with packed_diagnostic_restore(module, target, value.reshape(-1),
                        start=start, captured_scopes=self._diagnostic_scopes):
                    view.copy_(value.to(device=view.device))
        else:
            view.copy_(value.to(device=view.device))

    @torch.no_grad()
    def rollback(self):
        try:
            for record in reversed(self.records):
                self._restore(record)
            if self.file is not None:
                end = self.file.seek(0, os.SEEK_END)
                dtypes = {str(value): value for value in (torch.uint8, torch.int16, torch.float32, torch.int64)}
                while end:
                    self.file.seek(end - 8); size = struct.unpack("<Q", self.file.read(8))[0]
                    start = end - size
                    maximum = (self.pager.tile_bytes if self.pager is not None else self.ram_limit) + 4096
                    if start < 0 or size < 44 or size > maximum:
                        raise ValueError("router rollback record is truncated")
                    self.file.seek(start); header_size = struct.unpack("<I", self.file.read(4))[0]
                    if header_size > 4096 or header_size > size - 44:
                        raise ValueError("router rollback header is invalid")
                    header = self.file.read(header_size); descriptor = json.loads(header)
                    payload_size = size - 4 - header_size - 32 - 8
                    payload = bytearray(self.file.read(payload_size)); digest = self.file.read(32)
                    proof = hashlib.sha256(header); proof.update(payload)
                    if len(payload) != payload_size or proof.digest() != digest:
                        raise ValueError("router rollback old-byte checksum mismatch")
                    name, r0, r1, c0, c1, shape, dtype = descriptor
                    value = torch.frombuffer(payload, dtype=dtypes[dtype]).reshape(shape)
                    self._restore((name, r0, r1, c0, c1, value)); end = start
        except BaseException:
            self.rollback_failed = True
            raise

    def close(self):
        self._closing_requested = True
        if self.rollback_failed:
            self.owner._router_failed_journal = self
            return
        if self._closed or self._retiring: return
        enclosing = sys.exc_info()[1]
        self._retiring = True
        try:
            if self.pager is not None and self._receipt is not None:
                self.pager._retiring_journals.add(self)
            self._finish_close()
        except BaseException as cleanup:
            cleanup.retirement_owner = self
            if not _keep_native_spill_stop(enclosing, cleanup, self): raise
        finally:
            self._retiring = False

    @staticmethod
    def _lease_row(native):
        with native.ledger._transaction() as db:
            return db.execute("SELECT state,identity,path FROM leases WHERE token=? AND kind='spill'",
                (native.token,)).fetchone()

    def _retire_claim(self, claim):
        native = self._native_lease(claim)
        if claim is self.failed_lease:
            unopened = getattr(claim, "release_unopened_spill", None)
            if callable(unopened) and unopened(self.path) is True: return True
            if native is not None:
                # A lost commit ACK may have allocated the original token.
                # Do not run release() on an unverified pending row: that
                # would adopt an independently created replacement.
                row = self._lease_row(native)
                if row is None: return True
                if row != ("allocated", "%d:%d" % self._receipt.identity[:2], str(self.path)): return False
        if claim is self._anchor_lease:
            claim.backing_closed()
            return native is None or self._lease_row(native) is None
        claim.release()
        return True

    def _finish_close(self):
        self.records.clear()
        if self.file is not None:
            self.file.close(); self.file = None
        if self._receipt is not None:
            if self._receipt.identity is None:
                if self._opening_started: return  # No create proof; never adopt/retire this name.
                if self.failed_lease is not None:
                    release = getattr(self.failed_lease, "release_unopened_spill", None)
                    if not callable(release) or release(self.path) is not True: return
                    self.failed_lease = None
            elif self._receipt.parent_identity != self.pager._directory_identity or not self._receipt.unlink():
                return
            for name in ("failed_lease", "last_lease", "_anchor_lease"):
                claim = getattr(self, name)
                if claim is None: continue
                if not self._retire_claim(claim): return
                for alias in ("failed_lease", "last_lease", "_anchor_lease"):
                    if getattr(self, alias) is claim: setattr(self, alias, None)
        self.bytes_written = 0
        self._closed = True
        if self.pager is not None: self.pager._retiring_journals.discard(self)

    def discard_after_quiescence(self):
        if self.pager is None or self.pager._active:
            raise RuntimeError("failed router journal disposal requires shutdown quiescence")
        if self.rollback_failed:
            self.pager._cleanup["failedRollbackStateDiscardedDuringClose"] = True
        self.rollback_failed = False
        self.close()
        if self._closed and getattr(self.owner, "_router_failed_journal", None) is self:
            del self.owner._router_failed_journal


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
