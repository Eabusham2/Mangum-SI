"""Paired append into two already-paid, exclusive, cold KV extents.

An interrupted write changes only the uncommitted suffix. Neither cursor,
page hash nor native quota changes until both original files are verified.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os

import torch

from .native_core_paging import _native_file_identity, _native_parent
from .paged_read_session import activity_file_identity
from .drive_pool import DrivePoolManager, PlacedSpillLease
from .offload import NeuralStateResourcePause, _PolicyResourceLease
from .shared_resource_ledger import SharedAllocationLease, SharedQuotaPause, SharedResourceLedger
from .cold_kv_pair import (_current_policy, _fragment_admission_receipt, _observer, _ordinary_fragment_ledger,
    _qualified_runtime, _quiet)
from .operation_auto_registry import PRIVATE_OPERATION
from .regional_execution import _ACTIVE_REGIONAL
from . import working_attention_paging as _paging


_TRANSFER = "fixed KV tail transfer"
_SCRATCH = _paging._saved_activity_scratch
_SCRATCH_BODY = _SCRATCH.__wrapped__
_SCRATCH_CODES = _SCRATCH.__code__, _SCRATCH_BODY.__code__
_SCRATCH_ADDRESSES = tuple(map(id, _SCRATCH_CODES))
_TRANSFER_METHODS = tuple((owner, name, fn, body, code, unwrapped, id(code), id(unwrapped))
    for owner, names in ((SharedResourceLedger, ("release", "_transaction")),
        (_PolicyResourceLease, ("__enter__", "__exit__", "release", "_call")),
        (SharedAllocationLease, ("__exit__", "release")))
    for name in names for fn in (getattr(owner, name),) for body in (getattr(fn, "__wrapped__", fn),)
    for code, unwrapped in ((fn.__code__, body.__code__),))
_TENSOR_TRANSFER = tuple((name, getattr(torch.Tensor, name)) for name in (
    "narrow", "movedim", "detach", "contiguous", "reshape", "view", "numpy"))


class _PairedScratch:
    """One original local RAM promise, consumed by two sequential transfers."""
    def __init__(self, pager, left, right):
        self.pager, self.policy, self.left, self.right = pager, pager.resource_policy, left, right
        self.ledger, self.owner = self.policy._shared_ledger_instance, self.policy.shared_resource_owner_id
        self.amount = left.new_size * 3
        self.lease, self.pending, self.error, self.receipt = None, False, None, None
        self._retirement_next, self._retirement_pending = None, False

    def current(self):
        pager, policy, lease = self.pager, self.policy, self.lease
        return (pager.resource_policy is policy and policy._shared_ledger_instance is self.ledger
            and policy.shared_resource_owner_id == self.owner and pager._deferred_activity_readers is None
            and _paging._saved_activity_scratch is _SCRATCH and _SCRATCH.__wrapped__ is _SCRATCH_BODY
            and _observer.matches(_SCRATCH, _SCRATCH_ADDRESSES[0]) and _observer.matches(_SCRATCH_BODY, _SCRATCH_ADDRESSES[1])
            and not _ACTIVE_REGIONAL.get() and not PRIVATE_OPERATION.get() and not pager._in_best_work_trial()
            and _current_policy(policy) and _ordinary_fragment_ledger(policy) and _quiet()
            and pager.compute_device.type == "cpu"
            and "_copy" not in vars(pager)
            and all(getattr(owner, name) is fn and _observer.matches(fn, code) and _observer.matches(body, unwrapped)
                for owner, name, fn, body, _code, code, _unwrapped, unwrapped in _paging._COLD_PAIR_COPY)
            and all(globals().get(name) is fn and _observer.matches(fn, code)
                for name, fn, _code, code in _TRANSFER_INPUTS)
            and all(getattr(torch.Tensor, name) is fn for name, fn in _TENSOR_TRANSFER)
            and all(getattr(owner, name) is fn and _observer.matches(fn, code) and _observer.matches(body, unwrapped)
                for owner, name, fn, body, _code, _unwrapped, code, unwrapped in _TRANSFER_METHODS)
            and all(name not in vars(self.ledger) for name in ("release", "_transaction"))
            and (lease is None or type(lease) is _PolicyResourceLease and type(lease._lease) is SharedAllocationLease
                and lease._lease.ledger is self.ledger and lease._lease.kind == "ram" and not lease._lease.allocated
                and all("release" not in vars(item) for item in (lease, lease._lease))))

    def recover(self):
        if self.receipt is None: return False
        kind, original = self.receipt
        if kind == "before-ledger":
            self.pending = False
            return original
        if kind == "atomic-quota":
            with original.ledger._transaction() as db:
                issued = db.execute("SELECT 1 FROM leases WHERE token=?", (original.token,)).fetchone()
            if issued is None:
                self.pending = False
                return True
        self.lease, self.pending = original, False
        return False

    def acquire(self):
        self.pending = True
        try:
            self.lease = self.policy.reserve_ram(self.amount, _TRANSFER, _optional_coalesced=True)
            self.pending = False
            return True
        except BaseException as error:
            self.error = error
            try:
                self.receipt = _fragment_admission_receipt(self, error, _TRANSFER)
                if self.recover(): return False
            except BaseException as proof:
                error.fixed_tail_scratch_proof_error = proof
            raise

    def close_activity_files(self):
        if self.pending:
            self.recover()
            if self.pending:
                raise RuntimeError("fixed KV scratch awaits the original admission acknowledgement") from self.error
        if self.lease is not None:
            self.lease.release()
            self.lease = None

    def retire(self, error=None):
        if self._retirement_pending: return
        try: self.close_activity_files()
        except BaseException as cleanup:
            self.pager._defer_activity_reader(self)
            operation = cleanup if error is None else error
            if error is not None and error is not cleanup and getattr(error, "cleanup_error", None) is None:
                error.cleanup_error = cleanup
            if getattr(operation, "retirement_owner", None) is None:
                operation.retirement_owner = self.pager
            if error is None: raise

    @contextmanager
    def transfer(self, plan):
        pager = self.pager
        # A late observer, changed owner, or refused K grant uses the old
        # context manager, including its original late reserve lookup.
        if not self.current() or plan is self.right and self.lease is None:
            self.retire()
            with _paging._saved_activity_scratch(pager, self.amount, _TRANSFER): yield
            return
        pager.admit_compute(self.amount, _TRANSFER, device=torch.device("cpu"))
        use = self.current()
        if use and plan is self.left:
            use = self.acquire()
        elif use:
            # The pending exact peak is already in this real fresh sample;
            # the host free-space side still includes the next scratch size.
            fresh = self.policy.status(estimated_ram_bytes=0, fresh_memory_sample=True)
            available, reserve = fresh.get("availableMemoryBytes"), fresh.get("ramReserveBytes")
            use = (not fresh.get("memoryPressure") and type(available) is int and type(reserve) is int
                and available - self.amount > reserve)
        if not use or not self.current():
            self.retire()
            # We already passed the ordinary compute check at its old site.
            reserve = getattr(pager.resource_policy, "reserve_ram", None)
            if callable(reserve):
                with reserve(self.amount, _TRANSFER): yield
            else:
                yield
            return
        original = None
        try:
            yield
        except BaseException as error:
            original = error
            raise
        finally:
            if original is not None or plan is self.right or not self.current():
                self.retire(original)


def _cursor_state(sequence, page):
    return (id(sequence.pages), len(sequence.pages), sequence.pages[-1], id(sequence.ends), len(sequence.ends),
        sequence.ends[-1], tuple(sequence._shape), page.shape, page.size, page.digest, page.references,
        page.path, page.capacity, page.allocated_size, id(page.backing), id(page.quota_lease))


@dataclass
class _Append:
    sequence: object
    page: object
    tensor: torch.Tensor
    count: int
    page_tokens: int
    new_page_shape: tuple
    new_size: int
    new_length: int
    original: tuple
    digest: str | None = None
    stamp: tuple | None = None


def _live_placed_pool(pager, lease):
    policy = pager.resource_policy
    manager = policy.device_resources
    pool = lease.manager
    return (pool if manager is not None and type(pool) is DrivePoolManager and manager._drive_pool is pool
            and pool.policy is policy and pool.settings == manager.settings else None)


def _plan(pager, sequence, tensor):
    from .working_attention_paging import PagedTensorSequence

    if (type(sequence) is not PagedTensorSequence or sequence.pager is not pager or sequence._closed
            or getattr(sequence, "_close_pending", False)
            or not sequence._fixed_tail or sequence._fixed_writer or not sequence.pages or not sequence.ends
            or getattr(sequence, "_tail_retirement_pending", False) or getattr(sequence, "_unretired_staged", None)
            or type(tensor) is not torch.Tensor or tensor.device.type not in ("cpu", pager.compute_device.type)
            or tensor.dtype != sequence.dtype
            or tensor.ndim != len(sequence._shape)):
        return None
    axis = sequence.axis
    if any(size != sequence._shape[index] for index, size in enumerate(tensor.shape) if index != axis):
        return None
    identifier = sequence.pages[-1]
    page = pager._pages.get(identifier)
    if (page is None or page.tensor is not None or page.capacity is None or not 0 < page.size < page.capacity
            or page.dtype != tensor.dtype or page.allocated_size != page.capacity
            or page.references != 1 or page.retiring or page.unlink_confirmed
            or identifier in pager._fixed_write_pins or identifier in pager._migration_pins
            or getattr(pager, "_fixed_read_pins", {}).get(identifier) or page.digest is None):
        return None
    backing = page.backing
    if (backing is None or not backing.finished or not backing.held
            or backing.native_lease is None or page.quota_lease is not backing.quota or page.path != backing.receipt.path
            or backing.receipt.size != page.capacity):
        return None
    if backing.placed_open is not None:
        if (type(backing.quota) is not PlacedSpillLease or backing.quota.quota is not backing.native_lease
                or _live_placed_pool(pager, backing.quota) is None):
            return None
    else:
        manager = pager.resource_policy.device_resources
        if page.path.parent != pager.directory or (manager is not None and manager.settings["storageDirectories"]):
            return None  # Do not prefer an old local tail over a newly selected drive.
    count = int(tensor.shape[axis])
    add = tensor.numel() * tensor.element_size()
    if count < 1 or not 0 < add <= page.capacity - page.size or not page.shape or page.shape[0] < 1:
        return None
    per = add // count
    tail_shape = (*tensor.shape[:axis], *tensor.shape[axis + 1:])
    if per * page.shape[0] != page.size or tail_shape != page.shape[1:]:
        return None
    start = sequence.ends[-2] if len(sequence.ends) > 1 else 0
    if sequence.length != sequence.ends[-1] or sequence.length - start != page.shape[0]:
        return None
    page_tokens = min(pager.page_tokens, max(1, pager.device_tile_budget_bytes // max(1, 4 * per)))
    if page.shape[0] + count > page_tokens:
        return None
    return _Append(sequence, page, tensor, count, page_tokens, (page.shape[0] + count, *page.shape[1:]),
        page.size + add, sequence.length + count, _cursor_state(sequence, page))


def _require_plan(pager, plan):
    page = plan.page
    if (not pager._supports_fixed_kv_tail() or pager._pages.get(page.identifier) is not page or not plan.sequence._fixed_writer
            or plan.tensor.device.type not in ("cpu", pager.compute_device.type)
            or page.identifier not in pager._fixed_write_pins or page.tensor is not None
            or getattr(pager, "_fixed_read_pins", {}).get(page.identifier)
            or _cursor_state(plan.sequence, page) != plan.original or not page.backing.receipt.current()):
        raise ValueError("fixed KV tail changed during its paired append")


def _require_charge(pager, page, *, write_bytes=0):
    lease = page.backing.native_lease
    policy = pager.resource_policy
    if lease.ledger is not policy._shared_ledger_instance:
        raise ValueError("fixed KV tail lost its original resource ledger")
    identity = "%d:%d" % page.backing.receipt.identity[:2]
    manager = policy.device_resources
    if page.backing.placed_open is not None:
        placed = page.backing.quota
        drive_pool = _live_placed_pool(pager, placed)
        if drive_pool is None:
            raise NeuralStateResourcePause("fixed KV tail lost its live selected-drive manager", {"recoverable": True})
        try:
            drive_pool.require_fixed_extent(placed, page.capacity, identity, write_bytes)
        except SharedQuotaPause as error:
            raise NeuralStateResourcePause(str(error), {**error.status, "recoverable": True}) from error
        return
    if manager is not None and manager.settings["storageDirectories"]:
        raise NeuralStateResourcePause("fixed KV tail cannot reuse local storage after a drive selection", {"recoverable": True})
    with lease.ledger._transaction() as db:
        row = db.execute("SELECT l.state,l.identity,l.held,f.bytes,f.physical,l.owner,l.pid,l.session,l.path,l.pool_id FROM leases l "
            "JOIN files f ON f.identity=l.identity WHERE l.token=? AND l.kind='spill'", (lease.token,)).fetchone()
        if row != ("allocated", identity, 1, page.capacity, page.capacity, policy.shared_resource_owner_id,
                lease.ledger.pid, lease.ledger.session, str(page.path), None):
            raise ValueError("fixed KV tail has no original paid physical extent")
        status = lease.ledger._status(db)
        if status["physicalSpillUsageBytes"] + status["pendingSpillBytes"] > status["largestConfiguredPoolBytes"]:
            raise NeuralStateResourcePause("fixed KV tail exceeds the current shared spill allocation", status)


def _physical(page, stat):
    receipt = page.backing.receipt
    if not receipt.matches(stat) or getattr(stat, "st_blocks", -1) * 512 != page.capacity:
        raise OSError("fixed KV tail lost its original paid file extent")
    return activity_file_identity(stat)


def _inspect_fd(page, fd):
    stamp = _physical(page, os.fstat(fd))
    if stamp != _physical(page, page.path.lstat()):
        raise OSError("fixed KV tail file or pathname changed during append")
    return stamp


def _prefix_digest(pager, page, fd):
    digest = hashlib.sha256()
    offset = 0
    while offset < page.size:
        part = os.pread(fd, min(65536, page.size - offset), offset)
        if not part: raise OSError("fixed KV prefix read was short")
        digest.update(part)
        offset += len(part)
        pager.check_cancelled()
    if digest.hexdigest() != page.digest:
        raise ValueError("fixed KV tail's committed bytes changed")
    return digest


def _host_bytes(source):
    return source.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _suffix(pager, plan, *, scratch=None):
    from .working_attention_paging import _saved_activity_scratch

    page, sequence, backing = plan.page, plan.sequence, plan.page.backing
    added = plan.new_size - page.size
    backing.close_fd()  # Retry an earlier lost close ACK before opening again.
    pager.check_cancelled()
    if backing.placed_open is None:
        pager.resource_policy.require_disk(added, "fixed KV tail suffix")
    pager.admit_compute(plan.new_size * 4, "fixed paired KV tail", device=torch.device("cpu"))
    try:
        with (_saved_activity_scratch(pager, plan.new_size * 3, _TRANSFER)
                if scratch is None else scratch.transfer(plan)):
            native_input = plan.tensor.device.type != "cpu"
            view = plan.tensor.narrow(sequence.axis, 0, plan.count).movedim(sequence.axis, 0)
            payload = None if native_input else _host_bytes(view)
            pager.check_cancelled()
            _require_plan(pager, plan)
            _require_charge(pager, page, write_bytes=added)
            receipt = backing.receipt
            with _native_parent(page.path) as (parent, identity):
                if identity != receipt.parent_identity:
                    raise OSError("fixed KV tail parent was replaced")
                name = page.path.name if parent is not None else page.path
                flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                backing.descriptor = fd = os.open(name, flags, dir_fd=parent)
                backing.descriptor_identity, backing.close_attempted = None, False
                opened = os.fstat(fd)
                backing.descriptor_identity = _native_file_identity(opened)
                stamp = _inspect_fd(page, fd)
                if native_input:
                    # The raw coalescing path would refuse a corrupt old
                    # prefix before any device-to-host transfer. Keep that
                    # boundary and the original admitted transfer itself.
                    _prefix_digest(pager, page, fd)
                    _require_plan(pager, plan)
                    if stamp != _inspect_fd(page, fd):
                        raise OSError("fixed KV tail changed before device transfer")
                    payload = _host_bytes(pager._copy(view, torch.device("cpu")))
                    _require_plan(pager, plan)
                    _require_charge(pager, page, write_bytes=added)
                    if stamp != _inspect_fd(page, fd):
                        raise OSError("fixed KV tail changed during device transfer")
                if len(payload) != added: raise ValueError("fixed KV tail input extent changed")
                offset = 0
                while offset < added:
                    if offset and backing.placed_open is not None:
                        _require_plan(pager, plan)
                        _require_charge(pager, page, write_bytes=added - offset)
                    view = memoryview(payload)[offset:offset + 65536]
                    count = os.pwrite(fd, view, page.size + offset)
                    if not 0 < count <= len(view): raise OSError("fixed KV suffix write was short")
                    offset += count
                    pager.check_cancelled()
                os.fsync(fd)
                stamp = _inspect_fd(page, fd)
                # Independently attest the saved prefix and new suffix. Never
                # trust bytes just because they were passed to the writer.
                digest = _prefix_digest(pager, page, fd)
                offset = 0
                while offset < added:
                    part = os.pread(fd, min(65536, added - offset), page.size + offset)
                    if not part or part != payload[offset:offset + len(part)]:
                        raise ValueError("fixed KV tail's written suffix failed verification")
                    digest.update(part)
                    offset += len(part)
                    pager.check_cancelled()
                if stamp != _inspect_fd(page, fd):
                    raise OSError("fixed KV tail changed during byte verification")
                plan.digest, plan.stamp = digest.hexdigest(), stamp
    except BaseException as error:
        try: backing.close_fd()
        except BaseException as cleanup:
            error.cleanup_error, error.retirement_owner = cleanup, sequence
        raise
    backing.close_fd()  # No logical publication until both closes acknowledge.


_SUFFIX = _suffix
_SUFFIX_CODE = _SUFFIX.__code__
_SUFFIX_ADDRESS = id(_SUFFIX_CODE)
_TRANSFER_INPUTS = tuple((name, fn, code, id(code)) for name in ("_host_bytes",)
    for fn in (globals()[name],) for code in (fn.__code__,))


def _paired_scratch(pager, left, right):
    if (pager.compute_device.type != "cpu" or pager.page_tokens != 64
            or tuple(left.tensor.shape) != (1, 4, 1, 64) or not _qualified_runtime()
            or _suffix is not _SUFFIX or not _observer.matches(_SUFFIX, _SUFFIX_ADDRESS)
            or left.new_size != right.new_size or left.tensor.shape != right.tensor.shape
            or any(plan.count != 1 or plan.page.backing.placed_open is not None or plan.tensor.requires_grad
                or plan.tensor.dtype != torch.float32 or plan.sequence.axis != 2
                or len(plan.sequence.pages) != 1 or not 32 <= plan.page.shape[0] < pager.page_tokens
                for plan in (left, right))):
        return None
    holder = _PairedScratch(pager, left, right)
    return holder if holder.current() else None


def append_kv_pair(pager, key, value, next_key, next_value):
    """Called under the original pager lock. False means no bytes were staged."""
    left, right = _plan(pager, key, next_key), _plan(pager, value, next_value)
    if (left is None or right is None or left.page is right.page or left.sequence is right.sequence
            or left.count != right.count or key.length != value.length or next_key.device != next_value.device
            or left.page.backing.receipt.identity == right.page.backing.receipt.identity):
        return False
    plans = left, right
    try:
        for plan in plans:
            pager._fixed_write_pins.add(plan.page.identifier)
            plan.sequence._fixed_writer = True
        if any(plan.page.backing.placed_open is not None for plan in plans):
            for plan in plans:
                _require_plan(pager, plan)
                _require_charge(pager, plan.page, write_bytes=plan.new_size - plan.page.size)
        scratch = _paired_scratch(pager, left, right)
        if scratch is None:
            for plan in plans: _suffix(pager, plan)
        else:
            try:
                for plan in plans: _suffix(pager, plan, scratch=scratch)
            except BaseException as error:
                scratch.retire(error)
                raise
            scratch.retire()
        pager.check_cancelled()
        for plan in plans:
            _require_plan(pager, plan)
            _require_charge(pager, plan.page)
        for plan in plans:
            if plan.stamp != _physical(plan.page, plan.page.path.lstat()):
                raise OSError("fixed KV tail changed before paired publication")
        added = sum(plan.new_size - plan.page.size for plan in plans)
        spill = pager._spill_bytes + added
        written = pager._metrics["bytesWritten"] + added
        largest = max(pager._metrics["largestPageBytes"], left.new_size, right.new_size)
        previous = tuple((plan, plan.page.shape, plan.page.size, plan.page.digest, plan.sequence.length,
            plan.sequence._page_tokens) for plan in plans)
        previous_metrics = pager._spill_bytes, pager._metrics["bytesWritten"], pager._metrics["largestPageBytes"]
        # Only existing slots, no allocation/admission callback or retirement
        # between the K and V commits. Pages and their real quota stay owned.
        try:
            for plan in plans:
                page, sequence = plan.page, plan.sequence
                page.shape, page.size, page.digest = plan.new_page_shape, plan.new_size, plan.digest
                page.verified_stat = page.verified_fixed_binding = None
                sequence.ends[-1] = sequence._shape[sequence.axis] = plan.new_length
                sequence._page_tokens = plan.page_tokens
            pager._spill_bytes = spill
            pager._metrics["bytesWritten"] = written
            pager._metrics["largestPageBytes"] = largest
        except BaseException:
            for plan, shape, size, digest, length, page_tokens in previous:
                page, sequence = plan.page, plan.sequence
                page.shape, page.size, page.digest = shape, size, digest
                page.verified_stat = page.verified_fixed_binding = None
                sequence.ends[-1] = sequence._shape[sequence.axis] = length
                sequence._page_tokens = page_tokens
            pager._spill_bytes, pager._metrics["bytesWritten"], pager._metrics["largestPageBytes"] = previous_metrics
            raise
        return True
    finally:
        for plan in plans:
            plan.sequence._fixed_writer = False
            pager._fixed_write_pins.discard(plan.page.identifier)
