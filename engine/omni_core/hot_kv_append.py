"""A prepaid scratch and page allocation for one ordinary hot KV append.

TensorFold groups its page window and bounded scratch in one allocation. Here
we keep the existing tensor copies and page lifetime, but acquire their exact
combined peak once and settle the existing resident page at the scratch exit.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from uuid import uuid4

import torch

from .cold_kv_pair import (_current_policy, _fragment_admission_receipt,
    _observer, _ordinary_fragment_ledger, _qualified_runtime, _quiet)
from .operation_auto_registry import PRIVATE_OPERATION
from .regional_execution import _ACTIVE_REGIONAL
from .offload import _PolicyResourceLease
from .shared_resource_ledger import SharedAllocationLease, SharedResourceLedger


_SCRATCH = "transactional KV tail buffer"
_JOINED = "working activity bounded hot KV append"
_PAIR = ContextVar("omni_prepaid_hot_kv_append_pair", default=None)
_PARTITION = SharedResourceLedger._partition_pending_ram
_PARTITION_CODE = _PARTITION.__code__
_MATERIALIZATION = tuple((owner, name, actor, code, id(code)) for owner, names in (
    (_PolicyResourceLease, ("mark_allocated", "release", "_call")),
    (SharedAllocationLease, ("mark_allocated", "release")),
    (SharedResourceLedger, ("commit_ram", "release")))
    for name in names for actor in (getattr(owner, name),) for code in (actor.__code__,))


def _original_methods(pager):
    from .working_attention_paging import _HOT_TAIL_METHODS
    return all(name not in vars(pager) and getattr(type(pager), name) is fn
        and _observer.matches(fn, address) and _observer.matches(body, body_address)
        for name, fn, body, _code, address, _body_code, body_address in _HOT_TAIL_METHODS)


class _HotTail:
    def __init__(self, pager, cursor, identifier, page, size):
        self.pager, self.policy, self.cursor = pager, pager.resource_policy, cursor
        self.identifier, self.page, self.storage = identifier, page, page.tensor
        self.size, self.amount = size, 4 * size
        self.lease, self.tensor, self.materialized = None, None, 0
        self._retirement_pending, self._retirement_next = False, None
        self._admission_pending, self._error, self._receipt = False, None, None
        self.joined, self.lent = False, False
        self.pair = None

    def still_hot(self):
        p, page, cursor = self.pager, self.page, self.cursor
        return (p.resource_policy is self.policy and cursor.pager is p and not p._closed and not p._closing
            and not cursor._closed and not cursor._close_pending and not getattr(cursor, "_tail_retirement_pending", False)
            and not p._retained_context_pools and not callable(getattr(p, "reclaim_packed", None))
            and _ACTIVE_REGIONAL.get() is None and not PRIVATE_OPERATION.get() and not p._in_best_work_trial()
            and p._pages.get(self.identifier) is page and page.tensor is self.storage
            and cursor.pages and cursor.pages[-1] == self.identifier
            and p._resident_bytes + self.size <= p.resident_budget_bytes + p._replacement_credit(self.identifier, "cpu")
            and p._deferred_activity_readers is None and _current_policy(self.policy)
            and _ordinary_fragment_ledger(self.policy) and _original_methods(p) and _quiet())

    def recover(self):
        if not self._admission_pending or self._receipt is None:
            return False
        outcome, original = self._receipt
        if outcome == "before-ledger":
            self._admission_pending = False
            return original
        if outcome == "atomic-quota":
            with original.ledger._transaction() as db:
                issued = db.execute("SELECT 1 FROM leases WHERE token=?", (original.token,)).fetchone()
            if issued is None:
                self._admission_pending = False
                return True
        self.lease = original
        self._admission_pending = False
        return False

    def close_activity_files(self):
        """Pager retry interface, with the original grant before any output."""
        if self._admission_pending and self.lease is None:
            self.recover()
            if self._admission_pending:
                raise RuntimeError("hot KV append RAM admission acknowledgement is unknown") from self._error
        if self.lease is not None:
            self.lease.release()
            self.lease = None
        self._receipt, self._error = None, None

    def _attach_cleanup(self, operation, cleanup):
        if operation is not cleanup and getattr(operation, "cleanup_error", None) is None:
            operation.cleanup_error = cleanup
        if getattr(operation, "retirement_owner", None) is None:
            operation.retirement_owner = self.pager

    def _retire(self, error=None):
        try:
            self.close_activity_files()
        except BaseException as cleanup:
            self.pager._defer_activity_reader(self)
            self._attach_cleanup(error if error is not None else cleanup, cleanup)
            if error is None:
                raise

    def _prepay(self):
        self._admission_pending = True
        try:
            self.lease = self.policy.reserve_ram(self.amount, _JOINED, _optional_coalesced=True)
            self._admission_pending = False
        except BaseException as error:
            self._error = error
            try:
                self._receipt = _fragment_admission_receipt(self, error, _JOINED)
                if self.recover():
                    self._receipt, self._error = None, None
                    return False
            except BaseException as proof:
                error.hot_kv_admission_proof_error = proof
            if self._admission_pending:
                self.pager._defer_activity_reader(self)
                if getattr(error, "retirement_owner", None) is None:
                    error.retirement_owner = self.pager
            else:
                self._retire(error)
            raise
        self.joined = True
        return True

    @contextmanager
    def scratch(self, pair=None):
        self.pager.admit_compute(self.size * 3, _SCRATCH, device=torch.device("cpu"))
        hot = self.still_hot()
        joined = pair is not None and pair.prepay(self, hot)
        if not joined and not ((hot if pair is None else self.still_hot()) and self._prepay()):
            # Same point and policy lookup as the literal scratch path. No
            # original admission is repeated after a proved optional refusal.
            reserve = getattr(self.pager.resource_policy, "reserve_ram", None)
            with (reserve(self.size * 3, _SCRATCH) if callable(reserve) else nullcontext()):
                yield None
            return
        error = None
        try:
            yield self
        except BaseException as stop:
            error = stop
            raise
        finally:
            if self.pair is not None:
                self.pair.leave(self, error)
            else:
                self._finish(error)

    def _finish(self, error):
        try:
            if self.materialized:
                self.lease.mark_allocated(self.materialized)
        except BaseException as cleanup:
            if error is None:
                self._retire(cleanup)
                raise
            self._attach_cleanup(error, cleanup)
        self._retire(error)

    @contextmanager
    def publish(self, tensor):
        from .working_attention_paging import _ACTIVE_HOT_TAIL
        self.tensor = tensor
        token = _ACTIVE_HOT_TAIL.set(self)
        try:
            yield
        finally:
            _ACTIVE_HOT_TAIL.reset(token)
            self.tensor = None

    def matches(self, pager, tensor, replaces):
        return (self.joined and not self.lent and self.pager is pager and self.tensor is tensor
            and replaces == self.identifier)

    def decline(self):
        if self.joined and not self.lent:
            if self.pair is not None:
                self.pair.disown_first(self)
            self.lease.shrink_pending(self.size * 3)
            self.joined = False

    def borrow(self, amount):
        if amount != self.size or not self.still_hot():
            self.decline()
            return None
        self.lent = True
        return nullcontext(self)

    def mark_allocated(self, size):
        if not self.lent or self.materialized or size != self.size:
            raise RuntimeError("hot KV append allocated another resident page")
        # The scratch is still live: it remains charged until its owner exits.
        self.materialized = size


def _tail_page(pager, cursor, incoming, identifier, previous_tokens):
    from .working_attention_paging import PagedTensorSequence, WorkingAttentionPager, _ActivityPage, _ACTIVE_HOT_TAIL
    if (type(pager) is not WorkingAttentionPager or type(cursor) is not PagedTensorSequence
            or pager.compute_device.type != "cpu" or cursor.axis != 2 or type(incoming) is not torch.Tensor
            or incoming.device.type != "cpu" or incoming.dtype != torch.float32 or incoming.requires_grad
            or incoming.ndim != 4 or incoming.shape[0] != 1 or incoming.shape[1] not in (4, 8)
            or incoming.shape[2] != 1 or incoming.shape[3] != 64 or not 16 <= previous_tokens < 256):
        return None
    page = pager._pages.get(identifier)
    if (type(page) is not _ActivityPage or type(page.tensor) is not torch.Tensor
            or page.tensor.device.type != "cpu" or page.retiring or page.retire_unreturned
            or page.path is not None or _ACTIVE_HOT_TAIL.get() is not None or not _qualified_runtime()):
        return None
    return page


def maybe_scratch(pager, cursor, incoming, identifier, size, previous_tokens):
    pair = _PAIR.get()
    if pair is not None and not pair.claims(pager, cursor, incoming):
        pair = None
    page = _tail_page(pager, cursor, incoming, identifier, previous_tokens)
    grant = None if page is None else _HotTail(pager, cursor, identifier, page, size)
    if grant is None or not grant.still_hot():
        if pair is not None and cursor is pair.value:
            pair.settle()
        return None
    return grant.scratch(pair)


class _HotPair:
    """One physical RAM promise across the stock K-then-V appends."""
    def __init__(self, pager, key, value, next_key, next_value, size):
        self.pager, self.key, self.value = pager, key, value
        self.next_key, self.next_value, self.size = next_key, next_value, size
        self.policy = pager.resource_policy
        self.ledger, self.owner = self.policy._shared_ledger_instance, self.policy.shared_resource_owner_id
        self.first = self.lease = None
        self.ready = False
        self._retirement_pending, self._retirement_next = False, None

    def claims(self, pager, cursor, incoming):
        return (self.pager is pager and (self.key is cursor and self.next_key is incoming
            or self.value is cursor and self.next_value is incoming))

    def same_authority(self, policy):
        return (policy is self.policy and self.pager.resource_policy is policy
            and policy._shared_ledger_instance is self.ledger and policy.shared_resource_owner_id == self.owner)

    def prepay(self, grant, hot):
        if grant.cursor is self.key and hot and grant.size == self.size and self.same_authority(grant.policy):
            grant.amount += self.size  # K scratch/page, then V scratch/page + the delivered K page.
            if not grant._prepay():
                grant.amount -= self.size
                return False
            self.first, self.lease, grant.pair = grant, grant.lease, self
            return True
        if grant.cursor is self.value and self.first is not None:
            if hot and grant.size == self.size and self.ready and self.same_authority(grant.policy):
                # The stock V call refreshes native accounting. Our pending
                # peak is already in this observation, not a new RAM demand.
                fresh = grant.policy.status(estimated_ram_bytes=0, fresh_memory_sample=True)
                available, reserve = fresh.get("availableMemoryBytes"), fresh.get("ramReserveBytes")
                if (not fresh.get("memoryPressure") and type(available) is int and type(reserve) is int
                        and available - grant.amount > reserve and grant.still_hot() and self.same_authority(grant.policy)):
                    grant.lease, grant.joined = self.lease, True
                    self.first = self.lease = None
                    return True
            self.settle()
        return False

    def disown_first(self, grant):
        if grant is not self.first or self.ready:
            raise RuntimeError("hot KV pair lost its original first scratch")
        grant.pair = self.first = self.lease = None

    def leave(self, grant, error):
        if grant is not self.first:
            raise RuntimeError("hot KV pair received an unrelated scratch release")
        if (error is not None or grant.materialized != self.size or not self.same_authority(grant.policy)
                or not _partition_current(grant.policy, grant.lease)):
            self.disown_first(grant)
            grant._finish(error)
            return
        raw = self.lease._lease
        # Preserve the original K materialization ACK *before* its cursor is
        # published. A lost ACK aborts K and discards V's unconsumed promise;
        # the exact K receipt, if committed, remains for native observation.
        raw.ledger._partition_pending_ram(raw.token, uuid4().hex, self.size * 5,
            grant.materialized, self.size * 4)
        self.ready = True
        # Do not pin a superseded hot page through the next owner's append.
        grant.storage = grant.page = None

    def close_activity_files(self):
        if self.lease is not None:
            self.lease.release()
            self.lease = self.first = None

    def settle(self, error=None):
        if not self._retirement_pending:
            try:
                self.close_activity_files()
            except BaseException as cleanup:
                self.pager._defer_activity_reader(self)
                if error is None:
                    if getattr(cleanup, "retirement_owner", None) is None:
                        cleanup.retirement_owner = self.pager
                    raise
                if error is not cleanup and getattr(error, "cleanup_error", None) is None:
                    error.cleanup_error = cleanup
                if getattr(error, "retirement_owner", None) is None:
                    error.retirement_owner = self.pager


def _partition_current(policy, lease=None):
    ledger = policy._shared_ledger_instance
    return ("_partition_pending_ram" not in vars(ledger) and SharedResourceLedger._partition_pending_ram is _PARTITION
        and _observer.matches(_PARTITION, id(_PARTITION_CODE))
        and all(getattr(owner, name) is actor and _observer.matches(actor, address)
            for owner, name, actor, _code, address in _MATERIALIZATION)
        and "commit_ram" not in vars(ledger) and "release" not in vars(ledger)
        and (lease is None or type(lease) is _PolicyResourceLease and type(lease._lease) is SharedAllocationLease
            and lease._lease.ledger is ledger and all("mark_allocated" not in vars(item) and "release" not in vars(item)
                for item in (lease, lease._lease))))


def _pair_shape(pager, cursor, incoming):
    from .working_attention_paging import PagedTensorSequence
    if (type(cursor) is not PagedTensorSequence or cursor.pager is not pager or type(incoming) is not torch.Tensor
            or cursor.axis != 2 or cursor.dtype != torch.float32 or incoming.ndim != 4
            or tuple(incoming.shape[:2]) != tuple(cursor._shape[:2]) or incoming.shape[-1] != cursor._shape[-1]
            or cursor._closed or cursor._close_pending or getattr(cursor, "_tail_retirement_pending", False)
            or not cursor.pages or not cursor.ends or cursor._has_split_layout or cursor._fixed_writer
            or getattr(cursor, "_unretired_staged", None)):
        return None
    previous = cursor.length - (cursor.ends[-2] if len(cursor.ends) > 1 else 0)
    if not 16 <= previous < 256 or tuple(incoming.shape) not in ((1, 4, 1, 64), (1, 8, 1, 64)):
        return None
    per_token = incoming.numel() * incoming.element_size()
    if min(pager.page_tokens, max(1, pager.device_tile_budget_bytes // max(1, 4 * per_token))) <= previous:
        return None
    return ((previous + 1) * per_token if _tail_page(pager, cursor, incoming, cursor.pages[-1], previous) is not None else None)


def maybe_append_pair(pager, key, value, next_key, next_value):
    from .working_attention_paging import PagedTensorSequence, WorkingAttentionPager, _HOT_PAIR_APPEND
    if (type(pager) is not WorkingAttentionPager or type(pager.compute_device) is not torch.device
            or pager.compute_device.type != "cpu" or _PAIR.get() is not None or key is value
            or type(key) is not PagedTensorSequence or type(value) is not PagedTensorSequence
            or type(next_key) is not torch.Tensor or type(next_value) is not torch.Tensor
            or key._closed or value._closed or key._close_pending or value._close_pending
            or not _qualified_runtime() or not _quiet() or key.length != value.length
            or tuple(next_key.shape) != tuple(next_value.shape)
            or pager._retained_context_pools or callable(getattr(pager, "reclaim_packed", None))
            or _ACTIVE_REGIONAL.get() is not None or PRIVATE_OPERATION.get() or pager._in_best_work_trial()
            or pager._deferred_activity_readers is not None or not _current_policy(pager.resource_policy)
            or not _ordinary_fragment_ledger(pager.resource_policy) or not _original_methods(pager)
            or not all("append" not in vars(cursor) for cursor in (key, value))
            or PagedTensorSequence.append is not _HOT_PAIR_APPEND[0]
            or not _observer.matches(_HOT_PAIR_APPEND[0], id(_HOT_PAIR_APPEND[1]))):
        return False
    size = _pair_shape(pager, key, next_key)
    if (size is None or size != _pair_shape(pager, value, next_value)
            or pager._resident_bytes + size * 2 > pager.resident_budget_bytes
            or not _partition_current(pager.resource_policy)):
        return False
    loan = _HotPair(pager, key, value, next_key, next_value, size)
    token = _PAIR.set(loan)
    error = None
    try:
        key.append(next_key)
        if loan.first is not None and (_pair_shape(pager, value, next_value) != size
                or "append" in vars(value) or PagedTensorSequence.append is not _HOT_PAIR_APPEND[0]
                or not _observer.matches(_HOT_PAIR_APPEND[0], id(_HOT_PAIR_APPEND[1]))):
            loan.settle()
        value.append(next_value)
    except BaseException as stop:
        error = stop
        raise
    finally:
        _PAIR.reset(token)
        loan.settle(error)
    return True
