"""One sealed logical KV page may share its prefix and own only its suffix."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import os

import torch

from .cached_activity_snapshot import retire_activity_siblings
from .drive_pool import DrivePoolManager, PlacedSpillLease, selection_signature
from .offload import NeuralStateResourcePause
from .paged_read_session import activity_file_identity
from .shared_resource_ledger import SharedQuotaPause


class _StagedSuffix:
    def __init__(self, pager):
        self.pager, self.identifier = pager, None

    def close(self):
        if self.identifier is not None:
            self.pager.release_page(self.identifier)
            self.identifier = None


def _cursor(sequence):
    return (id(sequence.pages), id(sequence.ends), tuple(sequence.shape), len(sequence.pages),
        len(sequence.ends), sequence.pages[-1], sequence.ends[-1], sequence._page_tokens,
        sequence._has_split_layout)


@dataclass
class _SharedTail:
    sequence: object
    prefix: object
    incoming: torch.Tensor
    count: int
    suffix_bytes: int
    allocation: int
    allocations: tuple
    merged_allocation: int
    page_tokens: int
    binding: tuple
    cursor: tuple
    staged: _StagedSuffix
    stamp: tuple | None = None
    suffix_stamp: tuple | None = None


@dataclass(frozen=True)
class _Selected:
    pool: DrivePoolManager
    ids: frozenset
    units: tuple
    signatures: tuple


def _selected_scope(pager):
    manager = pager.resource_policy.device_resources
    if manager is None or not manager.settings["storageDirectories"]:
        return None
    pool = manager._drive_pool
    if (type(pool) is not DrivePoolManager or pool.policy is not pager.resource_policy
            or pool.settings != manager.settings):
        return NotImplemented
    try:
        with pool._lock:
            choices = pool._selected()
            ids = frozenset(grant["pool_id"] for grant, _ in choices)
            signatures = tuple(sorted((grant["pool_id"], selection_signature(selection), grant["path"], grant["backing_path"],
                grant["device"], grant["inode"], grant["backing_device"], grant["backing_inode"], grant["physical_group"])
                for grant, selection in choices))
            try:
                units = tuple(sorted({max(4096, int(os.statvfs(grant["path"]).f_frsize)) for grant, _ in choices}))
            except InterruptedError:
                raise
            except (OSError, AttributeError, ValueError, TypeError, OverflowError):
                return NotImplemented  # Unproved rounding keeps the ordinary allocator.
    except SharedQuotaPause as error:
        raise NeuralStateResourcePause(str(error), {**error.status, "recoverable": True}) from error
    if not units or units[-1] > 65536:
        return NotImplemented
    return _Selected(pool, ids, units, signatures)


def _require_selected_paid(pager, selected, page):
    manager = pager.resource_policy.device_resources
    backing, quota = page.backing, page.quota_lease
    if (manager is None or manager._drive_pool is not selected.pool or selected.pool.settings != manager.settings
            or not manager.settings["storageDirectories"] or type(quota) is not PlacedSpillLease
            or quota.manager is not selected.pool or quota.grant["pool_id"] not in selected.ids
            or backing.native_lease is not quota.quota):
        raise ValueError("shared KV page lost its original selected allocation")
    if (backing.native_lease.ledger is not pager.resource_policy._shared_ledger_instance
            or page.allocated_size != quota.promised_bytes or page.path != quota.path):
        raise ValueError("shared KV page lost its original selected charge")
    identity = "%d:%d" % backing.receipt.identity[:2]
    try:
        selected.pool.require_fixed_extent(quota, page.allocated_size, identity)
    except SharedQuotaPause as error:
        raise NeuralStateResourcePause(str(error), {**error.status, "recoverable": True}) from error


def _plan(pager, sequence, incoming, selected):
    if (sequence.pager is not pager or sequence._closed or getattr(sequence, "_close_pending", False)
            or sequence._fixed_writer or not sequence.ends
            or getattr(sequence, "_tail_retirement_pending", False) or getattr(sequence, "_unretired_staged", None)
            or type(incoming) is not torch.Tensor or incoming.device.type not in ("cpu", pager.compute_device.type)
            or incoming.ndim != len(sequence._shape) or incoming.dtype != sequence.dtype):
        return None
    axis = sequence.axis
    for index, size in enumerate(incoming.shape):
        if index != axis and size != sequence._shape[index]: return None
    prefix = pager._pages.get(sequence.pages[-1])
    if (prefix is None or prefix.tensor is not None or prefix.references < 2 or prefix.retiring
            or prefix.retire_unreturned or prefix.unlink_confirmed or prefix.dtype != incoming.dtype
            or prefix.identifier in pager._migration_pins or prefix.identifier in pager._fixed_write_pins):
        return None
    backing = prefix.backing
    if (backing is None or backing.native_lease is None or not backing.held or not backing.finished
            or backing.receipt.path != prefix.path or backing.native_lease.ledger is not pager.resource_policy._shared_ledger_instance):
        return None
    if selected is None:
        if backing.placed_open is not None or prefix.path.parent != pager.directory:
            return None
        units = (pager._allocation_unit,)
    else:
        quota = prefix.quota_lease
        if (type(quota) is not PlacedSpillLease or backing.placed_open is None or quota.manager is not selected.pool
                or quota.grant["pool_id"] not in selected.ids or prefix.allocated_size != quota.promised_bytes
                or prefix.path.lstat().st_blocks * 512 != prefix.allocated_size):
            return None
        units = selected.units
    count = int(incoming.shape[axis])
    size = incoming.numel() * incoming.element_size()
    if count <= 0 or size <= 0: return None
    per = size // count
    start = sequence.ends[-2] if len(sequence.ends) > 1 else 0
    old_count = sequence.ends[-1] - start
    if (sequence.length != sequence.ends[-1] or prefix.shape != (old_count, *incoming.shape[:axis], *incoming.shape[axis+1:])
            or not 0 < old_count or prefix.size != old_count * per):
        return None
    page_tokens = min(pager.page_tokens, max(1, pager.device_tile_budget_bytes // (4 * per)))
    # Only split a page that is now logically full. Future appends can start
    # a normal page without revisiting a seam or adding tiny fragments.
    # A live transfer-budget increase can reopen a formerly limited tail.
    # The pager's original nominal page size, in contrast, is its ceiling.
    if old_count + count != page_tokens or page_tokens != pager.page_tokens: return None
    allocations = tuple(sorted({((size + unit - 1) // unit) * unit for unit in units}))
    suffix = allocations[-1]
    merged = min(((prefix.size + size + unit - 1) // unit) * unit for unit in units)
    if prefix.allocated_size <= 0 or prefix.allocated_size + suffix > merged:
        return None  # No extra physical overhead once the sibling retires.
    return _SharedTail(sequence, prefix, incoming, count, size, suffix, allocations, merged, page_tokens,
        pager._activity_file_binding(prefix), _cursor(sequence), _StagedSuffix(pager))


def _require_source(pager, plan, selected):
    receipt = plan.prefix.backing.receipt
    manager = pager.resource_policy.device_resources
    if (not plan.sequence._fixed_writer or _cursor(plan.sequence) != plan.cursor
            or pager._activity_file_binding(plan.prefix) != plan.binding or plan.prefix.references < 2
            or pager.resident_budget_bytes != 0 or not pager._supports_fixed_kv_tail()
            or plan.incoming.device.type not in ("cpu", pager.compute_device.type)
            or pager.page_tokens != plan.page_tokens
            or pager.device_tile_budget_bytes < 4 * (plan.prefix.size + plan.suffix_bytes)
            or (selected is None and manager is not None and manager.settings["storageDirectories"])
            or not receipt.current()):
        raise ValueError("shared KV prefix changed before paired publication")
    if selected is not None:
        _require_selected_paid(pager, selected, plan.prefix)
    return activity_file_identity(plan.prefix.path.lstat())


def _verify(pager, plan, selected):
    from .working_attention_paging import _saved_activity_scratch
    stamp = _require_source(pager, plan, selected)
    with _saved_activity_scratch(pager, 2 * plan.prefix.size, "shared KV prefix verification"):
        with pager._verified_page_file(plan.prefix, verification_window_bytes=plan.prefix.size):
            pass  # Proof only: do not make a second materialized prefix.
    if stamp != _require_source(pager, plan, selected):
        raise ValueError("shared KV prefix changed after committed-byte verification")
    plan.stamp = stamp


def _require_staged(pager, plan, selected):
    page = pager._pages.get(plan.staged.identifier)
    if (page is None or page.path is None or page.tensor is not None or page.allocated_size not in plan.allocations
            or page.size != plan.suffix_bytes or page.references != 1 or page.backing is None
            or not page.backing.held or not page.backing.finished or not page.backing.receipt.current()
            or page.retire_unreturned):
        raise ValueError("shared KV suffix could not keep its original rounding and backing")
    if selected is None:
        if page.path.parent != pager.directory or page.backing.placed_open is not None:
            raise ValueError("shared KV suffix changed from its original local placement")
    else:
        _require_selected_paid(pager, selected, page)
    return activity_file_identity(page.path.lstat())


def _preissue(pager, plan, selected):
    axis = plan.sequence.axis
    shape = (plan.count, *plan.incoming.shape[:axis], *plan.incoming.shape[axis + 1:])
    page = pager._make_preissued_activity(shape, plan.incoming.dtype, plan.suffix_bytes)
    plan.staged.identifier = page.identifier
    pager._reserve_preissued_activity(page, plan.allocations)
    quota = page.backing.quota
    if quota.manager is not selected.pool or quota.grant["pool_id"] not in selected.ids:
        raise ValueError("shared KV suffix changed its selected root before any write")


def _stage(pager, plan, selected):
    from .working_attention_paging import _saved_activity_scratch
    if plan.stamp != _require_source(pager, plan, selected):
        raise ValueError("shared KV prefix changed before suffix staging")
    with _saved_activity_scratch(pager, 3 * plan.suffix_bytes, "shared KV suffix transfer"):
        if selected is not None:
            pager._require_preissued_activity(pager._pages[plan.staged.identifier])
        source = pager._copy(plan.incoming.narrow(plan.sequence.axis, 0, plan.count).movedim(plan.sequence.axis, 0),
            torch.device("cpu"))
        # This suffix ends a full logical page. It is not a candidate for
        # another split or padding, even though its physical row count is low.
        if selected is None:
            plan.staged.identifier = pager.save_page(source, retained_context=True)
        else:
            pager._write_preissued_activity(pager._pages[plan.staged.identifier], source)
        plan.suffix_stamp = _require_staged(pager, plan, selected)
        # Native publication records the intended digest. A callback may
        # still change that same inode before it returns: verify actual bytes
        # against the intended digest before certifying this stamp.
        pager.content_signatures((plan.staged.identifier,), chunk_bytes=min(8192, plan.suffix_bytes))


def _needs_suffix_only(pager, left, right):
    # With both prefixes still shared, a normal append cannot credit either
    # existing extent when it stages the two complete replacement pages.
    # Pending requests round to the allocator's unit; after K commits, its
    # physical charge is at least its logical size (not necessarily rounded).
    raw_add = max(left.merged_allocation, left.prefix.size + left.suffix_bytes + right.merged_allocation)
    occupied = pager._allocated_spill_bytes + sum(pager._owned_spill_leases.values())
    if occupied + raw_add > pager.scratch_budget_bytes:
        return True
    # The current shared owner pool can be tighter than this pager's local
    # allowance. Read its real accounting, without any new reservation.
    ledger = left.prefix.backing.native_lease.ledger
    if right.prefix.backing.native_lease.ledger is not ledger:
        return False
    with ledger._transaction() as db:
        status = ledger._status(db)
        return (status["physicalSpillUsageBytes"] + status["pendingSpillBytes"] + raw_add
            > status["largestConfiguredPoolBytes"])


@contextmanager
def _publication_scope(pager, pair, selected):
    if selected is None:
        yield
        return
    extents = []
    for plan in pair:
        for page in (plan.prefix, pager._pages[plan.staged.identifier]):
            identity = "%d:%d" % page.backing.receipt.identity[:2]
            extents.append((page.quota_lease, page.allocated_size, identity))
    try:
        with selected.pool.fixed_extent_snapshot(extents):
            yield
    except SharedQuotaPause as error:
        raise NeuralStateResourcePause(str(error), {**error.status, "recoverable": True}) from error


def append_shared_pair(pager, key, value, next_key, next_value):
    selected = _selected_scope(pager)
    if selected is NotImplemented: return False
    left, right = _plan(pager, key, next_key, selected), _plan(pager, value, next_value, selected)
    if (left is None or right is None or key is value or left.prefix is right.prefix
            or left.count != right.count or key.length != value.length or next_key.device != next_value.device):
        return False
    # A contiguous copy was faster when it could fit. The split path is
    # specifically a way to keep working under the existing spill limit.
    if not _needs_suffix_only(pager, left, right):
        return False
    pair = left, right
    committed = False
    for plan in pair: plan.sequence._fixed_writer = True
    try:
        with ExitStack() as pins:
            for plan in pair:
                # Fence last-reference retirement and in-place writes to the
                # prefix without preventing unrelated sibling reads.
                pins.enter_context(pager._pin_fixed_activity_read(plan.prefix))
            total = left.allocations[0] + right.allocations[0]
            pager._admit_write(total, allocated_bytes=total, check_disk=selected is None)
            for plan in pair: _verify(pager, plan, selected)
            if selected is not None:
                for plan in pair: _preissue(pager, plan, selected)
            for plan in pair: _stage(pager, plan, selected)
            pager.check_cancelled()
            end = key.length + left.count
            for plan in pair:
                if plan.stamp != _require_source(pager, plan, selected):
                    raise ValueError("shared KV prefix changed before paired publication")
                if plan.suffix_stamp != _require_staged(pager, plan, selected):
                    raise ValueError("shared KV suffix changed before paired publication")
            if selected is not None and _selected_scope(pager) != selected:
                raise NeuralStateResourcePause("shared KV selected placements changed before publication", {"recoverable": True})
            try:
                with _publication_scope(pager, pair, selected):
                    for plan in pair:
                        suffix = pager._pages[plan.staged.identifier]
                        if (plan.stamp != activity_file_identity(plan.prefix.path.lstat())
                                or plan.suffix_stamp != activity_file_identity(suffix.path.lstat())):
                            raise ValueError("shared KV file changed during final paired revalidation")
                    for plan in pair:
                        pager._pages[plan.staged.identifier].split_predecessor = plan.prefix.identifier
                        cursor = plan.sequence
                        cursor.pages.append(plan.staged.identifier)
                        cursor.ends.append(end)
                        cursor._shape[cursor.axis] = end
                        cursor._page_tokens, cursor._has_split_layout = plan.page_tokens, True
                committed = True
            except BaseException:
                for plan in pair:
                    cursor = plan.sequence
                    del cursor.pages[plan.cursor[3]:]; del cursor.ends[plan.cursor[4]:]
                    cursor._shape[cursor.axis] = plan.cursor[2][cursor.axis]
                    cursor._page_tokens, cursor._has_split_layout = plan.cursor[-2:]
                raise
        return True
    except BaseException as error:
        if not committed:
            for plan in pair:
                if plan.staged.identifier is not None:
                    # The pager can retry this exact unpublished page even if
                    # the exception (and its cleanup owner) is later discarded.
                    pager._note_unreturned_cold(plan.staged.identifier)
            retire_activity_siblings((left.staged, right.staged), operation_error=error)
        raise
    finally:
        for plan in pair: plan.sequence._fixed_writer = False
