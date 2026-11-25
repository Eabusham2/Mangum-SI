"""Pure, complete Main-owned process-family device measurement receipts.

This module performs no GPU operations, grants, process launches or inference.
The ledger supplies actual Main custody and scope-specific self reports.
Every live member needs a fresh report; absent/uninstrumented is never zero.
Per-process driver sums may conservatively count shared device mappings twice.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json

from device_usage_scope import device_usage_source_kind


MAX_MEMBERS = 32768
MAX_BYTES = (1 << 53) - 1
_ISSUED = object()


class DeviceFamilyAccountingError(ValueError):
    pass


def _source_kind(execution):
    try: return device_usage_source_kind(execution)
    except ValueError as error:
        raise DeviceFamilyAccountingError("device report has an unsupported measurement interface") from error


def _integer(value, label, *, minimum=0, maximum=MAX_BYTES):
    if type(value) is not int or not minimum <= value <= maximum:
        raise DeviceFamilyAccountingError(label + " must be an exact bounded integer")
    return value


def _digest(value, label):
    if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise DeviceFamilyAccountingError(label + " must be a canonical SHA256")
    return value


def _text(value, label):
    if type(value) is not str or not 1 <= len(value) <= 256 or any(ord(char) < 32 for char in value):
        raise DeviceFamilyAccountingError(label + " must be a bounded identity")
    return value


def _members(members):
    from managed_memory_inventory import valid_birth, valid_pid
    if not isinstance(members, (list, tuple)) or not 1 <= len(members) <= MAX_MEMBERS:
        raise DeviceFamilyAccountingError("Main's complete live process membership is missing or oversized")
    result = {}
    for row in members:
        if (not isinstance(row, Mapping) or not valid_pid(row.get("pid")) or not valid_birth(row.get("birthToken"))
                or row["pid"] in result):
            raise DeviceFamilyAccountingError("Main process membership has a duplicate or invalid PID/birth")
        result[row["pid"]] = row["birthToken"]
    return result


def membership_sha256(members):
    identities = _members(members)
    return hashlib.sha256(json.dumps(sorted(identities.items()), separators=(",", ":")).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class DeviceFamilyUsage:
    actor: str
    device_id: str
    execution_device: str
    memory_group_id: str
    allocated_bytes: int
    main_session: str
    inventory_sequence: int
    inventory_sha256: str
    membership_sha256: str
    grant_epoch: int
    selection_sha256: str
    owned_pids: tuple[int, ...]
    process_allocations: tuple[tuple[int, int], ...]
    oldest_observed_ns: int
    source_kind: str = "process-driver"
    _key: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._key is not _ISSUED:
            raise DeviceFamilyAccountingError("family usage requires the complete measurement factory")


def measure_family_device_usage(frame, grant, reports, exclusions=(), *, owner,
                                expected_inventory_sequence, now_ns, max_age_ns=1_000_000_000):
    """Derive a receipt from genuine ledger-provided custody/report DATA.

    The receipt binds the CURRENT frame. A report may predate a new inventory
    publication only when its exact live PID/birth membership and grant match.
    This avoids starving on numeric RSS republication without allowing a new
    unreported child, retired PID, PID reuse or stale driver reading to vanish.
    """
    if exclusions:
        raise DeviceFamilyAccountingError("CPU-only exclusions have no implemented source-issued proof")
    if not isinstance(frame, Mapping) or not isinstance(grant, Mapping):
        raise DeviceFamilyAccountingError("family usage needs actual Main frame and device grant")
    owner = _text(owner, "actor")
    if frame.get("actor") != owner or grant.get("owner") != owner or frame.get("mainSession") != grant.get("session"):
        raise DeviceFamilyAccountingError("family measurement belongs to another Main session or actor")
    main_session = _text(frame["mainSession"], "Main session")
    sequence = _integer(frame.get("inventorySequence"), "current inventory sequence", minimum=1)
    expected = _integer(expected_inventory_sequence, "observed inventory sequence", minimum=1)
    if sequence != expected:
        raise DeviceFamilyAccountingError("family measurement changed from the verified host process inventory")
    inventory_sha = _digest(frame.get("inventorySha256"), "inventory digest")
    members = _members(frame.get("members"))
    membership_sha = membership_sha256(frame["members"])
    if frame.get("membershipSha256") != membership_sha:
        raise DeviceFamilyAccountingError("Main live PID/birth membership digest differs")
    if "mainPid" in frame and frame["mainPid"] != grant.get("pid"):
        raise DeviceFamilyAccountingError("family and device grant identify different Main processes")
    device = _text(grant.get("device_id"), "device identity")
    execution = _text(grant.get("execution_device"), "execution device")
    source_kind = _source_kind(execution)
    group = _text(grant.get("memory_group_id"), "physical device group")
    epoch = _integer(grant.get("epoch"), "device grant epoch", minimum=1)
    selection = _digest(grant.get("selection_sha256"), "device selection digest")
    now = _integer(now_ns, "current sample clock", maximum=(1 << 63) - 1)
    age = _integer(max_age_ns, "maximum device sample age", minimum=1, maximum=1_000_000_000)
    if not isinstance(reports, (list, tuple)) or len(reports) > MAX_MEMBERS:
        raise DeviceFamilyAccountingError("family device reports are absent or oversized")
    seen, total, oldest, allocations = set(), 0, now, []
    for report in reports:
        if not isinstance(report, Mapping):
            raise DeviceFamilyAccountingError("family device report is not bounded measurement DATA")
        pid = report.get("pid")
        if type(pid) is not int or pid not in members or pid in seen or report.get("birthToken") != members[pid]:
            raise DeviceFamilyAccountingError("family device report has a missing, foreign, reused or duplicate PID")
        if (report.get("actor") != owner or report.get("mainSession") != main_session
                or report.get("deviceId") != device or report.get("executionDevice") != execution
                or report.get("memoryGroupId") != group or report.get("grantEpoch") != epoch
                or report.get("selectionSha256") != selection or report.get("sourceKind") != source_kind):
            raise DeviceFamilyAccountingError("device report lost its actor/device/current-grant/scope binding")
        report_sequence = _integer(report.get("inventorySequence"), "report inventory sequence", minimum=1)
        report_sha = _digest(report.get("inventorySha256"), "report inventory digest")
        if (report_sequence > sequence or report.get("membershipSha256") != membership_sha
                or report_sequence == sequence and report_sha != inventory_sha):
            raise DeviceFamilyAccountingError("device report belongs to a changed/future process inventory")
        observed = _integer(report.get("observedNs"), "actual driver observation clock", maximum=(1 << 63) - 1)
        if not 0 <= now - observed <= age:
            raise DeviceFamilyAccountingError("family device report is stale or from a future clock")
        amount = _integer(report.get("allocatedBytes"), "actual scope-correct process bytes")
        total += amount
        if total > MAX_BYTES:
            raise DeviceFamilyAccountingError("family device usage exceeds exact wire byte arithmetic")
        oldest = min(oldest, observed)
        seen.add(pid)
        allocations.append((pid, amount))
    if seen != set(members):
        raise DeviceFamilyAccountingError("every live owned process requires an explicit fresh device report; missing is not zero")
    return DeviceFamilyUsage(owner, device, execution, group, total, main_session, sequence, inventory_sha,
        membership_sha, epoch, selection, tuple(sorted(members)), tuple(sorted(allocations)), oldest,
        source_kind=source_kind, _key=_ISSUED)


def require_family_device_usage(receipt, grant, *, owner, expected_inventory_sequence, expected_owned_pids, now_ns):
    """Consume only the factory receipt under the same actual host/grant."""
    if type(receipt) is not DeviceFamilyUsage or receipt._key is not _ISSUED:
        raise DeviceFamilyAccountingError("family accounting does not accept caller-authored verified flags")
    if not isinstance(expected_owned_pids, (list, tuple)) or not expected_owned_pids:
        raise DeviceFamilyAccountingError("the host has no complete verified owned PID list")
    pids = tuple(sorted(_integer(pid, "owned PID", minimum=1, maximum=(1 << 31) - 1) for pid in expected_owned_pids))
    if len(set(pids)) != len(pids) or pids != receipt.owned_pids:
        raise DeviceFamilyAccountingError("a live owned helper is missing or changed after family measurement")
    if (receipt.actor != owner or grant.get("owner") != owner or receipt.main_session != grant.get("session")
            or receipt.device_id != grant.get("device_id") or receipt.execution_device != grant.get("execution_device")
            or receipt.memory_group_id != grant.get("memory_group_id") or receipt.grant_epoch != grant.get("epoch")
            or receipt.selection_sha256 != grant.get("selection_sha256")
            or receipt.inventory_sequence != expected_inventory_sequence
            or receipt.source_kind != _source_kind(receipt.execution_device)):
        raise DeviceFamilyAccountingError("family receipt lost the current grant or verified host frame")
    if type(now_ns) is not int or not 0 <= now_ns - receipt.oldest_observed_ns <= 1_000_000_000:
        raise DeviceFamilyAccountingError("family receipt expired before allocation admission")
    return receipt.allocated_bytes


def family_usage_with_current_process(receipt, *, current_pid, current_allocated_bytes):
    """Preserve siblings and substitute a fresh current-process lower bound."""
    if type(receipt) is not DeviceFamilyUsage or receipt._key is not _ISSUED:
        raise DeviceFamilyAccountingError("fresh process accounting needs the actual family receipt")
    current = _integer(current_allocated_bytes, "fresh current allocator bytes")
    recorded = dict(receipt.process_allocations).get(current_pid)
    if recorded is None:
        raise DeviceFamilyAccountingError("current allocator PID is absent from its Main-owned family receipt")
    result = receipt.allocated_bytes - recorded + max(recorded, current)
    return _integer(result, "family bytes with fresh current allocation")

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

