"""Pay once for two bounded, independently verified cold KV reads."""
from bisect import bisect_right
from functools import lru_cache
import gc
import platform
import sys
from weakref import ref

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from . import jsonl_span_runtime as _observer
from .device_resources import DeviceResourceAdmissionError, DeviceResourceManager
from .execution_instrumentation import callback_code_tree, python_callbacks_clear
from .offload import NeuralStateResourcePause, ResourcePolicy, _POLICY_RESOURCE_LEASE_NATIVE_CLASS
from .shared_resource_ledger import SharedAllocationLease, SharedQuotaPause, SharedResourceLedger
from .trusted_backend_extensions import ordinary_native_observers_qualified


_POLICY = tuple((name, fn, code, id(code)) for name in ("reserve_ram", "status", "_project_device_ram_demand", "require_device")
    for fn in (getattr(ResourcePolicy, name),) for code in (fn.__code__,))
_MPS_MANAGER = tuple((name, fn, code, id(code)) for name in ("require_device", "device_budget", "apply_allocator_limit")
    for fn in (getattr(DeviceResourceManager, name),) for code in (fn.__code__,))
_LEDGER_RESERVE = SharedResourceLedger.reserve
_LEDGER_RESERVE_CODE = _LEDGER_RESERVE.__code__
_LEDGER_RESERVE_ADDRESS = id(_LEDGER_RESERVE_CODE)
_FRAGMENT_LABEL = "bounded paired cold KV page range"
_WIDE_FRAGMENT_LIMIT = 16
_ORDINARY_FRAGMENT_LIMIT = 32
_FRAGMENT_WINDOW_BYTES = 1024**2
_LARGE_ORDINARY_WINDOW_BYTES = 4 * _FRAGMENT_WINDOW_BYTES
_LEGACY_FRAGMENT_LIMIT = 8
_SPLIT_FILE_LIMIT = _LEGACY_FRAGMENT_LIMIT
_COMPACT_HOST_MIN = 512 * 1024
_COMPACT_TORCH_REVISION = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
_COMPACT_CONTIGUOUS = torch.Tensor.is_contiguous
_COMPACT_SLICE = torch.Tensor.__getitem__


@lru_cache(maxsize=1)
def _qualified_runtime():
    if (sys.platform != "darwin" or sys.implementation.name != "cpython" or platform.machine() != "arm64"
            or sys.version_info[:3] != (3, 11, 9) or torch.__version__ != "2.10.0" or platform.mac_ver()[0] != "26.3"):
        return False
    from .execution_compatibility import _darwin_hardware_value
    return _darwin_hardware_value("machdep.cpu.brand_string") == "Apple M1"


def _quiet():
    return (not gc.callbacks and ordinary_native_observers_qualified() and python_callbacks_clear(_CODES)
        and not torch.is_grad_enabled() and _get_current_dispatch_mode() is None
        and not torch.overrides._get_current_function_mode_stack() and not torch.autograd._profiler_enabled()
        and not torch._C._are_functorch_transforms_active() and not torch.jit.is_tracing()
        and not torch.jit.is_scripting() and not torch.compiler.is_compiling())


def _current_policy(policy):
    return (type(policy) is ResourcePolicy and policy.reading_provider is None and _observer.configured()
        and type(policy._shared_ledger_instance) is SharedResourceLedger
        and all(name not in vars(policy) and getattr(ResourcePolicy, name) is fn and _observer.matches(fn, address)
            for name, fn, _code, address in _POLICY))


def _original_mps_manager(policy):
    manager = policy.device_resources
    return (type(manager) is DeviceResourceManager and manager.policy is policy and manager.topology_provider is None
        and not callable(manager.regional_execution_provider)
        and not (manager.settings.get("regionalExecution") or {}).get("enabled")
        and not any(entry.get("autoIncrease") and entry.get("deviceId") in {"ram:system", "mps:0"}
            for entry in manager.settings["allocations"])
        and all(name not in vars(manager) and getattr(DeviceResourceManager, name) is fn and _observer.matches(fn, address)
            for name, fn, _code, address in _MPS_MANAGER))


def _current_readers(paging, pager, key, value):
    return ("read" not in vars(key) and "read" not in vars(value)
        and "read_page_range" not in vars(pager) and "_read_fixed_activity_page" not in vars(pager)
        and all(getattr(owner, name) is fn and _observer.matches(fn, address)
            and _observer.matches(body, body_address)
            for owner, name, fn, body, _code, address, _body_code, body_address in paging._COLD_PAIR_METHODS))


def _current_split_readers(paging, pager, key, value):
    return ("read_split_page_range" not in vars(pager)
        and "_split_predecessor" not in vars(key) and "_split_predecessor" not in vars(value)
        and all(getattr(owner, name) is fn and _observer.matches(fn, address)
            and _observer.matches(body, body_address)
            for owner, name, fn, body, _code, address, _body_code, body_address in paging._COLD_PAIR_SPLIT_METHODS))


def _current_resident_copy(paging, pager):
    return ("_copy" not in vars(pager)
        and all(getattr(owner, name) is fn and _observer.matches(fn, address)
            and _observer.matches(body, body_address)
            for owner, name, fn, body, _code, address, _body_code, body_address in paging._COLD_PAIR_COPY))


def _current_compact_host_readers(paging, pager):
    return (torch.version.git_version == _COMPACT_TORCH_REVISION and _current_resident_copy(paging, pager)
        and all(name not in vars(pager) and getattr(owner, name) is fn and _observer.matches(fn, address)
            and _observer.matches(body, body_address)
            for owner, name, fn, body, address, body_address in paging._COLD_PAIR_HOST_READERS))


def _compact_mps_tail_is_dense(tensor):
    return (type(tensor) is torch.Tensor and tensor.device.type == "cpu" and tensor.dtype == torch.float32
        and torch.Tensor.__getitem__ is _COMPACT_SLICE and torch.Tensor.is_contiguous is _COMPACT_CONTIGUOUS
        and _COMPACT_CONTIGUOUS(tensor))


def _compact_mps_host_amount(plans):
    # All earlier host payloads may remain live. The current ordinary
    # fragment needs its original two-payload scratch allowance. The final
    # assembly is device-only. Do not assume Python has dropped earlier views.
    previous, peak = 0, 0
    for part in plans:
        if part[0].capacity is not None:
            return None
        if len(part) == 5:
            # The resident storage already has its own pager charge. A
            # non-dense CPU source might need a new contiguous upload buffer.
            tensor = part[4]()
            if tensor is not part[0].tensor or not _compact_mps_tail_is_dense(tensor):
                return None
            continue
        if len(part) != 4:
            return None
        count = part[3]
        peak = max(peak, previous + 2 * count)
        previous += count
    return peak


def _large_ordinary_bytes(pager):
    return min(_LARGE_ORDINARY_WINDOW_BYTES, pager.device_tile_budget_bytes // 4)


def _plan(sequence, start, end, pager, paging, *, allow_large_single=False):
    if (type(sequence) is not paging.PagedTensorSequence or sequence.pager is not pager
            or sequence.dtype != torch.float32 or sequence._closed or sequence._close_pending
            or getattr(sequence, "_tail_retirement_pending", False)
            or type(sequence.pages) is not list or type(sequence.ends) is not list
            or len(sequence.pages) != len(sequence.ends) or end > sequence.length):
        return None
    index = bisect_right(sequence.ends, start)
    if index >= len(sequence.pages) or sequence.ends[index] < end:
        return None
    previous = sequence.ends[index - 1] if index else 0
    page = pager._pages.get(sequence.pages[index])
    if (type(page) is not paging._ActivityPage or page.tensor is not None or not page.shape
            or page.dtype != torch.float32 or not 0 <= start - previous < end - previous <= page.shape[0]
            or page.size <= 0 or page.size % page.shape[0]):
        return None
    count = (end - start) * (page.size // page.shape[0])
    if 0 < count <= _FRAGMENT_WINDOW_BYTES:
        return page, start - previous, end - previous, count
    if (allow_large_single and page.capacity is None and not getattr(sequence, "_has_split_layout", False)
            and _FRAGMENT_WINDOW_BYTES < count <= _large_ordinary_bytes(pager)):
        return page, start - previous, end - previous, count
    return None


def _resident_extent(page, start, end, paging):
    # A CPU-resident slice creates no new host payload. On MPS it still
    # uses its original upload. Don't hold a strong view across a callback.
    if type(page) is not paging._ActivityPage or page.capacity is not None or page.dtype != torch.float32:
        return None
    tensor = page.tensor
    if (type(tensor) is not torch.Tensor or tensor.device.type != "cpu" or tensor.dtype != page.dtype
            or tensor.layout != torch.strided or not page.shape or tuple(tensor.shape) != page.shape
            or not 0 <= start < end <= page.shape[0] or page.size != tensor.numel() * tensor.element_size()):
        return None
    count = (end - start) * (page.size // page.shape[0])
    return count if 0 < count <= 1024**2 else None


def _split_fragment_plan(sequence, start, end, pager, paging):
    """Mirror the original logical seam grouping; never plan two uploads for it."""
    if (sequence.pager is not pager or sequence.dtype != torch.float32 or sequence._closed
            or sequence._close_pending or getattr(sequence, "_tail_retirement_pending", False)
            or type(sequence.pages) is not list or type(sequence.ends) is not list
            or len(sequence.pages) != len(sequence.ends) or end > sequence.length):
        return None
    index = bisect_right(sequence.ends, start)
    pieces, total, files = [], 0, 0
    while start < end and index < len(sequence.ends):
        previous = sequence.ends[index - 1] if index else 0
        stop = min(end, sequence.ends[index])
        if stop < end and index + 1 < len(sequence.pages) and sequence._split_predecessor(index + 1):
            seam = stop
            stop = min(end, sequence.ends[index + 1])
            left = _plan(sequence, start, seam, pager, paging)
            right = _plan(sequence, seam, stop, pager, paging)
            if left is None or right is None:
                return None
            prefix, suffix = left[0], right[0]
            if (prefix is suffix or left[2] != prefix.shape[0] or right[1] != 0
                    or prefix.shape[1:] != suffix.shape[1:]
                    or prefix.size // prefix.shape[0] != suffix.size // suffix.shape[0]):
                return None
            fragment = ((prefix, suffix), left[1], right[2], left[-1] + right[-1])
            files += 2
            index += 2
        else:
            fragment = _plan(sequence, start, stop, pager, paging)
            if fragment is None:
                return None
            files += 1
            index += 1
        total += fragment[-1]
        if files > _SPLIT_FILE_LIMIT or total > 1024**2 or start < previous or stop <= start:
            return None
        pieces.append(fragment)
        start = stop
    return tuple(pieces) if start == end else None


def _fragment_plan(sequence, start, end, pager, paging, known, *, resident_tail=False):
    if known is not None:
        return (known,)
    if getattr(sequence, "_has_split_layout", False):
        return _split_fragment_plan(sequence, start, end, pager, paging)
    if (sequence.pager is not pager or type(sequence.pages) is not list or type(sequence.ends) is not list
            or len(sequence.pages) != len(sequence.ends)):
        return None
    index = bisect_right(sequence.ends, start)
    if index >= len(sequence.ends) or sequence.ends[index] >= end:
        return None  # A hot, malformed, or declined single page is not a fragment candidate.
    pieces, total = [], 0
    limit, extended = _WIDE_FRAGMENT_LIMIT, False
    byte_limit = _FRAGMENT_WINDOW_BYTES
    while index < len(sequence.ends) and len(pieces) < limit:
        # Keep the original four-fragment preflight on unsupported or
        # observed paths. Every fragment keeps its original source checks
        # and the window still needs its own original native admission.
        if len(pieces) == 4 and (not _qualified_runtime() or not _quiet()):
            return None
        if len(pieces) == _LEGACY_FRAGMENT_LIMIT:
            # Try the wider window only if it can finish. Fixed, split and
            # resident-tail layouts keep the earlier length limit.
            boundary = index + limit - _LEGACY_FRAGMENT_LIMIT - 1
            if boundary < len(sequence.ends):
                covered = sequence.ends[boundary]
                if type(covered) is int and type(end) is int and covered < end:
                    boundary = min(len(sequence.ends) - 1,
                        index + _ORDINARY_FRAGMENT_LIMIT - _LEGACY_FRAGMENT_LIMIT - 1)
                    covered = sequence.ends[boundary]
                    if (limit >= _ORDINARY_FRAGMENT_LIMIT or type(covered) is not int or covered < end
                            or any(len(part) != 4 or part[0].capacity is not None for part in pieces)):
                        return None
                    if covered == end:
                        tail = pager._pages.get(sequence.pages[boundary])
                        if type(tail) is not paging._ActivityPage or tail.capacity is not None or tail.tensor is not None:
                            return None
                    limit, extended = _ORDINARY_FRAGMENT_LIMIT, True
        stop = min(end, sequence.ends[index])
        fragment = _plan(sequence, start, stop, pager, paging)
        if extended and (fragment is None or fragment[0].capacity is not None):
            return None
        if fragment is None:
            if (not resident_tail or not _qualified_runtime() or not _quiet()
                    or not _current_resident_copy(paging, pager)):
                return None
            page = pager._pages.get(sequence.pages[index])
            previous = sequence.ends[index - 1] if index else 0
            size = _resident_extent(page, start - previous, stop - previous, paging)
            if size is None:
                return None
            fragment = (page, start - previous, stop - previous, size, ref(page.tensor))
        elif pieces and len(pieces[-1]) == 5:
            return None  # Only an ordinary resident append tail is qualified.
        total += fragment[3]
        if total > byte_limit:
            if byte_limit != _FRAGMENT_WINDOW_BYTES:
                return None
            # Only already-governed raw tiles widen. Four times one side
            # must still fit the existing compute tile bound, and the
            # actual shared host grant is attempted separately.
            byte_limit = _large_ordinary_bytes(pager)
            if (total > byte_limit or len(fragment) != 4 or fragment[0].capacity is not None
                    or (not extended and any(len(part) != 4 or part[0].capacity is not None for part in pieces))):
                return None
            extended = True
        pieces.append(fragment)
        if stop == end:
            return tuple(pieces)
        start = stop
        index += 1
    return None


def _ordinary_fragment_ledger(policy):
    # A changed ledger can have arbitrary admission/reclaim side effects.
    ledger = policy._shared_ledger_instance
    manager = policy.device_resources
    if manager is not None and (type(manager) is not DeviceResourceManager or manager.topology_provider is not None
            or manager.policy is not policy or any(entry.get("deviceId") == "ram:system" and entry.get("autoIncrease")
                for entry in manager.settings["allocations"])):
        return False
    return ("reserve" not in vars(ledger) and SharedResourceLedger.reserve is _LEDGER_RESERVE
        and _observer.matches(_LEDGER_RESERVE, _LEDGER_RESERVE_ADDRESS))


def _fragment_admission_receipt(holder, error, label):
    """Capture original return evidence before a caller can clear tracebacks."""
    policy, ledger = holder.policy, holder.policy._shared_ledger_instance
    trace, policy_frame = error.__traceback__, None
    while trace is not None:
        frame = trace.tb_frame
        values = frame.f_locals
        if (frame.f_code is _POLICY[0][2] and values.get("self") is policy
                and values.get("operation") == label and values.get("estimated_bytes") == holder.amount
                and values.get("_optional_coalesced") is True):
            raw = values.get("lease")
            if type(raw) is SharedAllocationLease and raw.ledger is ledger and raw.kind == "ram":
                return "issued", raw
            policy_frame = frame
        elif (frame.f_code is _LEDGER_RESERVE_CODE and values.get("self") is ledger
                and values.get("owner") == policy.shared_resource_owner_id and values.get("kind") == "ram"
                and values.get("byte_count") == holder.amount):
            raw = values.get("lease")
            if type(raw) is SharedAllocationLease and raw.ledger is ledger and raw.kind == "ram":
                return "issued", raw
        trace = trace.tb_next
    if policy_frame is None:
        return None
    values = policy_frame.f_locals
    if "result" not in values:
        # The original wrapper is created before the first ledger call.
        # An earlier exception cannot carry grant custody, but only canonical
        # pressure is an ordinary fallback, never Stop or an arbitrary error.
        status = values.get("status")
        denied = (type(error) is NeuralStateResourcePause and getattr(error, "retirement_owner", None) is None
            and type(status) is dict and status == error.status and status.get("memoryPressure") is True)
        return "before-ledger", denied
    cause = error.__cause__
    if type(error) is not NeuralStateResourcePause or type(cause) is not SharedQuotaPause or getattr(error, "retirement_owner", None) is not None:
        return None
    trace = cause.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        values = frame.f_locals
        if (frame.f_code is _LEDGER_RESERVE_CODE and values.get("self") is ledger
                and values.get("owner") == policy.shared_resource_owner_id and values.get("kind") == "ram"
                and values.get("byte_count") == holder.amount):
            raw = values.get("lease")
            if type(raw) is not SharedAllocationLease or raw.ledger is not ledger or raw.kind != "ram":
                return None
            return "atomic-quota", raw
        trace = trace.tb_next
    return None


def _fragment_denial_or_recover(holder, error, label):
    """Recover only the original RAM token; never retry an unacknowledged grant."""
    if error is not holder._fragment_admission_error or label != _FRAGMENT_LABEL:
        return False
    receipt = holder._fragment_admission_receipt
    if receipt is None:
        return False
    kind, argument = receipt
    if kind == "before-ledger":
        holder._fragment_admission_pending = False
        return argument
    raw = argument
    if kind == "issued":
        holder.lease = raw
    else:
        # If this proof query stops or refuses, keep the exact receipt, not
        # a traceback or a guessed recreation of the original grant.
        with raw.ledger._transaction() as db:
            present = db.execute("SELECT 1 FROM leases WHERE token=?", (raw.token,)).fetchone()
        if present is not None:
            holder.lease = raw  # Quota wrapping cannot hide a committed owner.
    holder._fragment_admission_pending = False
    return holder.lease is None


class _Pair:
    fragment_sources = None
    split_fragments = False
    resident_tail = False
    compact_host = False
    _fragment_admission_pending, _fragment_admission_error, _fragment_admission_receipt = False, None, None

    def __init__(self, pager, policy, plans, device, *, fragment_sources=None, fragment_sizes=None,
                 split_fragments=False, cold_sizes=None, consider_compact_host=False):
        self.pager, self.policy, self.plans, self.device = pager, policy, plans, device
        if fragment_sources is not None:
            self.fragment_sources = fragment_sources
        if split_fragments:
            self.split_fragments = True
        left, right = (plans[0][-1], plans[1][-1]) if fragment_sizes is None else fragment_sizes
        # All original pieces still exist when each side uses its original
        # concat. Left is retained while assembling right; no K/V payload is
        # cached and no arithmetic, descriptor proof, or transfer is skipped.
        if cold_sizes is None:
            self.amount = max(2 * left, left + 2 * right)
        else:
            self.resident_tail = True
            if device.type == "cpu":
                # The assembled host output still includes all tokens;
                # only cold inputs require temporary storage before concat.
                self.amount = max(left + cold_sizes[0], left + right + cold_sizes[1])
            else:
                # All assembled storage is on MPS, under its ordinary
                # admission. Retain the cold path's conservative host
                # scratch formula on the cold payloads alone.
                self.amount = max(2 * cold_sizes[0], cold_sizes[0] + 2 * cold_sizes[1])
        self._consider_compact_host = consider_compact_host and self.amount >= _COMPACT_HOST_MIN
        self._closing_host_charge = 0
        self._host_charge_attempted = False
        self.lease, self.used, self.total = None, 0, 0
        self.enabled = True
        self._retirement_next, self._retirement_pending = None, False

    def before_fragment(self):
        if not self.enabled:
            return False
        from . import working_attention_paging as paging
        if (_quiet() and _current_readers(paging, self.pager, *self.fragment_sources)
                and (not self.split_fragments or _current_split_readers(paging, self.pager, *self.fragment_sources))
                and (not self.resident_tail or _current_resident_copy(paging, self.pager))
                and (not self.resident_tail or self.device.type != "mps" or _original_mps_manager(self.policy))
                and (not self.compact_host or _current_compact_host_readers(paging, self.pager))
                and _current_policy(self.policy) and _ordinary_fragment_ledger(self.policy)):
            return True
        self.stop_using()
        return False

    def take_resident(self, pager, page, start, end, device):
        if (not self.resident_tail or not self.enabled or self.lease is None
                or pager is not self.pager or pager.resource_policy is not self.policy
                or device != self.device or self.used >= len(self.plans)):
            return False
        expected = self.plans[self.used]
        if (len(expected) != 5 or expected[0] is not page or (start, end) != expected[1:3]
                or expected[4]() is not page.tensor or not self.before_fragment()):
            return False
        from . import working_attention_paging as paging
        if (_resident_extent(page, start, end, paging) != expected[3]
                or (self.compact_host and not _compact_mps_tail_is_dense(page.tensor))):
            return False
        self.used += 1
        return True

    def resident_fits_compact(self, page, tensor):
        return (_quiet() and self.plans[self.used - 1][4]() is page.tensor
                and _compact_mps_tail_is_dense(tensor))

    def claim(self, pager, page, start, end, count, *, suffix=None):
        if not self.enabled:
            return False
        if self.used < len(self.plans):
            expected = self.plans[self.used]
            extent = expected[0]
            same_extent = page is extent if suffix is None else (
                type(extent) is tuple and extent[0] is page and extent[1] is suffix)
            if (pager is self.pager and pager.resource_policy is self.policy and same_extent
                    and (start, end, count) == expected[1:] and _quiet() and _current_policy(self.policy)
                    and (self.device.type == "cpu" or _original_mps_manager(self.policy))
                    and (self.fragment_sources is None or self.before_fragment())):
                if self.lease is None:
                    # Arrive here only after the original K reader's Stop and
                    # range checks, at its existing RAM admission boundary.
                    if self.fragment_sources is None:
                        try:
                            self.lease = self.policy.reserve_ram(self.amount, "bounded paired cold KV fragments")
                        except (NeuralStateResourcePause, MemoryError) as error:
                            from .measured_cooperative_search import candidate_capacity_denied
                            if not candidate_capacity_denied(error):
                                raise
                            self.enabled = False
                            return False
                    elif not self._try_fragment_admission():
                        if not self._try_smaller_host_window():
                            self.enabled = False
                            return False
                    if (not _quiet() or not _current_policy(self.policy)
                            or self.device.type == "mps" and not _original_mps_manager(self.policy)
                            or self.fragment_sources is not None and not self.before_fragment()):
                        self.stop_using()
                        return False
                self.used += 1
                return True
        # Source or observer changed after admission. A completed first read
        # is retained; the original reader now pays for just its next read.
        self.stop_using()
        return False

    def _try_fragment_admission(self):
        self._fragment_admission_pending = True
        try:
            self.lease = self.policy.reserve_ram(self.amount, _FRAGMENT_LABEL, _optional_coalesced=True)
            self._fragment_admission_pending = False
            return True
        except BaseException as error:
            self._fragment_admission_error = error
            known_denial = False
            try:
                self._fragment_admission_receipt = _fragment_admission_receipt(self, error, _FRAGMENT_LABEL)
                known_denial = _fragment_denial_or_recover(self, error, _FRAGMENT_LABEL)
            except BaseException as proof:
                error.fragment_admission_proof_error = proof
            if not known_denial:
                raise
            self._fragment_admission_error = self._fragment_admission_receipt = None
            return False

    def _try_smaller_host_window(self):
        if (not self._consider_compact_host or self.compact_host
                or _observer.profile() is not None or _observer.trace() is not None):
            return False
        from . import working_attention_paging as paging
        if (not self.before_fragment() or not _original_mps_manager(self.policy)
                or not _current_compact_host_readers(paging, self.pager)):
            return False
        try:
            compact = _compact_mps_host_amount(self.plans)
        except MemoryError:
            return False
        if compact is None or not 0 < compact < self.amount:
            return False
        self.compact_host = True
        self.amount = compact
        return self._try_fragment_admission()

    def materialized(self, count):
        self.total += count

    def upload_if_owned(self, tensor, device, count):
        from . import working_attention_paging as paging

        # Check again after the real file callbacks. A changed transfer must
        # see its stock arguments and already-settled host allocation.
        if (self.lease is None or device != self.device or device.type != "mps"
                or not _quiet() or not _current_policy(self.policy) or not _original_mps_manager(self.policy)
                or "_copy" in vars(self.pager) or not all(getattr(owner, name) is fn
                    and _observer.matches(fn, address) and _observer.matches(body, body_address)
                    for owner, name, fn, body, _code, address, _body_code, body_address in paging._COLD_PAIR_COPY)):
            self.stop_using(abandoned=True)
            return self.pager._copy(tensor, device)
        uploaded = self.pager._copy(tensor, device, _cold_pair=self)
        if self.lease is not None:
            # The stock non-blocking=False blit is complete. Only the GPU
            # result survives this CPU payload's method; its original device
            # path owns its accounting, not the borrowed host grant.
            self.total -= count
        return uploaded

    def settle_before_device_retry(self, error, requested):
        status = error.status
        if (self.lease is None or not isinstance(error.__cause__, DeviceResourceAdmissionError)
                or status.get("backend") != "mps" or status.get("enabled") is not True
                or status.get("capacityMeasured") is not True or type(status.get("remainingBytes")) is not int
                or requested <= status["remainingBytes"]):
            return False
        self.stop_using(abandoned=True)
        return True

    def _settle_host_charge(self):
        charge = self._closing_host_charge
        if self._host_charge_attempted:
            # A lost commit acknowledgement is not evidence that this
            # materialization needs another commit or a different grant.
            lease = self.lease
            raw = lease._lease if type(lease) is _POLICY_RESOURCE_LEASE_NATIVE_CLASS else lease
            if (type(raw) is not SharedAllocationLease or raw.kind != "ram"
                    or raw.ledger is not self.policy._shared_ledger_instance):
                raise RuntimeError("cold KV host charge lost its original RAM token")
            ledger = raw.ledger
            with ledger._transaction() as db:
                row = db.execute("SELECT owner,kind,pid,session,state,bytes FROM leases WHERE token=?",
                    (raw.token,)).fetchone()
            if row is not None:
                if row[:4] != (self.policy.shared_resource_owner_id, "ram", ledger.pid, ledger.session):
                    raise RuntimeError("cold KV host charge no longer belongs to its original RAM owner")
                if row[4:] == ("allocated", charge):
                    charge = 0
                elif row[4] != "pending" or row[5] < charge:
                    raise RuntimeError("cold KV host charge has an incompatible ledger receipt")
            else:
                # A verified memory sample can retire an allocated row. A
                # missing original token must never be reconstructed here.
                charge = 0
        if charge:
            self._host_charge_attempted = True
            self.lease.mark_allocated(charge)
        self._closing_host_charge = 0
        self._host_charge_attempted = False

    def close_activity_files(self):
        # Compatible with this pager's existing intrusive retry list. This
        # holder has no descriptors: it retires only its exact RAM grant.
        if self._fragment_admission_pending and self.lease is None:
            original = self._fragment_admission_error
            if original is not None:
                _fragment_denial_or_recover(self, original, _FRAGMENT_LABEL)
            if self._fragment_admission_pending and self.lease is None:
                raise RuntimeError("cold KV page-range admission acknowledgement is still unknown") from original
        if self.lease is not None:
            if self._closing_host_charge:
                self._settle_host_charge()
            self.lease.release()
            self.lease = None
        if self.fragment_sources is not None:
            self._fragment_admission_pending, self._fragment_admission_error, self._fragment_admission_receipt = False, None, None

    def retire(self):
        try:
            self.close_activity_files()
        except BaseException as error:
            self._defer_retirement(error)
            raise

    def _defer_retirement(self, error):
        self.pager._defer_activity_reader(self)
        if getattr(error, "retirement_owner", None) is None:
            error.retirement_owner = self.pager

    def stop_using(self, *, abandoned=False):
        self.enabled = False
        if self.lease is not None:
            total, self.total = self.total, 0
            if self.compact_host and (abandoned or total or self.used != len(self.plans)):
                # Unverified callback/fallback can leave earlier host views
                # live. Keep the admitted peak until a native RAM sample.
                self._closing_host_charge = self.amount
            elif total:
                self._closing_host_charge = total
                # Keep the original successful charge BEFORE retirement.
                # Only a refusal transfers this exact holder to cleanup.
                try:
                    self._settle_host_charge()
                except BaseException as error:
                    self._defer_retirement(error)
                    raise
            self.retire()


def maybe_read_pair(pager, key, value, start, end, device, dtype):
    from . import working_attention_paging as paging
    from .operation_auto_registry import PRIVATE_OPERATION
    from .regional_execution import _ACTIVE_REGIONAL

    if (type(pager) is not paging.WorkingAttentionPager or device.type not in ("cpu", "mps") or dtype != torch.float32
            or type(key) is not paging.PagedTensorSequence or type(value) is not paging.PagedTensorSequence
            or key is value or PRIVATE_OPERATION.get() or _ACTIVE_REGIONAL.get() is not None
            or "read" in vars(key) or "read" in vars(value) or "read_page_range" in vars(pager)
            or "_read_fixed_activity_page" in vars(pager)):
        return None
    policy = pager.resource_policy
    if not _current_policy(policy) or device.type == "mps" and ("_copy" in vars(pager) or not _original_mps_manager(policy)):
        return None
    with pager._state_lock:
        if pager._closed or pager._closing or pager._deferred_activity_readers is not None:
            return None
        left = _plan(key, start, end, pager, paging, allow_large_single=True)
        right = _plan(value, start, end, pager, paging, allow_large_single=True)
        large_single = ((left is not None and left[3] > _FRAGMENT_WINDOW_BYTES)
            or (right is not None and right[3] > _FRAGMENT_WINDOW_BYTES))
        fragment_sources = fragment_sizes = None
        cold_sizes = None
        split_fragments = False
        if left is None or right is None or large_single:
            # Metal still uses each original admitted upload. A refused
            # device admission settles only this optional host window and
            # retries the same upload without re-reading its fragment.
            split_layout = (getattr(key, "_has_split_layout", False) or getattr(value, "_has_split_layout", False))
            if split_layout and (large_single or not _qualified_runtime() or not _quiet()
                    or not _current_split_readers(paging, pager, key, value)):
                return None
            resident_tail = not split_layout
            keys = _fragment_plan(key, start, end, pager, paging, left, resident_tail=resident_tail)
            values = _fragment_plan(value, start, end, pager, paging, right, resident_tail=resident_tail)
            if (not keys or not values or not _qualified_runtime() or not _quiet()
                    or not _ordinary_fragment_ledger(policy)):
                return None
            plans = keys + values
            split_fragments = split_layout
            fragment_sizes = tuple(sum(part[3] for part in parts) for parts in (keys, values))
            if (not split_fragments and (max(len(keys), len(values)) > _WIDE_FRAGMENT_LIMIT
                    or max(fragment_sizes) > _FRAGMENT_WINDOW_BYTES)
                    and any(len(part) != 4 or part[0].capacity is not None for part in plans)):
                return None
            if split_fragments:
                def sources(parts):
                    return tuple(page for part in parts for page in
                        (part[0] if type(part[0]) is tuple else (part[0],)))
                left_pages, right_pages = sources(keys), sources(values)
                if any(a is b for a in left_pages for b in right_pages):
                    return None
            elif any(a[0] is b[0] for a in keys for b in values):
                return None
            fragment_sources = (key, value)
            if any(len(part) == 5 for part in plans):
                cold = tuple(tuple(part for part in parts if len(part) == 4) for parts in (keys, values))
                if min(map(len, cold)) < 2:
                    # The same window also pays for one ordinary spill on
                    # each side followed by one or two resident fragments.
                    # Fixed extents, asymmetric and wholly resident plans
                    # with fewer than two cold pieces still read literally.
                    if (len(cold[0]) != 1 or len(cold[1]) != 1
                            or len(keys) != len(values) or len(keys) not in (2, 3)
                            or cold[0][0][0].capacity is not None or cold[1][0][0].capacity is not None):
                        return None
                cold_sizes = tuple(sum(part[3] for part in parts) for parts in cold)
        elif left[0] is right[0] or not _qualified_runtime() or not _quiet():
            return None
        else:
            plans = (left, right)
        if not _current_readers(paging, pager, key, value):
            return None
        compact = device.type == "mps" and fragment_sources is not None and not split_fragments
        hold = (_Pair(pager, policy, plans, device) if fragment_sources is None else
            _Pair(pager, policy, plans, device, fragment_sources=fragment_sources, fragment_sizes=fragment_sizes,
                  split_fragments=split_fragments, cold_sizes=cold_sizes, consider_compact_host=compact))
        k = v = None
        try:
            if not _quiet() or not _current_readers(paging, pager, key, value):
                hold.stop_using()
                return None
            k = key.read(start, end, device, _cold_pair=hold).to(dtype)
            if hold.resident_tail and hold.lease is not None and device.type == "cpu":
                # The inputs were charged only for cold payloads. Now the
                # ordinary concat owns a complete K result, including the
                # resident views' part. This is also the receipt if V falls
                # back after its original callbacks.
                hold.total = fragment_sizes[0]
            if _quiet() and _current_readers(paging, pager, key, value):
                v = value.read(start, end, device, _cold_pair=hold).to(dtype)
            else:
                hold.stop_using()
                v = paging._read(value, start, end, device).to(dtype)
            if hold.resident_tail and hold.lease is not None and device.type == "cpu":
                hold.total = sum(fragment_sizes)
            hold.stop_using()
            return k, v
        except BaseException as error:
            k = v = None
            if not hold._retirement_pending:
                try:
                    if hold.compact_host and hold.lease is not None:
                        hold._closing_host_charge = hold.amount
                    hold.retire()
                except BaseException as cleanup:
                    if getattr(error, "cleanup_error", None) is None:
                        error.cleanup_error = cleanup
                    if getattr(error, "retirement_owner", None) is None:
                        error.retirement_owner = pager
            raise


_CODES = callback_code_tree((_quiet.__code__, _current_policy.__code__, _current_readers.__code__, _current_resident_copy.__code__,
    _current_compact_host_readers.__code__, _compact_mps_host_amount.__code__, _compact_mps_tail_is_dense.__code__,
    _original_mps_manager.__code__, _ordinary_fragment_ledger.__code__, _Pair.before_fragment.__code__,
    _Pair.claim.__code__, _Pair._try_fragment_admission.__code__, _Pair._try_smaller_host_window.__code__,
    _Pair.take_resident.__code__, _Pair.resident_fits_compact.__code__, _Pair.upload_if_owned.__code__,
    _Pair._settle_host_charge.__code__, maybe_read_pair.__code__))
