"""Privately born Basic row embeddings and transposed column codebooks.

The SAME BasicPackedOwner owns canonical radix3/F16 streams. Roles, padding,
layout and module-child identities are sealed before callbacks; they are not
mutable fields/serialized capabilities. This module does not grant whole-
brain coverage, publish a Root fate or create an alternate learned store.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import gc
import platform
import sys
import threading
import weakref
from uuid import uuid4

import torch

from .basic_best_work_reads import host_read
from .basic_packed_owner import (BasicPackedOwner, BasicOwnerCleanupPending, BasicSourceIntegrityError,
    _OWNERS, _Fence, _tensor_binding, _BasicOutputStorage, _safe_bytes)
from .basic_table_layout import BasicTableDeclaration, validate_table_declaration
from .basic_activity import activity_binding, activity_geometry, logical_digest, indices_binding, indices_digest
from .basic_table_kernel import (BASIC_TABLE_SCRATCH_BYTES, BASIC_TABLE_EXPORTS, basic_table_library_name, load_basic_table_kernel)
from .basic_kernel_bindings import capture_basic_kernel_bindings, require_basic_kernel_bindings
from .basic_native_kernel import require_basic_kernel_success
from .offload import NeuralStateResourcePause, ResourcePolicy, _PolicyResourceLease
from .shared_resource_ledger import SharedAllocationLease, SharedResourceLedger, SharedQuotaPause
from .native_core_paging import NativeCorePager, _ACTIVITY_OBSERVATION, _NativeCpuSourcePin
from . import jsonl_span_runtime as _share_observer
from .device_resources import DeviceResourceManager
from .trusted_backend_extensions import ordinary_native_observers_qualified


_KEY = object()
_VIEWS = weakref.WeakKeyDictionary()
_OWNER_VIEWS = weakref.WeakKeyDictionary()
_READS, _RAM_OWNERS = weakref.WeakSet(), weakref.WeakSet()
_RAM_PENDING, _KERNELS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_GEOMETRY, _WORKSPACE = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_READ_ORIGINS = weakref.WeakKeyDictionary()
_CODE_BINDINGS = weakref.WeakKeyDictionary()  # A binding/library never retains its holder key.
_INDEX_OUTPUTS=weakref.WeakKeyDictionary()
_CANONICAL_RAM = ResourcePolicy.reserve_ram
_CANONICAL_LEDGER_RAM = SharedResourceLedger.reserve
_CANONICAL_PIN=NativeCorePager.pin_cpu_source
_SINGLE_TABLE=ContextVar("omni_basic_single_embedding_admission", default=None)
_WORKSPACE_FULL_RANGE = ContextVar("omni_basic_paid_workspace_range", default=None)
_PREPAID_RANGE = ContextVar("omni_basic_prepaid_range_join", default=None)
# (range rows, width) in actual range→embedding component measurements.
_WORKSPACE_RANGE_GEOMETRIES = frozenset({(8, 128), (8, 256), (16, 256), (32, 512),
    (32, 672), (64, 672), (64, 1024), (96, 1024)})
# Apply the outer prepay only where it also beats the already joined gather.
_RANGE_PREPAY_GEOMETRIES = frozenset({(8, 256), (16, 256), (64, 1024), (96, 1024)})
# Measured complete Basic decoder input embedding calls at worker-default
# four CPU threads. These are optional grants, not prompt or table limits.
_SHORT_DECODER_INPUT_GEOMETRIES = frozenset({(2, 128), (4, 128), (2, 256), (4, 256),
    (2, 512), (4, 512)})
_SHORT_DECODER_INPUT_MAPPED = frozenset({(2, 256)})
_TABLE_LOANS=weakref.WeakKeyDictionary()


def _known_table_ram_refusal(error, policy, amount, purpose):
    """Known no-grant fate, not allocation authority or a numeric override.

    Besides the canonical policy's pre-lease pressure branch, an actual
    canonical atomic-ledger refusal has its own original random token. Match
    BOTH lexical frames and prove that exact token absent from the real DB.
    Any SQL/read/unknown-wrapper failure stays retained, never assumed safe.
    """
    from .basic_batch_snapshot import _known_ram_refusal
    if _known_ram_refusal(error, policy): return True
    from .offload import NeuralStateResourcePause
    if type(error) is not NeuralStateResourcePause or type(error.__cause__) is not SharedQuotaPause: return False
    trace, policy_frame = error.__traceback__, None
    while trace is not None:
        frame = trace.tb_frame
        if (frame.f_code is _CANONICAL_RAM.__code__ and frame.f_locals.get("self") is policy
                and frame.f_locals.get("operation") == purpose and frame.f_locals.get("estimated_bytes") == amount
                and "lease" not in frame.f_locals): policy_frame = frame
        trace = trace.tb_next
    if policy_frame is None: return False
    trace = error.__cause__.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        values = frame.f_locals
        if (frame.f_code is _CANONICAL_LEDGER_RAM.__code__ and values.get("self") is policy.shared_ledger
                and values.get("owner") == policy.shared_resource_owner_id and values.get("kind") == "ram"
                and values.get("byte_count") == amount):
            token = values.get("token")
            if type(token) is not str or len(token) != 32: return False
            with policy.shared_ledger._transaction() as database:
                return database.execute("SELECT 1 FROM leases WHERE token=?", (token,)).fetchone() is None
        trace = trace.tb_next
    return False


class _RamAttempt:
    """Same canonical-policy RETURN fate; raw recovery is cleanup-only."""
    def __init__(self, receiver, amount, purpose):
        self.receiver, self.policy, self.ledger = receiver, receiver.policy, receiver.policy.shared_ledger
        self.amount, self.purpose, self.pending, self.raw, self.error = amount, purpose, True, None, None
    def failed(self, error):
        self.error = error; trace = error.__traceback__
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is _CANONICAL_RAM.__code__ and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("operation") == self.purpose and frame.f_locals.get("estimated_bytes") == self.amount):
                raw = frame.f_locals.get("lease")
                if type(raw) is SharedAllocationLease and raw.ledger is self.ledger and raw.kind == "ram":
                    self.raw, self.pending = raw, False; return
                if _known_table_ram_refusal(error, self.policy, self.amount, self.purpose): self.pending = False; return
            trace = trace.tb_next
    def close(self):
        if _RAM_PENDING.get(self.receiver) is not self: raise RuntimeError("Basic table lost its exact original RAM admission")
        if self.raw is not None: self.raw.release(); self.raw = None
        if self.pending:
            cause = self.error or RuntimeError("Basic table RAM return fate remains unknown")
            raise BasicOwnerCleanupPending(self.receiver, cause) from cause
        _RAM_PENDING.pop(self.receiver, None)


def _reserve(receiver, amount, purpose, *, optional_coalesced=False):
    if receiver not in _RAM_OWNERS or receiver in _RAM_PENDING or getattr(receiver, receiver.grant_field) is not None:
        raise RuntimeError("Basic table admission requires its original empty privately issued receiver")
    attempt = _RamAttempt(receiver, _safe_bytes(amount), purpose)
    _RAM_PENDING[receiver] = attempt
    try:
        lease = (receiver.policy.reserve_ram(amount, purpose, _optional_coalesced=True) if optional_coalesced
            else receiver.policy.reserve_ram(amount, purpose))
        if (type(lease) is not _PolicyResourceLease or type(lease._lease) is not SharedAllocationLease
                or lease._lease.ledger is not attempt.ledger or lease._lease.kind != "ram"):
            raise TypeError("Basic table admission returned a foreign/noncanonical grant")
        attempt.raw, attempt.pending = lease._lease, False
        setattr(receiver, receiver.grant_field, lease)
        attempt.raw = None; _RAM_PENDING.pop(receiver, None)
    except BaseException as error: attempt.failed(error); raise


def _retire(receiver):
    attempt = _RAM_PENDING.get(receiver)
    if attempt is not None: attempt.close()
    lease = getattr(receiver, receiver.grant_field)
    if lease is not None: lease.release(); setattr(receiver, receiver.grant_field, None)


class _TableOutput(_BasicOutputStorage):
    def __init__(self, key, source):
        if key is not _KEY or source not in _READS: raise TypeError("Basic table output has no actual source issuer")
        super().__init__(source.owner)
        self.policy, self.grant_field = source.policy, "lease"
        _RAM_OWNERS.add(self)
    def retry_cleanup(self):
        attempt = _RAM_PENDING.get(self)
        if attempt is not None:
            source = self.owner._active_source
            if not self.owner._releasing_outputs or source is None or source._operation != "cleanup":
                raise RuntimeError("Basic TABLE unknown output admission retires only in actual owner cleanup")
            attempt.close()
        return super().retry_cleanup()


class _RangeIndices(_BasicOutputStorage):
    """Real admitted CPU index activity; never a decoded learned table."""
    def __init__(self,key,view,owner):
        if key is not _KEY or require_basic_table(view,kind="embedding")[1]is not owner:
            raise TypeError("Basic range indices require their actual privately issued table")
        super().__init__(owner)
        self.policy,self.grant_field,self.pin=owner._policy,"lease",None
        self.pin_pending,self.pin_error=False,None
        self.staged_table_lease = None
        _RAM_OWNERS.add(self);_INDEX_OUTPUTS[self]=weakref.ref(owner),weakref.ref(view),self.policy
    def retry_cleanup(self):
        original=_INDEX_OUTPUTS.get(self)
        if original is None or original[0]()is not self.owner or self.policy is not original[2]:
            raise BasicSourceIntegrityError("Basic index cleanup lost its original actual storage owner")
        source=self.owner._active_source
        if not self.owner._releasing_outputs or source is None or source._operation!="cleanup":
            raise RuntimeError("Basic index activity retires only in its original owner cleanup")
        if self.pin_pending:
            error=self.pin_error or RuntimeError("Basic range pin return fate remains unknown")
            raise BasicOwnerCleanupPending(self,error)from error
        if self.pin is not None:self.pin.close();self.pin=None
        if self.staged_table_lease is not None:
            self.staged_table_lease.release()
            self.staged_table_lease = None
        attempt=_RAM_PENDING.get(self)
        if attempt is not None:attempt.close()
        super().retry_cleanup()
        if self.lease is None and not self.active and not self.storages:_INDEX_OUTPUTS.pop(self,None)

    def pin_failed(self,error,pager,owner):
        self.pin_error=error;trace=error.__traceback__
        while trace is not None:
            frame=trace.tb_frame;values=frame.f_locals
            if(frame.f_code is _CANONICAL_PIN.__code__ and values.get("self")is pager
                    and values.get("module")is owner and values.get("expected_name")==owner.owner_id
                    and values.get("expected_policy")is self.policy):
                pin=values.get("pin")
                if(type(pin)is _NativeCpuSourcePin and pin._pager is pager and pin._module is owner
                        and pin._policy is self.policy and pin._owner is pager._owners.get(owner)
                        and pin in pin._owner.cpu_source_pins and pin._active):
                    self.pin,self.pin_pending=pin,False
                elif "pin"not in values:self.pin_pending=False
                return
            trace=trace.tb_next


class _KernelCustody:
    def __init__(self, key, owner):
        if key is not _KEY: raise TypeError("Basic table kernel custody has no external issuer")
        self.owner, self.policy, self.lease, self.library, self.grant_field = owner, owner._policy, None, None, "lease"
        self.artifact = None
        self.bindings = None
        _RAM_OWNERS.add(self)
    @staticmethod
    def _file_identity(path):
        try: value = path.stat(follow_symlinks=False)
        except FileNotFoundError: return None
        return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns
    def _require_artifact(self):
        if any(self._file_identity(path) != identity for path, identity in self.artifact):
            raise BasicSourceIntegrityError("Basic TABLE artifact/source/manifest changed across its original mapping admission")
    def require(self, source):
        if _KERNELS.get(self.owner) is not self or source.owner is not self.owner or source.policy is not self.policy:
            raise RuntimeError("Basic table kernel lost its original owner/source custody")
        if self.library is not None:
            self.targets(self.bindings, self.library)
            return self.library
        if self in _CODE_BINDINGS or self.bindings is not None:
            raise BasicSourceIntegrityError("Basic TABLE original call bindings cannot be rebound")
        from pathlib import Path
        directory = self.owner._kernel_directory
        if self.artifact is None:
            directory_path = Path(__file__).with_name("native") if directory is None else directory
            paths = (directory_path / basic_table_library_name(), directory_path / "basic-tables-manifest.json",
                Path(__file__).with_name("kernels") / "basic_tables.cpp")
            self.artifact = tuple((path, self._file_identity(path)) for path in paths)
        self._require_artifact()
        if self.lease is None:
            identity = self.artifact[0][1]
            size = 0 if identity is None else identity[3]
            _reserve(self, _safe_bytes(2 * size + 65536), "Basic TABLE ABI4 verified code mapping")
            source.require(); self._require_artifact()
        result = load_basic_table_kernel(directory)
        if result is None: raise RuntimeError("Basic TABLE ABI4 artifact is absent; no arithmetic/CPU fallback")
        bindings = capture_basic_kernel_bindings(result, BASIC_TABLE_EXPORTS)
        self.library, self.bindings = result, bindings
        _CODE_BINDINGS[self] = result, bindings
        source.require(); self._require_artifact(); self.targets(bindings, result)
        return result
    def targets(self, bindings, library):
        original = _CODE_BINDINGS.get(self)
        if (original is None or library is not original[0] or bindings is not original[1]
                or self.library is not original[0] or self.bindings is not original[1]):
            raise BasicSourceIntegrityError("Basic TABLE original kernel/binding custody changed")
        return require_basic_kernel_bindings(bindings, library)


def close_table_kernel(owner):
    value = _KERNELS.get(owner)
    if value is not None:
        if (not owner._closing_call or owner._phase != "closing" or owner._active_source is not None
                or threading.get_ident() != owner._closing_thread):
            raise RuntimeError("Basic TABLE code mapping retires only with its actual owner close")
        _retire(value); value.library, value.bindings = None, None
        _CODE_BINDINGS.pop(value, None); _KERNELS.pop(owner, None)


def table_output_pending(value):
    return(type(value)is _TableOutput and value in _RAM_PENDING
        or type(value)is _RangeIndices and value in _INDEX_OUTPUTS and(value in _RAM_PENDING or value.pin is not None or value.pin_pending))


def basic_table_range_rows(view,start,end,device):
    """Actual embedding gather for a CPU workspace range, with index custody.

    Non-Basic callers retain their existing routes. The canonical owner is
    pinned before quota; the saved graph may keep ONLY admitted I64 activity.
    """
    if type(view)is not BasicPackedEmbedding:return NotImplemented
    borrowed = host_read("range", view, start, end, device)
    if borrowed is not NotImplemented: return borrowed
    origin=require_basic_table(view,kind="embedding");owner=origin[1]
    if(type(start)is not int or type(end)is not int or not 0<=start<=end<=origin[0].entries
            or torch.device(device).type!="cpu"):
        raise ValueError("Basic workspace range needs exact in-bounds CPU rows")
    from .basic_learning import current_basic_learning_step
    step=current_basic_learning_step(owner)
    if step is None:
        from .basic_native_factory import _OWNER_DOMAINS,require_basic_domain
        require_basic_domain(_OWNER_DOMAINS.get(owner)).require_ready()
        if torch.is_grad_enabled():raise RuntimeError("Basic workspace autograd requires its actual private Step")
    else:step.require_compute_entry(owner)
    with owner._claim_lock:
        phase=owner._phase
        if(phase!=("idle"if step is None else"basic-learning")or owner._active_source is not None
                or owner._active_update is not None or owner._closing_call):
            raise RuntimeError("Basic workspace index activity cannot replace an actual owner operation")
        promise=_RangeIndices(_KEY,view,owner)
        owner._phase="index-activity-admission"
    before=None
    indices=None
    prepaid = None
    try:
        before=owner._metadata(),owner._canonical_state,owner._digests()
        promise.pin_pending=True
        try:
            promise.pin=owner._pager.pin_cpu_source(owner,expected_name=owner.owner_id,expected_policy=owner._policy)
            promise.pin_pending=False
        except BaseException as error:
            promise.pin_failed(error,owner._pager,owner)
            raise
        if step is not None:step._admitting=True
        try:
            index_bytes = _safe_bytes((end-start)*8+4096)
            purpose = "Basic genuine workspace CPU range indices"
            if (step is None and _TABLE_LOAN_TARGET and start == 0 and end == origin[0].entries
                    and (end, origin[0].dimensions) in _RANGE_PREPAY_GEOMETRIES):
                prepaid = _open_range_prepay(promise, end, origin[0].dimensions, index_bytes, purpose)
            if prepaid is None:
                _reserve(promise, index_bytes, purpose)
        finally:
            if step is not None:step._admitting=False
        if(require_basic_table(view,kind="embedding")is not origin or promise.owner is not owner
                or owner._metadata()!=before[0]or owner._canonical_state is not before[1]or owner._digests()!=before[2]):
            raise BasicSourceIntegrityError("Basic workspace table changed across original index admission")
        promise.pin.require()
        indices=torch.arange(start,end,dtype=torch.int64,device="cpu");promise.bind(indices)
        with owner._claim_lock:owner._phase=phase
        # Only this genuine, already admitted full-workspace index vector
        # offers a multi-row loan. Ordinary caller IDs and learning do not.
        if (step is None and _TABLE_LOAN_TARGET and start == 0 and end == origin[0].entries
                and (end, origin[0].dimensions) in _WORKSPACE_RANGE_GEOMETRIES
                and not promise.pin._owner.maps and _WORKSPACE_FULL_RANGE.get() is None and _table_loan_quiet()
                and (prepaid is None or _range_view_is_stock(view))):
            token = _WORKSPACE_FULL_RANGE.set((view, indices))
            try:
                if prepaid is None:
                    return view(indices)
                paid_token = _PREPAID_RANGE.set(prepaid)
                try:
                    return view(indices)
                finally:
                    _PREPAID_RANGE.reset(paid_token)
            finally:
                _WORKSPACE_FULL_RANGE.reset(token)
        if prepaid is not None:
            prepaid.retain_index_only()
        return view(indices)
    finally:
        indices=None
        with owner._claim_lock:
            if owner._phase=="index-activity-admission":owner._phase=phase
        try:
            if promise.pin is not None:promise.pin.close();promise.pin=None
        finally:promise.close()


def require_basic_table(value, *, kind=None):
    origin = _VIEWS.get(value)
    if (type(value) not in (BasicPackedEmbedding, BasicColumnCodebook) or origin is None
            or kind is not None and origin[0].kind != kind):
        raise TypeError("Basic table needs its actual private constructor/role witness")
    declaration, owner, layout, policy, modules, parameters, buffers, owner_name = origin
    child = "owner" if declaration.kind == "embedding" else "projection"
    if (value._modules is not modules or value._parameters is not parameters or value._buffers is not buffers
            or set(modules) != {child} or modules[child] is not owner or parameters or buffers
            or type(owner) is not BasicPackedOwner or owner not in _OWNERS or owner.layout is not layout
            or owner._policy is not policy or owner.owner_id != owner_name
            or value.training or value._non_persistent_buffers_set
            or (type(value) is BasicPackedEmbedding) != (declaration.kind == "embedding")
            or any(getattr(value, field, {}) for field in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))):
        raise RuntimeError("Basic table role/layout/original owner/view structure changed")
    return origin


def table_origin(value):
    return require_basic_table(value)


def require_table_owner_role(owner):
    """Resolve only an actual born view, never an owner attribute marker."""
    reference = _OWNER_VIEWS.get(owner)
    value = None if reference is None else reference()
    return None if value is None else require_basic_table(value)


def require_table_replacement(owner, stream, span, trits):
    origin = require_table_owner_role(owner)
    if origin is None: return
    declaration = origin[0]
    if stream == "weights" and declaration.padding_index is not None:
        start, stop = declaration.padding_index * declaration.dimensions, (declaration.padding_index + 1) * declaration.dimensions
        if any(value != 0 for index, value in enumerate(trits) if start <= span.logical_start + index < stop):
            raise ValueError("Basic fixed padding row cannot become a learned nonzero contact")


def validate_table_canonical(owner):
    origin = require_table_owner_role(owner)
    if origin is None or origin[0].padding_index is None: return
    from .basic_ternary_codec import _group_rank
    from .basic_ternary_layout import group_bit_span
    declaration = origin[0]
    start, stop = declaration.padding_index * declaration.dimensions, (declaration.padding_index + 1) * declaration.dimensions
    spec = owner.layout.weights
    for group in range(start // 128, (stop - 1) // 128 + 1):
        span = group_bit_span(spec, group)
        rank = _group_rank(owner._read_bytes(owner._basic_codes, span.byte_start, span.byte_count), span)
        for index in range(span.trits):
            rank, digit = divmod(rank, 3)
            if start <= span.logical_start + index < stop and digit != 1:
                raise ValueError("Basic loaded/born padding row is not canonical zero")


def create_basic_table_view(domain, declaration, owner):
    from .basic_native_factory import require_basic_table_birth
    require_basic_table_birth(domain, declaration, owner)
    kind = BasicPackedEmbedding if declaration.kind == "embedding" else BasicColumnCodebook
    return kind(_KEY, declaration, owner)


class _TableView(torch.nn.Module):
    def __init__(self, key, declaration, owner):
        if key is not _KEY or type(declaration) is not BasicTableDeclaration or type(owner) is not BasicPackedOwner:
            raise TypeError("Basic table views have no public/JSON constructor")
        name, expected, _scale = validate_table_declaration(declaration)
        if owner not in _OWNERS or owner.owner_id != name or owner.layout != expected or owner.layout.bias:
            raise ValueError("Basic table view differs from its actual canonical matrix shape")
        if require_table_owner_role(owner) is not None:
            raise RuntimeError("Basic canonical table owner already has an actual role")
        super().__init__()
        child = "owner" if declaration.kind == "embedding" else "projection"
        self._modules[child] = owner  # No registration callback can replace this already-issued owner.
        self.training = False
        _VIEWS[self] = declaration, owner, owner.layout, owner._policy, self._modules, self._parameters, self._buffers, name
        _OWNER_VIEWS[owner] = weakref.ref(self)
        if not owner._native_loading_checkpoint: validate_table_canonical(owner)

    def train(self, mode=True):
        if mode is not False: raise RuntimeError("Basic table training requires its actual privately issued causal Step")
        return super().train(False)

    def _apply(self, _method):
        raise RuntimeError("Basic table movement requires its actual CPU source/pager adapter")

    def __deepcopy__(self, _memo):
        raise RuntimeError("Basic table restore requires the actual verified MSS/deferred factory")

    @property
    def table_owner(self): return require_basic_table(self)[1]

    @property
    def entries(self): return require_basic_table(self)[0].entries

    @property
    def dimensions(self): return require_basic_table(self)[0].dimensions

    def _read(self, operation, value=None):
        # The private reader below is installed with this same view module,
        # never looked up through a caller operation/callback object.
        if operation in ("norms", "nearest"):
            from .basic_learning import current_basic_learning_step
            step = current_basic_learning_step(self.table_owner)
            if step is not None: return BasicTableReadSource.prepare(self, operation, value, step=step)
        return BasicTableReadSource.prepare(self, operation, value)


class BasicPackedEmbedding(_TableView):
    @property
    def num_embeddings(self): return self.entries

    @property
    def embedding_dim(self): return self.dimensions

    @property
    def padding_idx(self): return require_basic_table(self, kind="embedding")[0].padding_index

    def forward(self, indices):
        borrowed = host_read("embedding", self, indices)
        if borrowed is not NotImplemented: return borrowed
        from .basic_learning import current_basic_learning_step
        step = current_basic_learning_step(self.table_owner)
        if step is not None:
            from .basic_table_learning import table_gather_projection
            return table_gather_projection(step, self, indices)
        if _single_table_share_eligible(self, indices):
            token = _SINGLE_TABLE.set(self)
            try:
                with self._read("gather", indices) as source: return source.compute()
            finally:
                _SINGLE_TABLE.reset(token)
        with self._read("gather", indices) as source: return source.compute()


class BasicColumnCodebook(_TableView):
    @property
    def rows(self): return self.entries

    def forward(self, indices):
        from .basic_learning import current_basic_learning_step
        step = current_basic_learning_step(self.table_owner)
        if step is not None:
            from .basic_table_learning import table_gather_projection
            return table_gather_projection(step, self, indices)
        with self._read("gather", indices) as source: return source.compute()

    def scores(self, inputs):
        from .basic_learning import current_basic_learning_step
        step = current_basic_learning_step(self.table_owner)
        if step is not None:
            from .basic_table_learning import table_score_projection
            return table_score_projection(step, self, inputs)
        with self._read("scores", inputs) as source: return source.compute()

    @torch.no_grad()
    def nearest_indices(self, inputs):
        with self._read("nearest", inputs) as source: return source.compute()

    @torch.no_grad()
    def squared_norms(self):
        with self._read("norms") as source: return source.compute()


class BasicTableReadSource:
    """Actual view/owner read, with no resident decoded learned table.

    Scores are returned activity, not a one-hot or a learned-weight cache.
    ABI4's 2208B derived-statistics scratch lives beside the admitted output.
    The native entry scans bounded code windows internally, so the complete
    canonical validation runs ONCE, not once per Python output tile.
    Arbitrary gather IDs can revisit
    packed groups; this contract makes no gather/throughput claim.
    """
    def __init__(self, key, view, operation, value, step, binding):
        if key is not _KEY: raise TypeError("Basic table reads require the actual view issuer")
        self.view, self.origin, self._operation = view, require_basic_table(view), operation
        self.owner, self.policy = self.origin[1], self.origin[3]
        self.value, self.step, self.binding = value, step, binding
        self._thread, self._pin, self._fence, self._extra_fence = threading.get_ident(), None, None, None
        self._lease, self.grant_field = None, "_lease"
        self._scratch, self._dense = None, None
        self._metadata, self._baseline, self._value_binding, self._dense_sha = None, None, None, None
        self._preparing, self._admitting, self._computing, self._closing = False, False, False, False
        self._closed, self._callbacks_closed, self._integrity_error = False, False, None
        _READS.add(self); _RAM_OWNERS.add(self)
        _READ_ORIGINS[self] = view, self.origin, self.owner, self.policy, operation, step, binding, value

    @classmethod
    def prepare(cls, view, operation, value=None, *, step=None, binding=None):
        origin = require_basic_table(view)
        owner = origin[1]
        from .basic_host_phase import basic_host_projection_entry
        basic_host_projection_entry(owner)
        from .basic_connected_activity import basic_connected_activity_projection_entry
        basic_connected_activity_projection_entry(owner)
        from .basic_preview import basic_preview_projection_entry
        basic_preview_projection_entry(owner)
        if operation not in ("gather", "scores", "nearest", "norms", "score-adjoint"):
            raise ValueError("Basic table read has another closed operation")
        if origin[0].kind != "column-codebook" and operation != "gather":
            raise ValueError("Basic embedding cannot substitute codebook scoring semantics")
        if step is None:
            if binding is not None or owner.training or torch.is_grad_enabled():
                raise RuntimeError("Basic table inference requires actual eval/no_grad; no silent autograd drop")
        else:
            if binding is None and not torch.is_grad_enabled():
                step.require_compute_entry(owner)
            else:
                from .basic_table_learning import require_table_binding
                require_table_binding(binding, view)
                if binding.step is not step: raise RuntimeError("Basic table read borrowed another actual Step")
                binding.require_read(operation)
        # Geometry validates without admission, copies or scalar index scans.
        if operation == "gather":
            identity = indices_binding(value)
            leading, samples = identity[3], value.numel()
            out_shape, dtype = (*leading, origin[0].dimensions), torch.float32
        elif operation == "norms":
            if value is not None: raise ValueError("Basic norms do not consume caller activity")
            identity, leading, samples = None, (), 1
            out_shape, dtype = (origin[0].entries,), torch.float32
        else:
            width = origin[0].entries if operation == "score-adjoint" else origin[0].dimensions
            leading, samples = activity_geometry(value, width, allow_grad=step is not None)
            identity = activity_binding(value, allow_grad=step is not None)
            out_shape = leading if operation == "nearest" else (*leading,
                origin[0].dimensions if operation == "score-adjoint" else origin[0].entries)
            dtype = torch.int64 if operation == "nearest" else torch.float32
        elements = 1
        for extent in out_shape: elements = _safe_bytes(elements * extent)
        _safe_bytes(elements * (8 if dtype == torch.int64 else 4))
        source = cls(_KEY, view, operation, value, step, binding)
        if step is not None and binding is None:
            from .basic_learning import issue_basic_operational_read
            issue_basic_operational_read(step,source,owner)
        source._value_binding = identity
        _GEOMETRY[source] = (leading, samples, out_shape, dtype, elements)
        with owner._claim_lock:
            expected = "idle" if step is None else "basic-learning"
            if (owner._closed or owner._closing_call or owner._phase != expected
                    or owner._active_source is not None or owner._active_update is not None
                    or step is not None and owner.__dict__.get("_basic_learning_step") is not step):
                raise RuntimeError("Basic table source cannot replace another actual owner operation")
            owner._active_source, owner._phase = source, "read-preparation"
        try:
            source._prepare()
            return source
        except BaseException as error:
            try: source.close()
            except BaseException as cleanup:
                cleanup.retirement_owner, cleanup.operation_error = source, error
                raise cleanup from error
            raise

    def _identity(self, *, cleanup=False):
        original = _READ_ORIGINS.get(self)
        if (self not in _READS or self._closed or threading.get_ident() != self._thread
                or original is None or any(actual is not expected for actual, expected in zip(
                    (self.view, self.origin, self.owner, self.policy, self._operation, self.step, self.binding, self.value), original))
                or self.owner._active_source is not self or self.owner._closed
                or self.owner._phase not in ("read-preparation", "read", "read-closing")):
            raise RuntimeError("Basic table source lost its actual live owner/thread")
        if not cleanup and require_basic_table(self.view) is not self.origin:
            raise BasicSourceIntegrityError("Basic table source changed its original private role/view")
        return self.owner

    def _digest_value(self, value):
        owner = self.owner
        owner._require_window()  # Check private prepaid pointer BEFORE raw reads.
        digest = indices_digest if self._operation == "gather" else logical_digest
        return digest(value, owner._window, owner._window_address)

    @contextmanager
    def _step_callback_barrier(self):
        """No quota/loader/retirement callback borrows learner authority."""
        self._identity(cleanup=True)
        step = self.step
        if step is None:
            yield
            return
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(step, self.owner)
        before = step._admitting
        if before:
            raise RuntimeError("Basic TABLE source cannot reenter an actual Step callback barrier")
        step._admitting = True
        try: yield
        finally: step._admitting = before

    def _prepare(self):
        with self._step_callback_barrier(): return self._prepare_guarded()

    def _prepare_guarded(self):
        self._preparing = True
        try:
            owner = self._identity()
            self._pin = owner._pager.pin_cpu_source(owner, expected_name=owner.owner_id, expected_policy=self.policy)
            canonical = tuple(value for _name, value in owner._canonical())
            if self.value is not None and any(value.untyped_storage()._cdata == self.value.untyped_storage()._cdata for value in canonical):
                raise BasicSourceIntegrityError("Basic table activity aliases learned canonical storage")
            self._metadata = owner._metadata()
            self._fence = _Fence(canonical + (() if self.value is None else (self.value,)))
            self._fence.enter()
            self._baseline = owner._digests(), None if self.value is None else self._digest_value(self.value)
            if self._baseline[0] != owner._canonical_digest:
                raise BasicSourceIntegrityError("Basic table original learned bytes changed before admission")
            value_bytes = 0 if self.value is None else self.value.untyped_storage().nbytes()
            copy_bytes = 0 if self.value is None or self.value.is_contiguous() else self.value.numel() * self.value.element_size()
            self._admitting = True
            try:
                amount = _safe_bytes(value_bytes + copy_bytes + BASIC_TABLE_SCRATCH_BYTES + 8192
                    + (0 if self.value is None else self.value.ndim * 256))
                purpose = "Basic TABLE original activity/full-touch and bounded native workspace"
                if _SINGLE_TABLE.get() is not self.view or not _prepay_table_output(self, amount, purpose):
                    prepaid = _range_payment_for(self)
                    if prepaid is not None:
                        prepaid.retain_index_only()
                    _reserve(self, amount, purpose)
            finally: self._admitting = False
            self.require()
            if copy_bytes:
                self._dense = torch.empty(tuple(self.value.shape), dtype=self.value.dtype)
                before = _tensor_binding(self._dense)
                self.require()
                self._dense.copy_(self.value)
                if (_tensor_binding(self._dense) != before[:-1] + (before[-1] + 1,)
                        or self._digest_value(self._dense) != self._baseline[1]):
                    raise BasicSourceIntegrityError("Basic table admitted logical activity copy changed original bytes")
                self._dense_sha = self._baseline[1]
            self._scratch = torch.empty((BASIC_TABLE_SCRATCH_BYTES // 8,), dtype=torch.int64)
            if self._dense is not None:
                self._extra_fence = _Fence((self._dense,)); self._extra_fence.enter()
            _WORKSPACE[self] = tuple(None if value is None else _tensor_binding(value)
                for value in (self._scratch, self._dense))
            self.require()
            owner._phase = "read"
        finally: self._preparing = False

    def require(self):
        owner = self._identity()
        from .basic_learning import require_basic_operational_read
        require_basic_operational_read(self)
        if self._pin is None or self._baseline is None: raise RuntimeError("Basic table source is not prepared")
        self._pin.require()
        if owner._metadata() != self._metadata:
            raise BasicSourceIntegrityError("Basic table original owner metadata/window changed")
        if self.value is not None:
            current = indices_binding(self.value) if self._operation == "gather" else activity_binding(self.value, allow_grad=self.step is not None)
            if current != self._value_binding:
                raise BasicSourceIntegrityError("Basic table original activity logical geometry/storage changed")
        if (owner._digests(), None if self.value is None else self._digest_value(self.value)) != self._baseline:
            raise BasicSourceIntegrityError("Basic table original canonical/activity raw bytes changed")
        workspace = _WORKSPACE.get(self)
        if not self._closing and workspace is not None:
            if tuple(None if value is None else _tensor_binding(value) for value in (self._scratch, self._dense)) != workspace:
                raise BasicSourceIntegrityError("Basic table bounded workspace storage changed")
            if self._dense is not None and self._digest_value(self._dense) != self._dense_sha:
                raise BasicSourceIntegrityError("Basic table admitted activity copy changed")
        return self

    def compute(self):
        with self._step_callback_barrier(): return self._compute_guarded()

    def _compute_guarded(self):
        self._identity()
        if (self._computing or self._preparing or self._admitting or self._closing or self._callbacks_closed
                or self.owner._phase != "read" or torch.is_grad_enabled()):
            raise RuntimeError("Basic table computation has no exclusive no_grad read phase")
        self._computing = True
        output, promise = None, None
        try:
            self.require()
            custody = _KERNELS.get(self.owner)
            if custody is None: custody = _KernelCustody(_KEY, self.owner); _KERNELS[self.owner] = custody
            library = custody.require(self)
            bindings = custody.bindings
            targets = custody.targets(bindings, library)
            leading, samples, shape, dtype, elements = _GEOMETRY[self]
            promise = _TableOutput(_KEY, self)
            self._admitting = True
            try:
                amount = _safe_bytes(elements * (8 if dtype == torch.int64 else 4) + 4096)
                if self not in _TABLE_LOANS or not _borrow_table_output(self, promise, amount):
                    _reserve(promise, amount, "Basic TABLE output native storage custody")
            finally: self._admitting = False
            self.require()
            output = torch.empty(shape, dtype=dtype)
            promise.bind(output); self.require()
            custody.targets(bindings, library)
            decl, owner = self.origin[:2]
            buffers, layout = dict(owner._canonical()), owner.layout
            common = (buffers["_basic_codes"].data_ptr(), layout.weights.code_bytes,
                buffers["_basic_scales_le"].data_ptr(), layout.weights.scale_bytes)
            scratch = self._scratch.data_ptr(), BASIC_TABLE_SCRATCH_BYTES
            actual = self.value if self._dense is None else self._dense
            if self._operation == "norms":
                status = targets[1](*common, decl.dimensions, decl.entries,
                    0, decl.entries, output.data_ptr(), elements, *scratch)
            elif self._operation == "gather":
                status = targets[0](*common, layout.rows, layout.columns,
                    actual.data_ptr(), samples, actual.element_size(), 0 if decl.kind == "embedding" else 1,
                    -1 if decl.padding_index is None else decl.padding_index, 0, decl.dimensions,
                    output.data_ptr(), elements, *scratch)
            elif self._operation == "nearest":
                status = targets[3](actual.data_ptr(), actual.numel(),
                    *common, samples, decl.dimensions, decl.entries, output.data_ptr(), elements, *scratch)
            else:
                function = targets[4] if self._operation == "score-adjoint" else targets[2]
                width = decl.dimensions if self._operation == "score-adjoint" else decl.entries
                status = function(actual.data_ptr(), actual.numel(), *common, samples, decl.dimensions, decl.entries,
                    0, width, output.data_ptr(), elements, *scratch)
            require_basic_kernel_success(status)
            self.require()
            if self._operation in("gather","scores"):
                from .basic_cortical_inspection import observe_basic_output
                observe_basic_output(self,self.value,output)
                self.require()
            return output
        finally:
            self._computing = False
            if promise is not None: promise.close()

    def close(self):
        if self._closed: return
        with self._step_callback_barrier(): return self._close_guarded()

    def _close_guarded(self):
        owner = self._identity(cleanup=True)
        if self._closing or self._preparing or self._admitting or self._computing:
            raise RuntimeError("Basic table callback cannot retire its in-flight source")
        self._closing = True; owner._phase = "read-closing"
        try:
            if not self._callbacks_closed and self._baseline is not None:
                try: self.require()
                except BaseException as error: self._integrity_error = error
            self._scratch, self._dense = None, None
            if self in _TABLE_LOANS:
                _handoff_table_output(self)
            _retire(self)
            if not self._callbacks_closed and self._baseline is not None:
                try: self.require()
                except BaseException as error:
                    if self._integrity_error is None: self._integrity_error = error
            self._callbacks_closed = True
            if self._pin is not None: self._pin.close(); self._pin = None
            if self._extra_fence is not None: self._extra_fence.close(); self._extra_fence = None
            if self._fence is not None: self._fence.close(); self._fence = None
            self.value = None
            _READ_ORIGINS.pop(self, None)
            _WORKSPACE.pop(self, None); _GEOMETRY.pop(self, None)
            owner._active_source, owner._phase = None, "idle" if self.step is None else "basic-learning"
            self._closed = True
            from .basic_learning import retire_basic_operational_read
            retire_basic_operational_read(self)
        except BaseException as error: raise BasicOwnerCleanupPending(self, error) from error
        finally: self._closing = False
        if self._integrity_error is not None: raise self._integrity_error

    def retry_cleanup(self): self.close()
    def __enter__(self): return self.require()
    def __exit__(self, _kind, error, _traceback):
        try: self.close()
        except BaseException as cleanup:
            if error is not None: cleanup.operation_error = error
            raise


class _WorkspaceLoan:
    """One pending same-owner grant for two original, overlapping lifetimes."""
    def __init__(self, lease, source_bytes, output_bytes):
        self.lease, self.source_bytes, self.output_bytes = lease, source_bytes, output_bytes
        self.output = None


_TABLE_LOAN_TARGET = (sys.platform == "darwin" and sys.implementation.name == "cpython"
    and sys.version_info[:3] == (3, 11, 9) and torch.__version__ == "2.10.0"
    and torch.version.git_version == "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0")
_TABLE_LOAN_METHODS = tuple((cls, name, fn, code, id(code)) for cls, names in (
    (_TableView, ("_read",)), (BasicTableReadSource, ("_prepare_guarded", "_compute_guarded", "_close_guarded")),
    (_BasicOutputStorage, ("bind", "close")), (ResourcePolicy, ("reserve_ram", "status")),
    (_PolicyResourceLease, ("shrink_pending", "release")), (SharedAllocationLease, ("shrink_pending",)),
    (SharedResourceLedger, ("reserve", "shrink_pending_ram")),
    (sys.modules[__name__], ("_reserve", "_retire")))
    for name in names for fn in (getattr(cls, name),) for code in (fn.__code__,))
_TABLE_LOAN_TORCH = (torch.Tensor, torch.empty, torch.Tensor.numel, torch.Tensor.is_contiguous)
_TABLE_LOAN_DUMP = getattr(torch._C, "_dispatch_dump_table", None)
_RANGE_ARANGE = torch.arange
_RANGE_PREPAY_METHODS = tuple((cls, name, fn, code, id(code)) for cls, names in (
    (_RangeIndices, ("__init__", "bind", "close", "retry_cleanup")),
    (SharedResourceLedger, ("_split_pending_ram",)), (sys.modules[__name__], ("basic_table_range_rows",)),
    (BasicPackedEmbedding, ("forward",)), (torch.nn.Module, ("__call__", "_call_impl")))
    for name in names for fn in (getattr(cls, name),) for code in (fn.__code__,))


@lru_cache(maxsize=1)
def _table_loan_runtime():
    if not _TABLE_LOAN_TARGET or platform.machine() != "arm64" or platform.mac_ver()[0] != "26.3":
        return False
    from .execution_compatibility import _darwin_hardware_value
    return _darwin_hardware_value("machdep.cpu.brand_string") == "Apple M1"


def _table_loan_quiet(fence=None, derivative_fence=None):
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    if (not _TABLE_LOAN_TARGET or not _share_observer.configured()
            or sys.getprofile is not _share_observer.PROFILE or sys.gettrace is not _share_observer.TRACE
            or _share_observer.profile() is not None or _share_observer.trace() is not None or gc.callbacks
            or not ordinary_native_observers_qualified() or not _table_loan_runtime()
            or torch.is_grad_enabled() or torch.autograd._profiler_enabled() or torch._C._are_functorch_transforms_active()
            or torch.jit.is_tracing() or torch.jit.is_scripting() or torch.compiler.is_compiling()
            or torch.overrides._get_current_function_mode_stack()
            or (torch.Tensor, torch.empty, torch.Tensor.numel, torch.Tensor.is_contiguous) != _TABLE_LOAN_TORCH):
        return False
    modes = _get_current_dispatch_mode_stack()
    if derivative_fence is None:
        return (not modes if fence is None else type(fence) is _Fence and fence.active and len(modes) == 1 and modes[0] is fence.mode)
    return (type(fence) is _Fence and fence.active and type(derivative_fence) is _Fence and derivative_fence.active
        and len(modes) == 2 and modes[0] is fence.mode and modes[1] is derivative_fence.mode)


def _short_decoder_input_geometry(view, indices):
    if (type(view) is not BasicPackedEmbedding or type(indices) is not torch.Tensor or indices.ndim != 2
            or indices.shape[0] != 1 or indices.shape[1] not in (2, 4) or indices.dtype != torch.int64
            or indices.device.type != "cpu" or not indices.is_contiguous()):
        return None
    role = _VIEWS.get(view)
    if role is None or role[0].module_name != "decoder.embedding" or role[0].entries != 261:
        return None
    return indices.shape[1], role[0].dimensions


def _single_table_share_eligible(view, indices):
    if (not _TABLE_LOAN_TARGET or type(view) is not BasicPackedEmbedding or type(indices) is not torch.Tensor
            or indices.device.type != "cpu" or not indices.is_contiguous()
            or "_read" in vars(view) or _SINGLE_TABLE.get() is not None):
        return False
    if indices.numel() != 1:
        return (_workspace_range_issued(view, indices)
            or _short_decoder_input_geometry(view, indices) in _SHORT_DECODER_INPUT_GEOMETRIES) and _table_loan_quiet()
    role = _VIEWS.get(view)
    return role is not None and 256 <= role[0].dimensions <= 4096 and _table_loan_quiet()


def _stock_workspace_loan(source, methods=(), *, derivative_fence=None, bias_ones=False):
    policy = source.policy
    if (type(policy) is not ResourcePolicy or policy.reading_provider is not None
            or type(policy._shared_ledger_instance) is not SharedResourceLedger
            or (_ACTIVITY_OBSERVATION.get() and source.owner.owner_id in source.owner._pager._observation_requests)
            or any(name in vars(policy) for name in ("reserve_ram", "status"))
            or any(name in vars(policy._shared_ledger_instance) for name in ("reserve", "shrink_pending_ram"))
            or source._extra_fence is not derivative_fence or not _table_loan_quiet(source._fence, derivative_fence)
            or _TABLE_LOAN_DUMP is None or torch._C._dispatch_dump_table is not _TABLE_LOAN_DUMP):
        return False
    manager = policy.device_resources
    if manager is not None and (type(manager) is not DeviceResourceManager or manager.topology_provider is not None
            or any(entry.get("deviceId") == "ram:system" and entry.get("autoIncrease") for entry in manager.settings["allocations"])):
        return False
    if not _matches_loan_methods(_TABLE_LOAN_METHODS) or not _matches_loan_methods(methods):
        return False
    if _loan_dispatch_rows("aten::empty.memory_format") != ("RegisterCPU_1.cpp:2515 [kernel]",
            "RegisterBackendSelect.cpp:792 [kernel]", "VariableFallbackKernel.cpp:103 [backend fallback]",
            "VariableType_2.cpp:20339 [autograd kernel]"):
        return False
    return (not bias_ones or _loan_dispatch_rows("aten::ones") == (
        "RegisterCompositeExplicitAutograd_0.cpp:8256 [default backend kernel]", "RegisterBackendSelect.cpp:792 [kernel]",
        "VariableFallbackKernel.cpp:103 [backend fallback]", "VariableType_1.cpp:17226 [autograd kernel]"))


def _loan_dispatch_rows(operator):
    return tuple(line.rsplit("/", 1)[-1] for line in _TABLE_LOAN_DUMP(operator).splitlines()
        if line.startswith(("CPU:", "BackendSelect:", "ADInplaceOrView:", "AutogradCPU:")))


def _matches_loan_methods(methods):
    return all(getattr(cls, name) is fn and _share_observer.matches(fn, address)
        for cls, name, fn, _code, address in methods)


def _stock_table_loan(source):
    return _stock_workspace_loan(source)


class _RangePrepay:
    def __init__(self, promise, index_bytes, source_bytes, output_bytes):
        self.promise, self.index_bytes = promise, index_bytes
        self.source_bytes, self.output_bytes = source_bytes, output_bytes
        self.unused = True

    def retain_index_only(self):
        if self.unused:
            self.promise.lease.shrink_pending(self.index_bytes)
            self.unused = False

    def lend(self, source, amount, kept, purpose):
        promise = self.promise
        if (not self.unused or (amount, kept) != (self.source_bytes, self.output_bytes)
                or source.owner is not promise.owner or source.policy is not promise.policy
                or not promise.active or not promise.storages or source._lease is not None
                or promise.staged_table_lease is not None or not _matches_loan_methods(_RANGE_PREPAY_METHODS)):
            return False
        raw = promise.lease._lease
        ledger = raw.ledger
        if (ledger is not source.policy._shared_ledger_instance or "_split_pending_ram" in vars(ledger)):
            return False
        child = SharedAllocationLease(ledger, uuid4().hex, "ram")
        lease = _PolicyResourceLease(child, purpose, promise.lease.status)
        # Keep the child receipt before SQLite can commit. If the ACK is
        # lost before attachment, the original Index owner retires it.
        promise.staged_table_lease = lease
        self.unused = False
        ledger._split_pending_ram(raw.token, child.token, self.index_bytes, amount + kept)
        source._lease = lease
        _TABLE_LOANS[source] = _WorkspaceLoan(lease, amount, kept)
        promise.staged_table_lease = None
        return True


def _range_view_is_stock(view):
    module = torch.nn.modules.module
    return (type(view) is BasicPackedEmbedding and not any(name in vars(view) for name in ("forward", "_call_impl", "_read"))
        and view._compiled_call_impl is None and not view._forward_hooks and not view._forward_pre_hooks
        and not module._global_forward_hooks and not module._global_forward_pre_hooks
        and _matches_loan_methods(_RANGE_PREPAY_METHODS))


def _open_range_prepay(promise, rows, width, index_bytes, purpose):
    policy = promise.policy
    owner = promise.owner
    ledger = policy._shared_ledger_instance
    if (not _table_loan_quiet() or _WORKSPACE_FULL_RANGE.get() is not None or promise.pin._owner.maps
            or type(policy) is not ResourcePolicy or policy.reading_provider is not None
            or type(ledger) is not SharedResourceLedger or "_split_pending_ram" in vars(ledger)
            or any(name in vars(policy) for name in ("reserve_ram", "status"))
            or any(name in vars(ledger) for name in ("reserve", "shrink_pending_ram"))
            or (_ACTIVITY_OBSERVATION.get() and owner.owner_id in owner._pager._observation_requests)
            or torch.arange is not _RANGE_ARANGE or _TABLE_LOAN_DUMP is None
            or torch._C._dispatch_dump_table is not _TABLE_LOAN_DUMP
            or not _matches_loan_methods(_TABLE_LOAN_METHODS) or not _range_view_is_stock(_INDEX_OUTPUTS[promise][1]())):
        return None
    manager = policy.device_resources
    if manager is not None and (type(manager) is not DeviceResourceManager or manager.topology_provider is not None
            or any(entry.get("deviceId") == "ram:system" and entry.get("autoIncrease") for entry in manager.settings["allocations"])):
        return None
    if _loan_dispatch_rows("aten::arange.start") != ("RegisterCompositeExplicitAutograd_0.cpp:2309 [default backend kernel]",
            "RegisterBackendSelect.cpp:792 [kernel]", "VariableFallbackKernel.cpp:103 [backend fallback]",
            "VariableType_3.cpp:19895 [autograd kernel]"):
        return None
    source_bytes = rows * 8 + BASIC_TABLE_SCRATCH_BYTES + 8192 + 256
    output_bytes = rows * width * 4 + 4096
    candidate = _RangePrepay(promise, index_bytes, source_bytes, output_bytes)
    try:
        _reserve(promise, _safe_bytes(index_bytes + source_bytes + output_bytes), purpose, optional_coalesced=True)
    except NeuralStateResourcePause:
        attempt = _RAM_PENDING.get(promise)
        if type(attempt) is not _RamAttempt or attempt.pending or attempt.raw is not None or promise.lease is not None:
            raise
        attempt.close()
        return None
    return candidate


def _range_payment_for(source):
    offer = _PREPAID_RANGE.get()
    original = _WORKSPACE_FULL_RANGE.get() if offer is not None else None
    if original is not None and offer.promise.owner is source.owner and original[0] is source.view:
        return offer
    return None


def _prepay_table_output(source, amount, purpose):
    if (type(source) is not BasicTableReadSource or source._operation != "gather" or source.step is not None
            or source._lease is not None or source._value_binding is None or not _stock_table_loan(source)):
        return False
    _, samples, _, dtype, elements = _GEOMETRY[source]
    if dtype != torch.float32:
        return False
    if samples == 1:
        if not 256 <= elements <= 4096:
            return False
    elif not _workspace_range_issued(source.view, source.value):
        geometry = _short_decoder_input_geometry(source.view, source.value)
        if (geometry not in _SHORT_DECODER_INPUT_GEOMETRIES or _SINGLE_TABLE.get() is not source.view
                or type(source._pin) is not _NativeCpuSourcePin
                or source._pin._owner.maps and geometry not in _SHORT_DECODER_INPUT_MAPPED):
            return False
    prepaid = _range_payment_for(source)
    if prepaid is not None:
        return prepaid.lend(source, amount, elements * 4 + 4096, purpose)
    return _prepay_workspace_output(_TABLE_LOANS, source, amount, elements * 4 + 4096, purpose)


def _workspace_range_issued(view, indices):
    offer = _WORKSPACE_FULL_RANGE.get()
    if offer is None or offer[0] is not view or offer[1] is not indices:
        return False
    role = _VIEWS.get(view)
    return (role is not None and indices.ndim == 1 and indices.numel() == role[0].entries
        and (role[0].entries, role[0].dimensions) in _WORKSPACE_RANGE_GEOMETRIES)


def _prepay_workspace_output(loans, source, amount, kept, purpose):
    try:
        _reserve(source, _safe_bytes(amount + kept), purpose, optional_coalesced=True)
    except NeuralStateResourcePause:
        attempt = _RAM_PENDING.get(source)
        if type(attempt) is not _RamAttempt or attempt.pending or attempt.raw is not None or source._lease is not None:
            raise  # Unknown RETURN fate must never cause a second request.
        attempt.close()
        return False
    loans[source] = _WorkspaceLoan(source._lease, amount, kept)
    return True


def _borrow_table_output(source, output, amount):
    return _borrow_workspace_output(_TABLE_LOANS, source, output, amount, _TableOutput, _stock_table_loan)


def _borrow_workspace_output(loans, source, output, amount, output_type, still_qualified):
    loan = loans[source]
    if (source._lease is not loan.lease or loan.output is not None or type(output) is not output_type
            or output.owner is not source.owner or output.lease is not None or amount != loan.output_bytes):
        raise RuntimeError("Basic shared workspace output lost its original source grant")
    if not still_qualified(source):
        loan.lease.shrink_pending(loan.source_bytes)
        del loans[source]
        return False
    # Keep the original candidate reachable before attaching its token to
    # the new output. An interruption between these writes has no storage.
    loan.output = output
    output.lease = loan.lease
    return True


def _handoff_table_output(source):
    if source._scratch is not None or source._dense is not None:
        raise RuntimeError("Basic shared table grant cannot retire before its read workspace")
    _handoff_workspace_output(_TABLE_LOANS, source)


def _handoff_workspace_output(loans, source):
    loan = loans[source]
    output = loan.output
    if source._lease is None and output is not None and output.lease is loan.lease and output.storages and not output.active:
        # An interrupt can arrive after transfer but before removing the
        # marker. The same original output still holds the same token.
        del loans[source]
        return
    if source._lease is not loan.lease:
        raise RuntimeError("Basic shared workspace output lost its original source grant")
    if output is not None:
        if output.active or (output.lease is not loan.lease and (output.lease is not None or output.storages)):
            raise RuntimeError("Basic shared workspace output lost its finished storage custody")
        if output.storages:
            # A refused/lost ACK leaves both owners and this exact token
            # reachable on the existing retry. Repeating this shrink is safe.
            loan.lease.shrink_pending(loan.output_bytes)
            source._lease = None
        else:
            output.lease = None
    del loans[source]


__all__ = ["BasicPackedEmbedding", "BasicColumnCodebook", "BasicTableReadSource", "require_basic_table", "table_origin"]

from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
