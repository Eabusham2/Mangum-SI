"""Causal input-autograd adapter for an actually issued Basic learning step.

There is no learned floating Parameter, optimizer or weight shadow. Backward
computes input adjoints from the unchanged forward owners, then ONLY stages
logical derivatives. Actual canonical/RNG mutation belongs to the enclosing
complete Basic step, never an autograd callback or a JSON mode flag.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import threading
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .packed_collective_hooks import (current_packed_derivative_sink, packed_derivative_sink,
    packed_row_owner)
from .offload import ResourcePolicy, _PolicyResourceLease
from .shared_resource_ledger import SharedAllocationLease


_KEY = object()
_BINDINGS = weakref.WeakSet()
_SAVED_ORIGINS = weakref.WeakKeyDictionary()
_SAVED_STAGING = weakref.WeakKeyDictionary()
_RAM_ADMISSIONS = weakref.WeakKeyDictionary()
_RETIRING_BINDING=ContextVar("omni_actual_basic_binding_final_cleanup",default=None)


def require_binding_retirement(binding):
    require_basic_backward_binding(binding)
    if(_RETIRING_BINDING.get()is not binding or not binding._closing or not binding._closed
            or binding.saved is not None or binding._lease is not None or binding._saved_stage_lease is not None
            or binding in _RAM_ADMISSIONS or binding in _SAVED_ORIGINS):
        raise RuntimeError("router binding cleanup has no actual final native ACK context")
_CANONICAL_RAM = ResourcePolicy.reserve_ram


class _BindingRamAdmission:
    """Pre-return custody only; recovered raw leases NEVER admit a buffer."""
    def __init__(self, key, binding, field, amount, purpose):
        if key is not _KEY or field not in ("_lease", "_saved_stage_lease"):
            raise TypeError("Basic binding admission requires its actual closed issuer")
        require_basic_backward_binding(binding)
        self.binding, self.policy, self.ledger = binding, binding.step.policy, binding.step.policy.shared_ledger
        self.field, self.amount, self.purpose = field, amount, purpose
        self.pending, self.raw, self.error = True, None, None

    def reconcile(self, error):
        self.error = error
        trace = error.__traceback__
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is _CANONICAL_RAM.__code__ and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("operation") == self.purpose
                    and frame.f_locals.get("estimated_bytes") == self.amount):
                raw = frame.f_locals.get("lease")
                if type(raw) is SharedAllocationLease and raw.ledger is self.ledger and raw.kind == "ram":
                    self.raw, self.pending = raw, False
                    return
                from .basic_batch_snapshot import _known_ram_refusal
                if _known_ram_refusal(error, self.policy):
                    self.pending = False
                    return
            trace = trace.tb_next

    def close(self):
        if _RAM_ADMISSIONS.get(self.binding) is not self:
            raise RuntimeError("Basic binding cleanup lost its exact original admission owner")
        if self.raw is not None:
            self.raw.release()
            self.raw = None
        if self.pending:
            from .basic_packed_owner import BasicOwnerCleanupPending
            cause = self.error or RuntimeError("Basic binding RAM return fate remains unknown")
            raise BasicOwnerCleanupPending(self.binding, cause) from cause
        _RAM_ADMISSIONS.pop(self.binding, None)


def _pager_frame(pager):
    from .working_attention_paging import WorkingAttentionPager
    from .basic_packed_owner import _safe_bytes
    if type(pager) is not WorkingAttentionPager or pager._closed:
        raise TypeError("Basic saved input needs its actual original working pager")
    for value in (pager.resident_budget_bytes, pager.scratch_budget_bytes, pager.device_tile_budget_bytes, pager.page_tokens):
        _safe_bytes(value)
    if pager.device_tile_budget_bytes < 1 or pager.page_tokens < 1:
        raise ValueError("Basic saved input has an invalid original pager chunk budget")
    return (pager.resource_policy, pager._state_lock, pager.resident_budget_bytes, pager.scratch_budget_bytes,
        pager.device_tile_budget_bytes, pager.page_tokens, pager.compute_device, pager.directory)


def _require_saved_origin(binding, tensor):
    """Read-only structural guard; valid DURING admission, never compute authority."""
    from .basic_learning import require_basic_learning_step
    require_basic_backward_binding(binding)
    step = require_basic_learning_step(binding.step, binding.owner)
    origin = _SAVED_ORIGINS.get(binding)
    if origin is None: raise RuntimeError("Basic saved source has no original pager/input witness")
    pager, frame, input_identity, input_sha, source, owner_state, chunk_bytes, needs_staging = origin
    current = _pager_frame(pager)
    if (step.working_pager is not pager or step.domain._working_pager is not pager or pager.resource_policy is not step.policy
            or any(current[index] is not frame[index] for index in (0, 1, 6, 7)) or current[2:6] != frame[2:6]
            or binding.input_identity is not input_identity or binding.input_sha is not input_sha
            or binding.source is not source or step.source_token is not source or step.snapshot.source_token is not source
            or binding.owner_state is not owner_state or binding.owner._canonical_state is not owner_state
            or step.phase != "collecting" or step._closing or step._failed
            or binding._saved_stage_chunk_bytes != chunk_bytes or _binding_identity(binding, tensor) != input_identity):
        raise RuntimeError("Basic saved input/pager/budget changed from its original pre-callback source")
    return origin


class _SavedInputGuard(TorchDispatchMode):
    """Basic-only pre-copy metadata fence over the existing bounded saver.

    A callback may not reshape the original between yielded chunks or change
    the pager budget and thereby grow a later pre-save_page contiguous copy.
    Full raw checks remain at the actual save boundaries, not every Torch op.
    """
    def __init__(self, key, binding, tensor):
        if key is not _KEY: raise TypeError("Basic saved staging guard has no public issuer")
        super().__init__()
        self.binding, self.tensor = binding, tensor
        _require_saved_origin(binding, tensor)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        origin = _require_saved_origin(self.binding, self.tensor)
        if (origin[7] and func._schema.name in ("aten::clone", "aten::contiguous", "aten::_to_copy")
                and args and type(args[0]) is torch.Tensor and args[0].untyped_storage()._cdata == origin[2][0]):
            lease = _SAVED_STAGING.get(self.binding)
            if (lease is None or self.binding._saved_stage_lease is not lease
                    or args[0].numel() * args[0].element_size() > origin[6]):
                raise RuntimeError("Basic saved-input copy lacks its exact pre-admitted bounded staging promise")
            from .offload import _PolicyResourceLease
            policy = self.binding.step.policy
            if (type(lease) is not _PolicyResourceLease or lease._lease.ledger is not policy.shared_ledger
                    or lease._lease.kind != "ram"):
                raise TypeError("Basic saved staging requires its actual original policy RAM promise")
            ledger = policy.shared_ledger
            with ledger._transaction() as db:
                actual = db.execute("SELECT owner,kind,bytes,state,pid,session FROM leases WHERE token=?", (lease._lease.token,)).fetchone()
            if actual != (policy.shared_resource_owner_id, "ram", 2 * origin[6] + 4096, "pending", ledger.pid, ledger.session):
                raise RuntimeError("Basic saved-input copy lost its actual held bounded staging row")
        return func(*args, **(kwargs or {}))


def require_basic_backward_binding(value, owner=None):
    """Callback-free brand only, for an enclosing read-only source check."""
    if type(value) is not BasicBackwardBinding:
        from .basic_table_learning import BasicTableBackwardBinding, require_table_binding
        if type(value) is BasicTableBackwardBinding: require_table_binding(value)
        else:
            from .basic_gain_learning import BasicGainBackwardBinding, require_gain_binding
            if type(value) is BasicGainBackwardBinding: require_gain_binding(value)
            else:
                from .basic_convolution_learning import BasicConvolutionBackwardBinding, require_convolution_binding
                if type(value) is BasicConvolutionBackwardBinding: require_convolution_binding(value)
                else:
                    from .basic_liquid_learning import BasicCfCBinding, require_cfc_binding
                    if type(value) is BasicCfCBinding: require_cfc_binding(value)
                    else:
                        from .basic_ltc_learning import require_ltc_binding
                        require_ltc_binding(value)
    elif value not in _BINDINGS:
        raise TypeError("Basic backward callback has no actual forward-issued binding")
    if owner is not None and value.owner is not owner:
        raise TypeError("Basic backward callback has another actual owner")
    return value


def _binding_identity(binding, tensor):
    if type(binding) is BasicBackwardBinding: return _identity(tensor)
    from .basic_table_learning import BasicTableBackwardBinding, require_table_binding
    if type(binding) is BasicTableBackwardBinding: return require_table_binding(binding).activity_identity(tensor)
    from .basic_gain_learning import BasicGainBackwardBinding, require_gain_binding
    if type(binding) is BasicGainBackwardBinding: return require_gain_binding(binding).activity_identity(tensor)
    from .basic_convolution_learning import BasicConvolutionBackwardBinding, require_convolution_binding
    if type(binding) is BasicConvolutionBackwardBinding:return require_convolution_binding(binding).activity_identity(tensor)
    from .basic_liquid_learning import BasicCfCBinding, require_cfc_binding
    if type(binding) is BasicCfCBinding: return require_cfc_binding(binding).activity_identity(tensor)
    from .basic_ltc_learning import require_ltc_binding
    return require_ltc_binding(binding).activity_identity(tensor)


def _capture_saved_origin(binding, inputs):
    """Closed matrix/table binding dispatch over the SAME bounded pager."""
    require_basic_backward_binding(binding)
    step = binding.step
    pager, frame = step.working_pager, _pager_frame(step.working_pager)
    if pager.resource_policy is not step.policy or step.domain._working_pager is not pager:
        raise RuntimeError("Basic saved source has another original activity pager/policy")
    max_elements = max(1, frame[4] // (4 * inputs.element_size()))
    binding._saved_stage_chunk_bytes = min(inputs.numel(), max_elements) * inputs.element_size()
    _SAVED_ORIGINS[binding] = (pager, frame, binding.input_identity, binding.input_sha, binding.source, binding.owner_state,
        binding._saved_stage_chunk_bytes, not inputs.is_contiguous() or inputs.numel() == 1)


def _identity(value):
    from .basic_activity import activity_binding
    result = activity_binding(value, allow_grad=True)
    if value.numel() == 0:
        raise ValueError("Basic empty inference is supported; empty causal learning is not qualified")
    return result


def capture_basic_backward_binding(step, owner, inputs):
    from .basic_learning import require_basic_learning_step
    require_basic_learning_step(step, owner)
    binding = BasicBackwardBinding(_KEY, step, owner, inputs)
    from .basic_ltc import enroll_ltc_projection_binding
    enroll_ltc_projection_binding(binding, owner, inputs)
    return binding


class BasicBackwardBinding:
    """Opaque forward-issued source, saved activity and exact step binding."""
    def __init__(self, key, step, owner, inputs):
        if key is not _KEY: raise TypeError("Basic backward bindings require their actual forward issuer")
        step.require_compute_entry(owner)
        self.step, self.owner, self.source = step, owner, step.source_token
        self.owner_state, self.input_identity = owner._canonical_state, _identity(inputs)
        self.input_sha = step.activity_digest(inputs)
        self.saved, self.forward_complete, self.backward_complete = None, False, False
        self._lease, self._prepared = None, False
        self._saved_stage_lease = None
        self._closing, self._closed = False, False
        self.forward_thread, self._active_thread = threading.get_ident(), None
        _BINDINGS.add(self)
        _capture_saved_origin(self, inputs)

    def require(self, owner):
        from .basic_learning import require_basic_learning_step
        if type(self) is not BasicBackwardBinding or self not in _BINDINGS or owner is not self.owner:
            raise TypeError("Basic backward callback has no actual original forward binding")
        require_basic_learning_step(self.step, owner)
        self.step.require_binding(self)
        if self.step.source_token is not self.source or owner._canonical_state is not self.owner_state:
            raise RuntimeError("Basic derivative source changed its exact forward canonical owner")

    def _reserve_ram(self, field, amount, purpose):
        if getattr(self, field) is not None or self in _RAM_ADMISSIONS:
            raise RuntimeError("Basic binding retains an earlier exact RAM admission")
        admission = _BindingRamAdmission(_KEY, self, field, amount, purpose)
        _RAM_ADMISSIONS[self] = admission  # BEFORE canonical reserve can create a row.
        try:
            lease = self.step.policy.reserve_ram(amount, purpose)
            if (type(lease) is not _PolicyResourceLease or type(lease._lease) is not SharedAllocationLease
                    or lease._lease.ledger is not admission.ledger or lease._lease.kind != "ram"):
                raise TypeError("Basic binding RAM return is not its actual policy/ledger lease")
            # Retain the actual returned object BEFORE any helper return ACK.
            admission.raw, admission.pending = lease._lease, False
            setattr(self, field, lease)
            admission.raw = None
            _RAM_ADMISSIONS.pop(self, None)
        except BaseException as error:
            admission.reconcile(error)
            raise

    def prepare(self, inputs):
        self.require(self.owner)
        _require_saved_origin(self, inputs)
        if self._prepared or self._lease is not None:
            raise RuntimeError("Basic forward metadata cannot be admitted twice")
        with self.step.forward_source(self, inputs):
            self.step._admitting = True
            try:
                self._reserve_ram("_lease", 4096, "Basic original causal backward binding/source framing")
            finally: self.step._admitting = False
            self.require(self.owner)
            _require_saved_origin(self, inputs)
            if _binding_identity(self, inputs) != self.input_identity or self.step.activity_digest(inputs) != self.input_sha:
                raise RuntimeError("Basic forward binding input changed during its original admission")
        self._prepared = True

    @contextmanager
    def activate(self, owner):
        with self.step.callback_lock:
            require_basic_backward_binding(self)
            from .basic_learning import require_basic_learning_step
            require_basic_learning_step(self.step, owner)
            if owner is not self.owner: raise RuntimeError("Basic backward callback has another actual owner")
            if not self.forward_complete:
                raise RuntimeError("Basic backward cannot precede its actual completed causal forward")
            if self._active_thread is not None:
                raise RuntimeError("Basic derivative callback cannot recursively activate")
            sink = current_packed_derivative_sink()
            if sink not in (None, self.step):
                raise RuntimeError("Basic derivative cannot replace another actual packed sink")
            self._active_thread = threading.get_ident()
            try:
                with self.step.backward_callback(self), packed_derivative_sink(self.step), packed_row_owner(owner):
                    from .basic_liquid import cfc_backward_scope
                    from .basic_ltc import ltc_backward_scope
                    with cfc_backward_scope(self), ltc_backward_scope(self):
                        self.require(owner)
                        yield
            finally:
                self._active_thread = None

    def pack(self, tensor):
        self.require(self.owner)
        if not self._prepared or self.saved is not None or _binding_identity(self, tensor) != self.input_identity:
            raise RuntimeError("Basic saved input has another exact forward source")
        from .basic_packed_owner import _safe_bytes
        origin = _require_saved_origin(self, tensor)
        if self._saved_stage_lease is not None:
            raise RuntimeError("Basic previous saved-input staging promise still awaits its actual cleanup")
        with _SavedInputGuard(_KEY, self, tensor):
            self.step._admitting = True
            try:
                if origin[7]:
                    self._reserve_ram("_saved_stage_lease", _safe_bytes(2 * origin[6] + 4096),
                        "Basic bounded saved-input staging scratch")
                    _SAVED_STAGING[self] = self._saved_stage_lease
                _require_saved_origin(self, tensor)
                if self.step.activity_digest(tensor) != origin[3]:
                    raise RuntimeError("Basic original saved input bytes changed during staging admission")
                self.saved = origin[0].save_activation(tensor)
                _require_saved_origin(self, tensor)
                if self.step.activity_digest(tensor) != origin[3]:
                    raise RuntimeError("Basic original saved input bytes changed during bounded save")
                if self._saved_stage_lease is not None:
                    self._saved_stage_lease.release()
                    self._saved_stage_lease = None
                    _SAVED_STAGING.pop(self, None)
                _require_saved_origin(self, tensor)
                if self.step.activity_digest(tensor) != origin[3]:
                    raise RuntimeError("Basic original saved input bytes changed during staging retirement")
            finally: self.step._admitting = False
        self.require(self.owner)
        if _binding_identity(self, tensor) != self.input_identity or self.step.activity_digest(tensor) != self.input_sha:
            raise RuntimeError("Basic saved original leading activity changed during its actual pager callbacks")
        return self.saved

    def unpack(self, saved):
        self.require(self.owner)
        if saved is not self.saved or saved.pager is not self.step.working_pager:
            raise RuntimeError("Basic saved input lost its original actual pager receipt")
        value = saved.restore(device=torch.device("cpu"))
        if tuple(value.shape) != self.input_identity[3] or self.step.activity_digest(value) != self.input_sha:
            raise RuntimeError("Basic restored backward activity differs from the actual forward bytes")
        return value

    def close(self):
        if self._closed: return
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(self.step, self.owner)
        if self._closing or threading.get_ident()!=self.step._thread:
            raise RuntimeError("Basic saved backward source cannot reenter/retire on a foreign host")
        if not(self.step._closing and self.step.phase=="closing"):
            self.step.require_derivative_input_retirement(self)
        self._closing = True
        try:
            admission = _RAM_ADMISSIONS.get(self)
            if admission is not None: admission.close()
            if self.saved is not None:
                self.saved.close()
                self.saved = None
            if self._saved_stage_lease is not None:
                self._saved_stage_lease.release()
                self._saved_stage_lease = None
            _SAVED_STAGING.pop(self, None)
            if self._lease is not None:
                self._lease.release()
                self._lease = None
            self._closed = True
            _SAVED_ORIGINS.pop(self, None)
            from .basic_router_runtime import retire_router_binding
            retirement=_RETIRING_BINDING.set(self)
            try:retire_router_binding(self)
            except BaseException:
                self._closed=False # Cleanup-only same actor retries; no new compute/read grant.
                raise
            finally:_RETIRING_BINDING.reset(retirement)
        finally: self._closing = False


class _BasicInputAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, trigger, binding):
        binding.require(binding.owner)
        if not binding._prepared or _identity(inputs) != binding.input_identity or binding.step.activity_digest(inputs) != binding.input_sha:
            raise RuntimeError("Basic actual forward input changed before projection")
        ctx.binding = binding
        ctx.save_for_backward(inputs)
        result = binding.step.native_forward(binding, inputs)
        binding.forward_complete = True
        return result

    @staticmethod
    def backward(ctx, grad_output):
        binding = ctx.binding
        if torch.is_grad_enabled():
            raise RuntimeError("Basic higher-order autograd is not qualified")
        with binding.activate(binding.owner):
            (inputs,) = ctx.saved_tensors
            if binding.step.activity_digest(inputs) != binding.input_sha:
                raise RuntimeError("Basic actual backward input has another forward source")
            # The step owns every unchanged forward canonical owner until ALL
            # callbacks finish. No stochastic draw/write occurs in this call.
            with binding.step.downstream_source(binding, grad_output) as actual_downstream:
                grad_input = binding.step.input_adjoint(binding, actual_downstream)
                if binding.step.parameter_updates_enabled(binding.owner):
                    binding.step.stage_derivatives(binding, inputs, actual_downstream)
            binding.backward_complete = True
            return grad_input, None, None


def basic_training_projection(step, owner, inputs):
    """Only a privately issued active step can reach this non-inference path."""
    binding = capture_basic_backward_binding(step, owner, inputs)
    step.retain_binding(binding)
    try:
        binding.prepare(inputs)
        with step.forward_source(binding, inputs), torch.autograd.graph.saved_tensors_hooks(binding.pack, binding.unpack):
            result = _BasicInputAutograd.apply(inputs, step.autograd_trigger, binding)
        step.require_binding(binding)
        return result
    except BaseException:
        step.mark_failed()
        raise


__all__ = ["BasicBackwardBinding", "basic_training_projection", "capture_basic_backward_binding"]
