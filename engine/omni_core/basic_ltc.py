"""Actual Basic LTC cell: plain owners, admitted activity, bounded physics.

The three ordinary projections keep genuine Basic projection autograd. Each
Euler step consumes at most128 decoded leak/capacitance logits and discards
them; backward re-reads the SAME unchanged owners instead of retaining a full
floating learned coefficient row. No new ABI, optimizer, model/store or public
whole-brain authority is introduced.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import ctypes
import math
from pathlib import Path
import threading
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode

from .basic_activity import activity_binding, logical_digest
from .basic_kernel_bindings import capture_basic_kernel_bindings, require_basic_kernel_bindings
from .basic_ltc_layout import (BasicLtcDeclaration, LTC_CHILDREN, LTC_PHYSICAL_TILE,
    LTC_LEAK_FLOOR, LTC_CAPACITANCE_FLOOR, ltc_owner_recipes)
from .basic_packed_owner import (BasicPackedOwner, BasicOwnerCleanupPending, BasicSourceIntegrityError,
    _OWNERS, _BasicOutputStorage, _Fence, _safe_bytes, _tensor_binding)
from .basic_native_kernel import require_basic_kernel_success
from .basic_table_kernel import BASIC_TABLE_SCRATCH_BYTES, basic_table_library_name, load_basic_table_kernel
from . import basic_tables as T


_KEY = object()
_VIEWS, _FRAMES, _FRAME_ORIGINS = weakref.WeakKeyDictionary(), weakref.WeakSet(), weakref.WeakKeyDictionary()
_COMPLETED, _RETIRED = weakref.WeakSet(), weakref.WeakSet()
_FAMILIES = weakref.WeakKeyDictionary()
_PROMISES = weakref.WeakKeyDictionary()
_ACTIVE = ContextVar("omni_actual_basic_ltc_activity", default=None)
_CHILD = ContextVar("omni_actual_basic_ltc_projection", default=None)
_ENDING = ContextVar("omni_actual_basic_ltc_graph_retirement", default=None)
_SOURCE_FINISHED = weakref.WeakSet()
_RETURNED = {}
_SOURCE_FENCES = weakref.WeakKeyDictionary()
_BACKWARD_FRAMES, _SAVED = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_RESTORED = weakref.WeakSet()
_READS, _READ_CUSTODY = weakref.WeakKeyDictionary(), set()
_CODE, _CODE_CUSTODY = weakref.WeakKeyDictionary(), set()
_READ_RETIRED = weakref.WeakSet()
_READ_CLAIMS, _READ_SEALS, _READ_WORK, _READ_DENSE, _READ_CALLS = (weakref.WeakKeyDictionary() for _ in range(5))
_CODE_ORIGINS, _CODE_ARTIFACTS, _CODE_BINDINGS = (weakref.WeakKeyDictionary() for _ in range(3))


class _CoefficientCode:
    def __init__(self, owner):
        self.owner, self.policy, self.lease, self.grant_field = owner, owner._policy, None, "lease"
        self.library, self.bindings, self.artifact = None, None, None
        _CODE_ORIGINS[self] = owner, self.policy
        T._RAM_OWNERS.add(self); _CODE_CUSTODY.add(self)
    def require(self, source):
        original = _READS.get(source)
        if (type(source) is not _CoefficientRead or original is None or self.owner not in original[2]
                or _CODE.get(self.owner) is not self or self.policy is not source.frame.policy):
            raise TypeError("Basic LTC code mapping needs its actual coefficient Source/owner")
        owner, policy = _CODE_ORIGINS[self]
        def unchanged():
            if self.owner is not owner or self.policy is not policy or _CODE.get(owner) is not self:
                raise BasicSourceIntegrityError("Basic LTC original coefficient-code owner was replaced")
        unchanged()
        directory = Path(__file__).with_name("native") if self.owner._kernel_directory is None else self.owner._kernel_directory
        identity = T._KernelCustody._file_identity
        if self.artifact is None:
            self.artifact = tuple((path, identity(path)) for path in (directory / basic_table_library_name(),
                directory / "basic-tables-manifest.json", Path(__file__).with_name("kernels") / "basic_tables.cpp"))
            _CODE_ARTIFACTS[self] = self.artifact
        if self.artifact is not _CODE_ARTIFACTS.get(self) or any(identity(path) != before for path, before in self.artifact):
            raise BasicSourceIntegrityError("Basic LTC coefficient artifact changed")
        if self.library is not None:
            if _CODE_BINDINGS.get(self) != (self.library, self.bindings):
                raise BasicSourceIntegrityError("Basic LTC original coefficient mapping/binding changed")
            require_basic_kernel_bindings(self.bindings, self.library)
            return self.bindings
        if self.lease is None:
            actual = self.artifact[0][1]
            T._reserve(self, _safe_bytes(65536 + 2 * (0 if actual is None else actual[3])), "Basic LTC verified coefficient ABI4 mapping")
            source.require()
            unchanged()
        library = load_basic_table_kernel(self.owner._kernel_directory)
        if library is None: raise RuntimeError("Basic LTC requires its real ABI4 coefficient artifact; no decoder fallback")
        bindings = capture_basic_kernel_bindings(library, ("omni_basic_radix3_gather_f32",))
        source.require()
        unchanged()
        if self.artifact is not _CODE_ARTIFACTS.get(self) or any(identity(path) != before for path, before in self.artifact):
            raise BasicSourceIntegrityError("Basic LTC code mapping changed across admission")
        self.library, self.bindings = library, bindings
        _CODE_BINDINGS[self] = library, bindings
        return bindings


def close_ltc_kernel(owner):
    holder = _CODE.get(owner)
    if holder is None: return
    if (not owner._closing_call or owner._phase != "closing" or owner._active_source is not None
            or threading.get_ident() != owner._closing_thread):
        raise RuntimeError("Basic LTC code retires only in the original owner close")
    T._retire(holder); holder.library, holder.bindings = None, None
    _CODE.pop(owner, None); _CODE_CUSTODY.discard(holder)
    for registry in (_CODE_ORIGINS, _CODE_ARTIFACTS, _CODE_BINDINGS): registry.pop(holder, None)


class _CoefficientRead:
    """One real two-owner coefficient read; never a table-Source proxy.

    The entire packet is ACTIVITY. Only two <=128-cell coefficient windows
    are decoded, reused and dropped; no learned floating row is saved.
    """
    def __init__(self, key, frame, packet, gradient, binding):
        if key is not _KEY or frame not in _FRAMES: raise TypeError("Basic LTC coefficient Source lacks its actual frame")
        self.frame, self.packet, self.gradient, self.binding = frame, packet, gradient, binding
        self.owners, self.owner, self.policy = frame.origin[1][3:], frame.origin[1][3], frame.policy
        self._thread, self._operation = threading.get_ident(), "ltc-coefficient-read"
        self._pins, self._fence, self._extra = {}, None, None
        self._lease, self.grant_field, self._busy, self._closing, self._callbacks_closed = None, "_lease", False, False, False
        self._claims, self._baseline, self._metadata, self._workspace = None, None, None, None
        self._scratch, self._indices, self._leak, self._cap, self._dense, self._dense_gradient = None, None, None, None, None, None
        self._ready, self._calls, self._computed, self._integrity = (), (), False, None
        packet_binding = activity_binding(packet, allow_grad=frame.step is not None)
        gradient_binding = None if gradient is None else activity_binding(gradient)
        _READS[self] = (frame, frame.origin, self.owners, packet, gradient, binding, packet_binding, gradient_binding)
        _READ_CALLS[self] = self._calls
        _READ_CUSTODY.add(self); T._RAM_OWNERS.add(self)
    @classmethod
    def prepare(cls, frame, packet, gradient=None, *, binding=None):
        frame.require(bytes=True)
        if (_ACTIVE.get() is not frame or _CHILD.get() is not frame.origin[1][3] or frame.admitting):
            raise RuntimeError("Basic LTC coefficient Source needs its actual non-callback physical-child scope")
        shape = activity_binding(packet, allow_grad=frame.step is not None)[3]
        expected = (frame.inputs.shape[0], 4 * frame.origin[0].hidden_size)
        if shape != expected or gradient is not None and activity_binding(gradient)[3] != (shape[0], frame.origin[0].hidden_size):
            raise ValueError("Basic LTC physical step changed its actual packed-activity axes")
        if frame.step is not None and(binding is not None or gradient is not None or torch.is_grad_enabled()):
            from .basic_ltc_learning import require_ltc_binding
            require_ltc_binding(binding).require_read(gradient is not None)
        elif binding is not None or gradient is not None or torch.is_grad_enabled():
            raise RuntimeError("Basic LTC coefficient inference requires actual no_grad")
        source = cls(_KEY, frame, packet, gradient, binding)
        try:
            with ExitStack() as locks:
                for owner in sorted(source.owners, key=lambda value: value.owner_id):
                    locks.enter_context(owner._claim_lock)
                for owner in source.owners:
                    if (owner._closed or owner._closing_call or owner._active_source is not None or owner._active_update is not None
                            or owner._phase != ("idle" if frame.step is None else "basic-learning")):
                        raise RuntimeError("Basic LTC coefficients have another original owner operation")
                source._claims = tuple((owner, owner._claim_lock, owner._phase) for owner in source.owners)
                _READ_CLAIMS[source] = source._claims
                for owner in source.owners:
                    owner._active_source = source
                    owner._phase = "read-preparation"
            source._busy = True
            with frame.admission(): source._prepare()
            source._busy = False
            return source
        except BaseException as error:
            source._busy = False; error.retirement_owner = source
            try: source.close()
            except BaseException as cleanup:
                cleanup.retirement_owner, cleanup.operation_error = source, error
                raise cleanup from error
            raise
    def _identity(self, *, cleanup=False):
        original = _READS.get(self)
        if (original is None or self in _READ_RETIRED or threading.get_ident() != self._thread
                or self.frame is not original[0] or self.owners is not original[2] or self.binding is not original[5]):
            raise RuntimeError("Basic LTC coefficient Source lost its actual original lifetime")
        if not cleanup:
            self.frame.require()
            if (self.packet is not original[3] or self.gradient is not original[4]
                    or any(owner._active_source is not self or owner._phase not in ("read-preparation", "read", "read-closing") for owner in self.owners)):
                raise RuntimeError("Basic LTC coefficient Source lost its original claims/activity")
        return original
    def _prepare(self):
        original = self._identity()
        for owner in self.owners:
            self._pins[owner] = owner._pager.pin_cpu_source(owner, expected_name=owner.owner_id, expected_policy=self.policy)
        canonical = tuple(value for owner in self.frame.origin[1] for _name, value in owner._canonical())
        activities = (self.packet,) if self.gradient is None else (self.packet, self.gradient)
        if {value.untyped_storage()._cdata for value in canonical} & {value.untyped_storage()._cdata for value in activities}:
            raise BasicSourceIntegrityError("Basic LTC physical activity aliases canonical learned bytes")
        self._metadata = tuple(owner._metadata() for owner in self.owners)
        original_inputs = tuple(value for value in (self.frame.inputs, self.frame.state) if value is not None)
        self._fence = _Fence(canonical + activities + original_inputs); self._fence.enter()
        self._baseline = (tuple(owner._digests() for owner in self.owners), self.frame.digest(self.packet),
            None if self.gradient is None else self.frame.digest(self.gradient))
        _READ_SEALS[self] = self._baseline, self._metadata, self._pins, tuple(self._pins.items())
        if self._baseline[0] != tuple(owner._canonical_digest for owner in self.owners):
            raise BasicSourceIntegrityError("Basic LTC coefficient bytes changed before admission")
        batch = self.packet.shape[0]
        amount = _safe_bytes(16384 + BASIC_TABLE_SCRATCH_BYTES + 128 * 16 + batch * 128 * 128
            + sum(value.untyped_storage().nbytes() + (0 if value.is_contiguous() else value.numel() * 4) for value in activities))
        T._reserve(self, amount, "Basic LTC bounded physical activity/coefficient workspace")
        self.require()
        for field, value in (("_dense", self.packet), ("_dense_gradient", self.gradient)):
            if value is not None and not value.is_contiguous():
                dense = torch.empty(tuple(value.shape), dtype=torch.float32); setattr(self, field, dense)
                self.require(); before = _tensor_binding(dense); dense.copy_(value)
                if _tensor_binding(dense) != before[:-1] + (before[-1] + 1,) or self.frame.digest(dense) != self.frame.digest(value):
                    raise BasicSourceIntegrityError("Basic LTC admitted physical activity copy changed")
                self._ready += ((field, dense, self.frame.digest(value)),)
                _READ_DENSE[self] = self._ready
        self._scratch = torch.empty((BASIC_TABLE_SCRATCH_BYTES // 8,), dtype=torch.int64)
        self._indices = torch.empty((128,), dtype=torch.int64)
        self._leak, self._cap = torch.empty((128,), dtype=torch.float32), torch.empty((128,), dtype=torch.float32)
        self._extra = _Fence(tuple(value for value in (self._dense, self._dense_gradient) if value is not None)); self._extra.enter()
        self._workspace = tuple(None if value is None else _tensor_binding(value) for value in self._work())
        _READ_WORK[self] = self._workspace
        for owner in self.owners:
            holder = _CODE.get(owner)
            if holder is None: holder = _CoefficientCode(owner); _CODE[owner] = holder
            self._calls += ((holder, holder.require(self)),)
            _READ_CALLS[self] = self._calls
        self.require()
        for owner in self.owners: owner._phase = "read"
    def _work(self): return self._scratch, self._indices, self._leak, self._cap, self._dense, self._dense_gradient
    def require(self, *, deep=True):
        original = self._identity()
        if self._baseline is None or len(self._pins) != 2: raise RuntimeError("Basic LTC coefficient Source is not prepared")
        seal = _READ_SEALS.get(self)
        if (seal is None or self._baseline is not seal[0] or self._metadata is not seal[1]
                or self._pins is not seal[2] or tuple(self._pins.items()) != seal[3]
                or self._claims is not _READ_CLAIMS.get(self) or self._calls is not _READ_CALLS.get(self)):
            raise BasicSourceIntegrityError("Basic LTC original read/call/pin witnesses changed")
        for owner, pin in self._pins.items(): pin.require()
        if (tuple(owner._metadata() for owner in self.owners) != self._metadata
                or activity_binding(self.packet, allow_grad=self.frame.step is not None) != original[6]
                or (None if self.gradient is None else activity_binding(self.gradient)) != original[7]):
            raise BasicSourceIntegrityError("Basic LTC original coefficient/activity source changed")
        if deep:
            self.frame.require(bytes=True)
            if (tuple(owner._digests() for owner in self.owners), self.frame.digest(self.packet),
                    None if self.gradient is None else self.frame.digest(self.gradient)) != self._baseline:
                raise BasicSourceIntegrityError("Basic LTC actual coefficient/activity bytes changed")
        if not self._closing:
            if self._workspace is not None and (self._workspace is not _READ_WORK.get(self)
                    or tuple(None if value is None else _tensor_binding(value) for value in self._work()) != self._workspace):
                raise BasicSourceIntegrityError("Basic LTC bounded coefficient workspace changed")
            if self._ready and self._ready is not _READ_DENSE.get(self):
                raise BasicSourceIntegrityError("Basic LTC original ready-copy witnesses changed")
            for field, value, digest in self._ready if deep else ():
                if getattr(self, field) is not value or self.frame.digest(value) != digest:
                    raise BasicSourceIntegrityError("Basic LTC original physical activity copy changed")
        for holder, bindings in self._calls:
            if _CODE.get(holder.owner) is not holder or holder.bindings is not bindings or holder.require(self) is not bindings:
                raise BasicSourceIntegrityError("Basic LTC original coefficient call custody changed")
            require_basic_kernel_bindings(bindings, holder.library)
        return self
    def coefficients(self, first, count):
        self.require(deep=False)
        width = self.frame.origin[0].hidden_size
        if (type(first) is not int or type(count) is not int or first < 0 or not 1 <= count <= 128 or first + count > width):
            raise ValueError("Basic LTC coefficient request exceeds its exact bounded neuron window")
        for index in range(count): ctypes.c_int64.from_address(self._indices.data_ptr() + index * 8).value = first + index
        for (holder, bindings), output in zip(self._calls, (self._leak, self._cap)):
            owner = holder.owner
            function = require_basic_kernel_bindings(bindings, holder.library)[0]
            require_basic_kernel_success(function(owner._basic_codes.data_ptr(), owner.layout.weights.code_bytes,
                owner._basic_scales_le.data_ptr(), owner.layout.weights.scale_bytes, width, 1,
                self._indices.data_ptr(), count, 8, 0, -1, 0, 1, output.data_ptr(), count,
                self._scratch.data_ptr(), BASIC_TABLE_SCRATCH_BYTES))
        return self._leak[:count], self._cap[:count]
    def tiles(self, first, count):
        leak_logit, cap_logit = self.coefficients(first, count)
        leak = torch.nn.functional.softplus(leak_logit) + LTC_LEAK_FLOOR
        cap = torch.nn.functional.softplus(cap_logit) + LTC_CAPACITANCE_FLOOR
        packet = self.packet if self._dense is None else self._dense
        width = self.frame.origin[0].hidden_size
        h, u, v, drive = tuple(packet[:, offset * width + first:offset * width + first + count] for offset in range(4))
        g, r = torch.sigmoid(u), torch.tanh(v)
        derivative = (-leak * h + g * (r - h) + drive) / cap
        return h, g, r, derivative, leak, cap, leak_logit, cap_logit
    def forward(self, dt):
        self.require(); self._busy = True
        try:
            with self.frame.admission():
                width = self.frame.origin[0].hidden_size
                output = torch.empty((self.packet.shape[0], width), dtype=torch.float32); self.frame.promise.bind(output)
                for first in range(0, width, 128):
                    count = min(128, width - first)
                    h, _g, _r, derivative, *_rest = self.tiles(first, count)
                    value = torch.tanh(h + dt * derivative)
                    if not bool(torch.isfinite(value).all()): raise ValueError("Basic LTC physical output is not finite")
                    output[:, first:first + count] = value
                self._computed = True; self.require(); return output
        finally: self._busy = False
    def backward(self, dt):
        self.require(); self._busy = True
        try:
            with self.frame.admission():
                width = self.frame.origin[0].hidden_size
                downstream = self.gradient if self._dense_gradient is None else self._dense_gradient
                result = torch.empty_like(self.packet); self.frame.promise.bind(result)
                for first in range(0, width, 128):
                    count = min(128, width - first)
                    h, g, r, derivative, leak, cap, _l, _c = self.tiles(first, count)
                    y = torch.tanh(h + dt * derivative)
                    a = downstream[:, first:first + count] * (1. - y * y)
                    values = (a * (1. - dt * (leak + g) / cap), a * dt * (r - h) * g * (1. - g) / cap,
                        a * dt * g * (1. - r * r) / cap, a * dt / cap)
                    for offset, value in enumerate(values):
                        if not bool(torch.isfinite(value).all()): raise ValueError("Basic LTC physical adjoint is not finite")
                        result[:, offset * width + first:offset * width + first + count] = value
                self._computed = True; self.require(); return result
        finally: self._busy = False
    def gradient_group(self, owner, span, dt):
        self.require()
        if not self._computed or self.gradient is None or owner not in self.owners:
            raise RuntimeError("Basic LTC physical derivative must follow its actual completed activity adjoint")
        from .basic_ternary_layout import group_bit_span
        if span != group_bit_span(owner.layout.weights, span.group): raise ValueError("Basic LTC physical derivative has another group")
        with self.frame.admission():
            first, count = span.logical_start, span.trits
            h, _g, _r, derivative, _leak, cap, l, c = self.tiles(first, count)
            downstream = self.gradient if self._dense_gradient is None else self._dense_gradient
            y = torch.tanh(h + dt * derivative)
            a = downstream[:, first:first + count] * (1. - y * y)
            logit = l if owner is self.owners[0] else c
            slope = torch.where(logit > 20., torch.ones_like(logit), torch.sigmoid(logit))
            gradient = (-a * dt * (h if owner is self.owners[0] else derivative) / cap).sum(dim=0) * slope
            if not bool(torch.isfinite(gradient).all()): raise ValueError("Basic LTC coefficient gradient is not finite")
            return gradient
    def _finish_records(self):
        if self not in _READ_RETIRED: raise RuntimeError("Basic LTC read metadata cannot precede actual retirement")
        for registry in (_READS, _READ_CLAIMS, _READ_SEALS, _READ_WORK, _READ_DENSE, _READ_CALLS): registry.pop(self, None)
        _READ_CUSTODY.discard(self)
    def _require_top_mode(self):
        expected = self._extra if self._extra is not None and self._extra.active else self._fence
        if expected is not None and expected.active and _get_current_dispatch_mode() is not expected.mode:
            raise RuntimeError("Basic LTC coefficient cleanup refuses a foreign nested dispatch mode")
    def close(self):
        if self in _READ_RETIRED: self._finish_records(); return
        self._identity(cleanup=True)
        if self._busy or self._closing: raise RuntimeError("Basic LTC cannot close inside its actual coefficient operation")
        try:
            self._closing = True
            with self.frame.admission():
                self._require_top_mode()
                if not self._callbacks_closed and self._baseline is not None:
                    try: self.require()
                    except BaseException as error: self._integrity = error
                if self._extra is not None: self._extra.close(); self._extra = None
                _READ_DENSE.pop(self, None)
                self._ready = (); self._scratch = self._indices = self._leak = self._cap = self._dense = self._dense_gradient = None
                self._require_top_mode()
                T._retire(self)
                if not self._callbacks_closed and self._baseline is not None:
                    try: self.require()
                    except BaseException as error:
                        if self._integrity is None: self._integrity = error
                self._callbacks_closed = True
                self._require_top_mode()
                for owner, pin in tuple(self._pins.items()): pin.close(); self._pins.pop(owner)
                if self._fence is not None: self._fence.close(); self._fence = None
                for owner, lock, phase in _READ_CLAIMS.get(self, ()):
                    with lock:
                        if owner._active_source is self:
                            if owner._claim_lock is not lock or owner._phase not in (phase, "read-preparation", "read", "read-closing"):
                                raise RuntimeError("Basic LTC cleanup refuses another original participant phase/lock")
                            owner._phase = phase
                            owner._active_source = None
                self.packet, self.gradient = None, None
                _READ_RETIRED.add(self); self._finish_records()
        except BaseException as error: raise BasicOwnerCleanupPending(self, error) from error
        finally: self._closing = False
        if self._integrity is not None: raise self._integrity
    def retry_cleanup(self): self.close()
    def __enter__(self): return self.require()
    def __exit__(self, _kind, error, _traceback):
        try: self.close()
        except BaseException as cleanup:
            if error is not None: cleanup.operation_error = error
            raise


def require_basic_ltc(view):
    original = _VIEWS.get(view)
    if type(view) is not BasicLTCCell or original is None:
        raise TypeError("Basic LTC needs its actual private five-owner constructor")
    declaration, owners, modules, buffers, parameters, policy, frames = original
    if (view._modules is not modules or tuple(modules) != LTC_CHILDREN or tuple(modules.values()) != owners
            or view._buffers is not buffers or buffers or view._parameters is not parameters or parameters
            or view._frames is not frames or view.training or view._non_persistent_buffers_set
            or any(getattr(view, name, {}) for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))):
        raise BasicSourceIntegrityError("Basic LTC original structure/activity ownership changed")
    for owner, recipe in zip(owners, ltc_owner_recipes(declaration)):
        if (type(owner) is not BasicPackedOwner or owner not in _OWNERS or owner.owner_id != recipe.qualified_name
                or owner.layout != recipe.layout or owner._policy is not policy):
            raise BasicSourceIntegrityError("Basic LTC lost an original canonical plain projection")
    return original


def create_basic_ltc_view(domain, declaration, *owners):
    from .basic_native_factory import require_basic_ltc_birth
    require_basic_ltc_birth(domain, declaration, owners)
    return BasicLTCCell(_KEY, declaration, owners)


def ltc_projection_entry(owner, step=None):
    frame = _ACTIVE.get()
    if frame is None: return
    frame.require()
    if (frame.step is not step or _CHILD.get() is not owner or frame.admitting
            or owner not in frame.origin[1] or owner._active_source is not None):
        raise RuntimeError("Basic LTC callback cannot borrow another actual projection/Step entry")


def ltc_domain_cleanup_entry(domain):
    frame = _ACTIVE.get()
    if frame is not None and frame.domain is domain:
        raise RuntimeError("Basic domain cannot retire its actual in-flight LTC activity")


def ltc_source_originals(owner):
    """Actual child Source owns this extra family's LIFO fence, not the cell."""
    frame = _ACTIVE.get()
    if frame is None: return ()
    frame.require(bytes=True)
    if _CHILD.get() is not owner or owner not in frame.origin[1] or frame.admitting:
        raise RuntimeError("Basic LTC Source cannot borrow another actual child's original family")
    return tuple(value for actual in frame.origin[1] for _name, value in actual._canonical()) + tuple(
        value for value in (frame.inputs, frame.state) if value is not None)


def prepare_ltc_source_fence(source):
    frame = _ACTIVE.get()
    if frame is None: return
    from .basic_packed_owner import BasicReadSource, _SOURCES
    if (type(source) is not BasicReadSource or source not in _SOURCES or source._owner._active_source is not source
            or source._owner not in frame.origin[1][:3] or source._operation not in ("forward", "input-adjoint")
            or source._learning_step is not frame.step or source in _SOURCE_FENCES):
        raise TypeError("Basic LTC extra fence needs its actual ordinary projection Source")
    values = ltc_source_originals(source._owner)
    fence = _Fence(values)
    _SOURCE_FENCES[source] = frame, fence
    source._ltc_family_fence = fence
    fence.enter()


def require_ltc_source_fence(source):
    original = _SOURCE_FENCES.get(source)
    if original is not None:
        if source._ltc_family_fence is not original[1]:
            raise BasicSourceIntegrityError("Basic LTC original child-family fence was replaced")
        original[0].require(bytes=True)


def require_ltc_source_retirement(source):
    original = _SOURCE_FENCES.get(source)
    if original is None: return
    workspace = getattr(source, "_extra_fence", None)
    expected = workspace if workspace is not None and workspace.active else original[1]
    if expected.active and _get_current_dispatch_mode() is not expected.mode:
        raise RuntimeError("Basic LTC projection cleanup refuses a foreign nested dispatch mode")


def close_ltc_source_fence(source):
    original = _SOURCE_FENCES.get(source)
    if original is None: return
    require_ltc_source_retirement(source)
    original[1].close()
    _SOURCE_FENCES.pop(source, None); source._ltc_family_fence = None


def enroll_ltc_projection_binding(binding, owner, inputs):
    frame = _ACTIVE.get()
    if frame is None: return
    from .basic_autograd import BasicBackwardBinding, require_basic_backward_binding
    require_basic_backward_binding(binding, owner)
    if (type(binding) is not BasicBackwardBinding or frame.step is not binding.step or _CHILD.get() is not owner
            or owner not in frame.origin[1][:3] or binding.input_sha != frame.digest(inputs)):
        raise TypeError("Basic LTC enrollment needs its actual ordinary projection binding/input")
    frame.require(bytes=True); _BACKWARD_FRAMES[binding] = frame


@contextmanager
def ltc_backward_scope(binding):
    frame = _BACKWARD_FRAMES.get(binding)
    if frame is None:
        from .basic_ltc_learning import BasicLtcGuardBinding, BasicLtcStepBinding, require_ltc_binding
        if type(binding) in (BasicLtcGuardBinding, BasicLtcStepBinding): frame = require_ltc_binding(binding).frame
    if frame is None:
        yield; return
    from .basic_learning import current_basic_backward_binding
    if (current_basic_backward_binding() is not binding or binding.step is not frame.step
            or binding.owner not in frame.origin[1] or _ACTIVE.get() is not None):
        raise RuntimeError("Basic LTC backward family scope lacks its exact original callback")
    active, child = _ACTIVE.set(frame), _CHILD.set(binding.owner)
    try:
        frame.require(bytes=True)
        yield
        frame.require(bytes=True)
    finally: _CHILD.reset(child); _ACTIVE.reset(active)


def ltc_read_boundary(source):
    frame = _ACTIVE.get()
    if frame is None: return
    from .basic_packed_owner import BasicReadSource, _SOURCES
    original = _SOURCE_FENCES.get(source)
    if (type(source) is not BasicReadSource or source not in _SOURCES or source._owner not in frame.origin[1][:3]
            or _CHILD.get() is not source._owner or original is None or original[0] is not frame
            or source._ltc_family_fence is not original[1]):
        raise RuntimeError("Basic LTC native read lost its actual original-family Source fence")
    frame.require(bytes=True)


@contextmanager
def ltc_quota_boundary(step):
    frame = _ACTIVE.get()
    if frame is None:
        yield; return
    from .basic_learning import current_basic_backward_binding
    binding = current_basic_backward_binding()
    original = _BACKWARD_FRAMES.get(binding) if binding is not None else None
    if original is None:
        from .basic_ltc_learning import BasicLtcGuardBinding, BasicLtcStepBinding, require_ltc_binding
        if type(binding) in (BasicLtcGuardBinding, BasicLtcStepBinding): original = require_ltc_binding(binding).frame
    if frame.step is not step or original is not frame:
        raise RuntimeError("Basic LTC journal callback has another actual derivative Source")
    frame.require(bytes=True)
    yield
    frame.require(bytes=True)


class _Envelope(_BasicOutputStorage):
    def __init__(self, key, frame):
        if key is not _KEY or frame not in _FRAMES:
            raise TypeError("Basic LTC activity promise has no actual frame issuer")
        super().__init__(frame.owner)
        self.frame, self.policy, self.grant_field = frame, frame.policy, "lease"
        T._RAM_OWNERS.add(self)
    def close(self):
        if _ENDING.get() is not self.frame:
            raise RuntimeError("Basic LTC activity ends only at its actual completed/failed frontier")
        return super().close()
    def retry_cleanup(self):
        pending = T._RAM_PENDING.get(self)
        if pending is not None:
            if not self.owner._releasing_outputs:
                raise RuntimeError("Basic LTC unknown activity admission needs original owner cleanup")
            pending.close()
        super().retry_cleanup()
        if self.lease is None and not self.active and self.frame is not None:
            frame = self.frame
            frame.finish_retirement(); self.frame = None


def ltc_output_pending(value):
    return type(value) in (_Envelope, _RestoredActivity) and value in T._RAM_PENDING


class _RestoredActivity(_BasicOutputStorage):
    def __init__(self, key, owner, domain, guard):
        from .basic_native_state import require_basic_restore_guard
        require_basic_restore_guard(guard, domain)
        if key is not _KEY or domain._owners.get(owner.owner_id) is not owner:
            raise TypeError("Basic LTC restored DATA lacks its actual original deferred participant")
        super().__init__(owner)
        self.policy, self.grant_field = owner._policy, "lease"
        _RESTORED.add(self); T._RAM_OWNERS.add(self)
    def retry_cleanup(self):
        pending = T._RAM_PENDING.get(self)
        if pending is not None:
            if not self.owner._releasing_outputs: raise RuntimeError("Basic LTC restored DATA admission needs actual owner cleanup")
            pending.close()
        return super().retry_cleanup()


class _StorageTracker(TorchDispatchMode):
    def __init__(self, frame): super().__init__(); self.frame = frame
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        frame = self.frame; frame.require()
        result = function(*args, **(kwargs or {}))
        def track(value):
            if type(value) is torch.Tensor:
                if value.untyped_storage()._cdata not in frame.borrowed: frame.promise.bind(value)
            elif type(value) in (tuple, list):
                for child in value: track(child)
        track(result)
        return result


class _InputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, state, trigger, frame):
        frame.require(); ctx.frame = frame; frame.gate = weakref.ref(ctx)
        return inputs, state
    @staticmethod
    def backward(ctx, inputs_gradient, state_gradient):
        if torch.is_grad_enabled(): raise RuntimeError("Basic LTC higher-order autograd is unqualified")
        frame = ctx.frame
        if frame.gate is None or frame.gate() is not ctx:
            raise RuntimeError("Basic LTC backward lost its actual input/state frontier")
        with frame.guard.activate(frame.owner):
            frame.require(bytes=True)
            for value in (inputs_gradient, state_gradient):
                if value is not None: frame.promise.bind(value)
            _COMPLETED.add(frame); frame.guard.backward_complete = True; frame.close_graph()
        return inputs_gradient, state_gradient, None, None


class _Frame:
    def __init__(self, key, view, inputs, state, elapsed, step, domain):
        if key is not _KEY: raise TypeError("Basic LTC activity has no public frame issuer")
        self.view, self.origin = view, require_basic_ltc(view)
        self.owner, self.policy = self.origin[1][0], self.origin[5]
        self.domain, self.step, self.thread = domain, step, threading.get_ident()
        self.inputs, self.state, self.elapsed = inputs, state, elapsed
        self.input_binding = activity_binding(inputs, allow_grad=step is not None)
        self.state_binding = None if state is None else activity_binding(state, allow_grad=step is not None)
        self.input_sha, self.state_sha = self.digest(inputs), None if state is None else self.digest(state)
        self.promise, self.guard, self.gate = None, None, None
        self.admitting, self.forward_complete = False, False
        self.physical_bindings, self.return_ids = [], []
        self.pending_sources = {}
        self.borrowed = {value.untyped_storage()._cdata for value in (inputs, state) if value is not None}
        self.borrowed.update(value.untyped_storage()._cdata for owner in self.origin[1] for _name, value in owner._canonical())
        self.borrowed.update(owner._window_tensor.untyped_storage()._cdata for owner in self.origin[1])
        if step is not None: self.borrowed.add(step.autograd_trigger.untyped_storage()._cdata)
        family = tuple((owner, owner._canonical_state, owner._metadata(), owner._digests()) for owner in self.origin[1])
        if any(raw != owner._canonical_digest for owner, _state, _metadata, raw in family):
            raise BasicSourceIntegrityError("Basic LTC family drifted before its first activity admission")
        _FRAMES.add(self); view._frames.append(self)
        _FRAME_ORIGINS[self] = (view, self.origin, self.owner, self.policy, domain, step, self.thread,
            inputs, state, elapsed, self.input_binding, self.state_binding, self.input_sha, self.state_sha)
        _FAMILIES[self] = family
        self.promise = _Envelope(_KEY, self)  # Actual custody BEFORE first admission.
        _PROMISES[self] = weakref.ref(self.promise)
    def digest(self, value):
        self.owner._require_window()
        return logical_digest(value, self.owner._window, self.owner._window_address)
    def require(self, *, bytes=False):
        original = _FRAME_ORIGINS.get(self)
        current = (self.view, self.origin, self.owner, self.policy, self.domain, self.step, self.thread,
            self.inputs, self.state, self.elapsed, self.input_binding, self.state_binding, self.input_sha, self.state_sha)
        worker = False
        if self.thread != threading.get_ident() and self.step is not None:
            from .basic_learning import current_basic_backward_binding
            binding = current_basic_backward_binding()
            worker = binding is self.guard or binding in self.physical_bindings or _BACKWARD_FRAMES.get(binding) is self
        if (original is None or any(a is not b for a, b in zip(current, original)) or self not in _FRAMES
                or self in _RETIRED or self.thread != threading.get_ident() and not worker
                or require_basic_ltc(self.view) is not self.origin or self not in self.view._frames):
            raise RuntimeError("Basic LTC frame lost its actual original view/operands/thread")
        promise = _PROMISES.get(self)
        if (promise is None or promise() is not self.promise or self.promise.owner is not self.owner
                or self.promise.frame is not self or self.promise.policy is not self.policy
                or self.promise not in self.owner._outputs):
            raise BasicSourceIntegrityError("Basic LTC frame lost its actual original admitted activity custody")
        if (activity_binding(self.inputs, allow_grad=self.step is not None) != self.input_binding
                or self.state is not None and activity_binding(self.state, allow_grad=self.step is not None) != self.state_binding):
            raise BasicSourceIntegrityError("Basic LTC original input/state geometry changed")
        if bytes and (self.digest(self.inputs) != self.input_sha
                or self.state is not None and self.digest(self.state) != self.state_sha):
            raise BasicSourceIntegrityError("Basic LTC original input/state bytes changed")
        if bytes:
            family = _FAMILIES.get(self)
            if family is None or any(owner._canonical_state is not state or owner._metadata() != metadata
                    or owner._digests() != raw for owner, state, metadata, raw in family):
                raise BasicSourceIntegrityError("Basic LTC original five-owner family changed")
        return self
    @contextmanager
    def admission(self):
        self.require()
        before = None if self.step is None else self.step._admitting
        if self.admitting or before: raise RuntimeError("Basic LTC admission cannot reenter")
        self.admitting = True
        if self.step is not None: self.step._admitting = True
        try: yield
        finally:
            self.admitting = False
            if self.step is not None: self.step._admitting = before
    @contextmanager
    def child(self, owner, activity=None):
        self.require(bytes=True)
        if owner not in self.origin[1] or _CHILD.get() is not None or owner._active_source is not None:
            raise RuntimeError("Basic LTC child scope has another actual owner")
        token = _CHILD.set(owner)
        try:
            yield
            self.require(bytes=True)
        except BaseException as error:
            source = getattr(error, "retirement_owner", None)
            from .basic_packed_owner import BasicReadSource, _SOURCES
            if (activity is not None and type(source) is BasicReadSource and source in _SOURCES
                    and owner._active_source is source and source._owner is owner and source._activity is not None
                    and activity_binding(source._activity)[:-1] == activity_binding(activity, allow_grad=True)[:-1]
                    and source._operation == "forward" and source._learning_step is self.step
                    and (_SOURCE_FENCES.get(source) or (None,))[0] is self):
                self.pending_sources[owner] = source
            raise
        finally: _CHILD.reset(token)
    @contextmanager
    def activity(self):
        # This tracker NEVER spans a real child Source or saved-binding
        # context; a retained child fence must remain the actual LIFO owner.
        with _StorageTracker(self): yield
    def prepare(self):
        d, batch = self.origin[0], self.inputs.shape[0]
        joined, hidden = batch * (d.input_size + d.hidden_size), batch * d.hidden_size
        # A conservative admitted ACTIVITY/autograd envelope. No full learned
        # coefficient row is part of this budget or retained in the graph.
        amount = _safe_bytes(524288 + 4 * (32 * joined + (128 + 96 * d.solver_steps) * hidden)
            + self.inputs.untyped_storage().nbytes() + (0 if self.state is None else self.state.untyped_storage().nbytes()))
        pager = self.domain._working_pager
        from .basic_autograd import _pager_frame
        pager_binding = None if pager is None else _pager_frame(pager)
        values = tuple(value for value in (self.inputs, self.state) if value is not None) + tuple(
            value for owner in self.origin[1] for _name, value in owner._canonical())
        fence = _Fence(values); fence.enter()
        try:
            with self.admission(): T._reserve(self.promise, amount, "Basic LTC complete activity/autograd envelope")
        finally: fence.close()
        self.require(bytes=True)
        if pager is not self.domain._working_pager or pager is not None and _pager_frame(pager) != pager_binding:
            raise BasicSourceIntegrityError("Basic LTC original saved-activity pager changed during envelope admission")
    def close_graph(self):
        token = _ENDING.set(self)
        try: self.promise.close()
        finally: _ENDING.reset(token)
    def retire_source_refs(self):
        self.inputs, self.state = None, None
        _FRAME_ORIGINS.pop(self, None); _SOURCE_FINISHED.add(self)
        _FAMILIES.pop(self, None)
    def compute(self):
        d, step = self.origin[0], self.step
        state = self.state
        if state is None:
            with self.activity(): state = torch.zeros((self.inputs.shape[0], d.hidden_size), dtype=torch.float32)
        inputs = self.inputs
        if step is not None and torch.is_grad_enabled():
            from .basic_ltc_learning import capture_ltc_guard
            with self.activity(): joined = torch.cat((inputs, state), dim=-1)
            with self.child(self.owner): self.guard = capture_ltc_guard(step, self, joined)
            inputs, state = _InputGate.apply(inputs, state, step.autograd_trigger, self)
            self.guard.forward_complete = True
            joined = None
        with self.child(self.origin[1][2], inputs): drive = self.origin[1][2](inputs)
        self.promise.bind(drive)
        hidden = state
        dt = self.elapsed / d.solver_steps
        from .basic_ltc_learning import ltc_euler_projection
        for ordinal in range(d.solver_steps):
            with self.activity(): joined = torch.cat((inputs, hidden), dim=-1)
            with self.child(self.origin[1][0], joined): conductance = self.origin[1][0](joined)
            self.promise.bind(conductance)
            with self.child(self.origin[1][1], joined): reversal = self.origin[1][1](joined)
            self.promise.bind(reversal)
            with self.activity(): packet = torch.cat((hidden, conductance, reversal, drive), dim=-1)
            hidden = ltc_euler_projection(self, packet, dt, ordinal)
            joined = packet = conductance = reversal = None
        self.require(bytes=True); self.promise.bind(hidden); self.forward_complete = True
        if self.guard is None:self.close_graph()
        key = id(hidden)
        def forgotten(reference):
            current = _RETURNED.get(key)
            if current is not None and current[0] is reference: _RETURNED.pop(key, None)
        _RETURNED[key] = weakref.ref(hidden, forgotten), weakref.ref(self), activity_binding(hidden, allow_grad=step is not None), self.digest(hidden)
        self.return_ids.append(key)
        if self.guard is None:self.retire_source_refs()
        return hidden
    def finish_graph(self, step):
        if self.step is not step: raise RuntimeError("Basic LTC graph cleanup has another actual Step")
        if self not in _COMPLETED and not step._failed and self.gate is not None and self.gate() is not None:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic LTC input/state backward frontier remains live"))
        # A failed physical read can still own its exact quota/pin close ACK.
        # Settle that original read BEFORE dropping source refs needed by its
        # cleanup barrier; never replace it with a new coefficient Source.
        for source in tuple(_READ_CUSTODY):
            if source.frame is self: source.close()
        for owner, source in tuple(self.pending_sources.items()):
            source.close(); self.pending_sources.pop(owner)
        self.close_graph(); self.retire_source_refs()
    def finish_retirement(self):
        if self.promise.lease is not None or self.promise.active:
            raise RuntimeError("Basic LTC actual activity envelope remains held")
        self.inputs, self.state = None, None
        _RETIRED.add(self)
        if self in self.view._frames: self.view._frames.remove(self)
        for key in self.return_ids:
            actual = _RETURNED.get(key)
            if actual is not None and actual[1]() is self: _RETURNED.pop(key, None)
        _FRAME_ORIGINS.pop(self, None)
        _FAMILIES.pop(self, None)
        _PROMISES.pop(self, None)
        for binding, frame in tuple(_BACKWARD_FRAMES.items()):
            if frame is self: _BACKWARD_FRAMES.pop(binding, None)
    def failed(self):
        if self.step is not None: self.step.mark_failed()
        self.close_graph()
        if self.step is None and not self.pending_sources and not any(source.frame is self for source in _READ_CUSTODY):
            self.retire_source_refs()
    def retry_cleanup(self):
        for source in tuple(_READ_CUSTODY):
            if source.frame is self: source.close()
        for owner, source in tuple(self.pending_sources.items()):
            source.close(); self.pending_sources.pop(owner)
        if self.step is not None and not self.step._closed:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic LTC actual Step must settle before activity retirement"))
        self.close_graph()
        if self not in _SOURCE_FINISHED: self.retire_source_refs()
        self.owner.retry_cleanup()


class BasicLTCCell(torch.nn.Module):
    def __init__(self, key, declaration, owners):
        if key is not _KEY or type(declaration) is not BasicLtcDeclaration or len(owners) != 5:
            raise TypeError("Basic LTC has no arbitrary-owner/serialized constructor")
        super().__init__(); self._frames = []
        for role, owner in zip(LTC_CHILDREN, owners): self._modules[role] = owner
        self.training = False
        _VIEWS[self] = declaration, tuple(owners), self._modules, self._buffers, self._parameters, owners[0]._policy, self._frames
        require_basic_ltc(self)
    @property
    def input_size(self): return require_basic_ltc(self)[0].input_size
    @property
    def hidden_size(self): return require_basic_ltc(self)[0].hidden_size
    @property
    def solver_steps(self): return require_basic_ltc(self)[0].solver_steps
    def train(self, mode=True):
        if mode is not False: raise RuntimeError("Basic LTC learning requires its actual original Step")
        return super().train(False)
    def _apply(self, _function): raise RuntimeError("Basic LTC movement needs its actual CPU activity adapter")
    def __deepcopy__(self, _memo): raise RuntimeError("Basic LTC restoration needs genuine deferred MSS birth")
    def forward(self, inputs, state=None, elapsed=1.):
        original = require_basic_ltc(self)
        from .basic_native_factory import _OWNER_DOMAINS, require_basic_domain
        from .basic_learning import current_basic_learning_step
        domain = require_basic_domain(_OWNER_DOMAINS.get(original[1][0]))
        step = current_basic_learning_step(original[1][0])
        if step is None:
            domain.require_ready()
            if torch.is_grad_enabled(): raise RuntimeError("Basic LTC inference requires no_grad; no silent derivative loss")
        else: step.require_compute_entry(original[1][0])
        if (type(elapsed) not in (int, float) or not math.isfinite(elapsed)
                or activity_binding(inputs, allow_grad=step is not None)[3] != (inputs.shape[0], self.input_size)
                or state is not None and activity_binding(state, allow_grad=step is not None)[3] != (inputs.shape[0], self.hidden_size)):
            raise ValueError("Basic LTC needs actual CPUF32 batch/input/state and finite ordinary elapsed")
        if _ACTIVE.get() is not None: raise RuntimeError("Basic LTC activity cannot recursively reenter")
        frame = _Frame(_KEY, self, inputs, state, float(elapsed), step, domain)
        token = _ACTIVE.set(frame)
        try:
            frame.prepare()
            return frame.compute()
        except BaseException as error:
            frame.failed(); error.retirement_owner = frame
            raise
        finally: _ACTIVE.reset(token)


def ltc_activity_data(view, output):
    original = require_basic_ltc(view)
    entry = _RETURNED.get(id(output)); frame = None if entry is None else entry[1]()
    if (frame is None or entry[0]() is not output or frame.view is not view or not frame.forward_complete
            or frame in _RETIRED or frame.step is not None and not frame.step._closed):
        raise TypeError("Basic LTC activity DATA needs its actual completed returned state")
    if activity_binding(output, allow_grad=frame.step is not None) != entry[2] or frame.digest(output) != entry[3]:
        raise BasicSourceIntegrityError("Basic LTC returned state changed before actual DATA adoption")
    value = output.detach()
    return original[0], value, activity_binding(value), frame.digest(value)


class _SavedState:
    def __init__(self, key, declaration, value, binding, digest):
        if key is not _KEY: raise TypeError("Basic LTC DATA has no caller-issued verified/resume flag")
        _SAVED[self] = declaration, value, binding, digest


def ltc_activity_records(domain, *, verify_bytes=True):
    from .basic_native_factory import require_basic_domain, _LTC_ACTIVITY_ORIGINS, _COMPONENT_ORIGINS
    require_basic_domain(domain)._require_origin()
    data = _LTC_ACTIVITY_ORIGINS.get(domain)
    if data is None or domain._ltc_activity is not data:
        raise BasicSourceIntegrityError("Basic LTC activity DATA lost its actual retained map")
    component = _COMPONENT_ORIGINS[domain]
    if component[0]=="brain-v1":
        from .basic_native_factory import _BRAIN_PLANS
        declarations=tuple(request.declaration for request in _BRAIN_PLANS[domain][0].requests if request.kind=="ltc")
    elif component[0]=="ltc-v1":declarations=component[3]
    else:
        if data: raise BasicSourceIntegrityError("Non-LTC component acquired foreign liquid DATA")
        return ()
    records = []
    for declaration in declarations:
        entry = data.get(declaration.module_name)
        if entry is None: continue
        saved = _SAVED.get(entry)
        if type(entry) is not _SavedState or saved is None or saved[0] is not declaration:
            raise BasicSourceIntegrityError("Basic LTC DATA lost its actual original declaration")
        _d, value, binding, digest = saved
        view = domain._nodes.get(declaration.module_name)
        if (require_basic_ltc(view)[0] is not declaration or activity_binding(value) != binding
                or binding[3] != (binding[3][0], declaration.hidden_size)
                or verify_bytes and _data_digest(require_basic_ltc(view)[1][0], value) != digest):
            raise BasicSourceIntegrityError("Basic LTC original adopted activity DATA changed")
        records.append((entry,) + saved)
    if len(records) != len(data): raise BasicSourceIntegrityError("Basic LTC DATA includes another state namespace")
    return tuple(records)


def _data_digest(owner, value):
    owner._require_window()
    return logical_digest(value, owner._window, owner._window_address)


def adopt_ltc_activity(domain, view, output):
    from .basic_native_factory import require_basic_domain, _LTC_ACTIVITY_ORIGINS
    require_basic_domain(domain).require_ready()
    origin = require_basic_ltc(view)
    if domain._nodes.get(origin[0].module_name) is not view:
        raise TypeError("Basic LTC DATA has another actual component view")
    entry = _RETURNED.get(id(output)); frame = None if entry is None else entry[1]()
    if frame is None or frame.domain is not domain:
        raise TypeError("Basic LTC DATA has another original execution domain")
    domain._busy = True
    try:
        ltc_activity_records(domain)
        declaration, value, binding, digest = ltc_activity_data(view, output)
        _LTC_ACTIVITY_ORIGINS[domain][declaration.module_name] = _SavedState(_KEY, declaration, value, binding, digest)
        return value
    finally: domain._busy = False


def clear_ltc_activity(domain):
    from .basic_native_factory import _LTC_ACTIVITY_ORIGINS
    data = _LTC_ACTIVITY_ORIGINS.get(domain)
    if data is not None: data.clear()


def restore_ltc_activity(domain, records, reader, guard):
    from .basic_native_state import require_basic_restore_guard
    from .basic_native_factory import _LTC_ACTIVITY_ORIGINS
    require_basic_restore_guard(guard, domain)
    for declaration, key, shape, digest in records:
        require_basic_restore_guard(guard, domain); ltc_activity_records(domain)
        owner = require_basic_ltc(domain._nodes[declaration.module_name])[1][0]
        promise = _RestoredActivity(_KEY, owner, domain, guard)
        try:
            T._reserve(promise, _safe_bytes(2 * shape[0] * shape[1] * 4 + 65536 + 8192), "Basic LTC existing-MSS restored activity DATA")
            guard.require(); ltc_activity_records(domain)
            value = torch.empty(shape, dtype=torch.float32, device="cpu"); promise.bind(value)
            guard.require(); ltc_activity_records(domain)
            reader.copy_into(key, value, on_chunk=lambda *_args: guard.require())
            guard.require(); ltc_activity_records(domain)
            if _data_digest(owner, value) != digest:
                raise BasicSourceIntegrityError("Basic LTC restored activity differs from actual selected DATA digest")
            _LTC_ACTIVITY_ORIGINS[domain][declaration.module_name] = _SavedState(_KEY, declaration, value, activity_binding(value), digest)
        finally: promise.close()


__all__ = ["BasicLTCCell", "require_basic_ltc", "create_basic_ltc_view", "ltc_activity_data", "ltc_activity_records",
    "adopt_ltc_activity", "clear_ltc_activity", "restore_ltc_activity"]

from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
