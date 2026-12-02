"""Privately born plain-offset RMS/scalar views and bounded CPU read custody.

No full gain row is decoded to floating learned storage. ABI5 reads canonical
radix3 groups directly. inv-RMS is explicitly admitted S*8 ACTIVITY, and the
derivative window is128 F32 cells. No new store, global RNG or Root fate.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import threading
import weakref

import torch

from .basic_activity import activity_binding, activity_geometry
from .basic_gain_layout import BasicRmsDeclaration, BasicScalarDeclaration, gain_leaf
from .basic_gain_kernel import BASIC_GAIN_SCRATCH_BYTES, BASIC_GAIN_EXPORTS, basic_gain_library_name, load_basic_gain_kernel
from .basic_kernel_bindings import capture_basic_kernel_bindings, require_basic_kernel_bindings
from .basic_native_kernel import require_basic_kernel_success
from .basic_packed_owner import (_BasicOutputStorage, _Fence, _tensor_binding, _safe_bytes,
    BasicOwnerCleanupPending, BasicSourceIntegrityError)
from . import basic_tables as T
from .basic_best_work_reads import host_read


_KEY = object()
_VIEWS, _READS, _KERNELS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_LIBRARIES = weakref.WeakKeyDictionary()
_SEALS, _WORKSPACES, _STATISTICS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_DENSE_READY = weakref.WeakKeyDictionary()
_JOURNAL_TILE = ContextVar("omni_actual_basic_gain_journal_tile", default=None)
_CODE_BINDINGS = weakref.WeakKeyDictionary()  # Values contain no holder/source key.
_GAIN_FORWARD = ContextVar("omni_basic_single_gain_workspace", default=None)
_GAIN_LOANS = weakref.WeakKeyDictionary()
# Additional complete-operator timings: (activity samples, packed gain width).
_MEASURED_RMS_WORKSPACE_GEOMETRIES = frozenset(((1, 128), (1, 192),
    (2, 64), (2, 128), (2, 192), (2, 320),
    (4, 128), (4, 192), (4, 256), (4, 320), (4, 384)))
_MEASURED_RMS_WORKSPACE_WIDTHS = frozenset(width for _, width in _MEASURED_RMS_WORKSPACE_GEOMETRIES)


@contextmanager
def gain_spill_boundary(step):
    """Exact closed gain arm at ONE real Step spill callback, not a registry."""
    from .basic_learning import current_basic_backward_binding
    from .basic_gain_learning import BasicGainBackwardBinding, require_gain_binding
    binding = current_basic_backward_binding()
    if type(binding) is not BasicGainBackwardBinding:
        yield  # Ordinary/matrix/table paths keep their existing guard.
        return
    require_gain_binding(binding)
    source = binding.owner._active_source
    if (type(source) is not BasicGainReadSource or source not in _READS or source.step is not step
            or source.binding is not binding or not step._admitting or step._spill is None):
        raise RuntimeError("Basic gain spill callback lost its exact active Source/Step")
    with source._spill_boundary(): yield


def require_basic_gain(view):
    origin = _VIEWS.get(view)
    if type(view) not in (BasicRMSNorm, BasicPackedScalar) or origin is None:
        raise TypeError("Basic RMS/scalar needs its actual privately issued composite")
    declaration, leaf, leaf_origin, modules, buffers, parameters = origin
    child = "scale_delta" if type(declaration) is BasicRmsDeclaration else "levels"
    if (view._modules is not modules or set(modules) != {child} or modules[child] is not leaf
            or view._buffers is not buffers or buffers or view._parameters is not parameters or parameters
            or view.training or view._non_persistent_buffers_set
            or T.require_basic_table(leaf, kind="embedding") is not leaf_origin
            or any(getattr(view, field, {}) for field in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))):
        raise BasicSourceIntegrityError("Basic original RMS/scalar view/child/control structure changed")
    return origin


def create_basic_gain_view(domain, declaration, leaf):
    from .basic_native_factory import require_basic_gain_birth
    require_basic_gain_birth(domain, declaration, leaf)
    kind = BasicRMSNorm if type(declaration) is BasicRmsDeclaration else BasicPackedScalar
    return kind(_KEY, declaration, leaf)


class _GainView(torch.nn.Module):
    def __init__(self, key, declaration, leaf):
        if key is not _KEY: raise TypeError("Basic gain composites have no public/JSON issuer")
        expected = gain_leaf(declaration)
        original = T.require_basic_table(leaf, kind="embedding")
        if original[0] != expected: raise ValueError("Basic gain leaf differs from its exact zero-offset declaration")
        super().__init__()
        self._modules["scale_delta" if type(declaration) is BasicRmsDeclaration else "levels"] = leaf
        self.training = False
        _VIEWS[self] = declaration, leaf, original, self._modules, self._buffers, self._parameters
    @property
    def gain_owner(self): return require_basic_gain(self)[2][1]
    def train(self, mode=True):
        if mode is not False: raise RuntimeError("Basic composite learning requires its actual issued causal Step")
        return super().train(False)
    def _apply(self, _method): raise RuntimeError("Basic composite movement needs its actual CPU source adapter")
    def __deepcopy__(self, _memo): raise RuntimeError("Basic composite restore requires genuine MSS/deferred birth")


class BasicRMSNorm(_GainView):
    @property
    def eps(self): return require_basic_gain(self)[0].eps
    def forward(self, inputs):
        borrowed = host_read("rms", self, inputs)
        if borrowed is not NotImplemented: return borrowed
        from .basic_learning import current_basic_learning_step
        step = current_basic_learning_step(self.gain_owner)
        if step is not None:
            from .basic_gain_learning import rms_projection
            return rms_projection(step, self, inputs)
        if _single_gain_candidate(self, inputs):
            token = _GAIN_FORWARD.set(self)
            try:
                with BasicGainReadSource.prepare(self, inputs) as source: return source.compute()
            finally:
                _GAIN_FORWARD.reset(token)
        with BasicGainReadSource.prepare(self, inputs) as source: return source.compute()


class BasicPackedScalar(_GainView):
    @property
    def base(self): return require_basic_gain(self)[0].base
    def forward(self):
        borrowed = host_read("scalar", self)
        if borrowed is not NotImplemented: return borrowed
        from .basic_learning import current_basic_learning_step
        step = current_basic_learning_step(self.gain_owner)
        if step is not None:
            from .basic_gain_learning import scalar_projection
            return scalar_projection(step, self)
        if _single_gain_candidate(self, None):
            token = _GAIN_FORWARD.set(self)
            try:
                with BasicGainReadSource.prepare(self) as source: return source.compute()
            finally:
                _GAIN_FORWARD.reset(token)
        with BasicGainReadSource.prepare(self) as source: return source.compute()


class _GainOutput(_BasicOutputStorage):
    def __init__(self, key, source):
        if key is not _KEY or source not in _READS: raise TypeError("Basic gain output lacks its actual Source issuer")
        super().__init__(source.owner)
        self.policy, self.grant_field = source.policy, "lease"
        T._RAM_OWNERS.add(self)  # RAM custody only; not a table Source/role grant.
    def retry_cleanup(self):
        pending = T._RAM_PENDING.get(self)
        if pending is not None:
            source = self.owner._active_source
            if not self.owner._releasing_outputs or source is None or source._operation != "cleanup":
                raise RuntimeError("Basic gain pending admission retires only in actual owner cleanup")
            pending.close()
        return super().retry_cleanup()


def gain_output_pending(value): return type(value) is _GainOutput and value in T._RAM_PENDING


class _KernelCustody:
    def __init__(self, owner):
        self.owner, self.policy, self.lease, self.library = owner, owner._policy, None, None
        self.grant_field, self.artifact = "lease", None
        self.bindings = None
        T._RAM_OWNERS.add(self)
    def require(self, source):
        if _KERNELS.get(self.owner) is not self or source.owner is not self.owner or source.policy is not self.policy:
            raise RuntimeError("Basic gain code mapping lost its exact original Source/owner")
        if self.library is not None:
            self.targets(self.bindings, self.library)
            return self.library
        if self in _CODE_BINDINGS or self.bindings is not None:
            raise BasicSourceIntegrityError("Basic gain original call bindings cannot be rebound")
        directory = Path(__file__).with_name("native") if self.owner._kernel_directory is None else self.owner._kernel_directory
        identity = T._KernelCustody._file_identity
        if self.artifact is None:
            self.artifact = tuple((path, identity(path)) for path in (directory / basic_gain_library_name(),
                directory / "basic-gains-manifest.json", Path(__file__).with_name("kernels") / "basic_gains.cpp"))
        def check():
            if any(identity(path) != original for path, original in self.artifact):
                raise BasicSourceIntegrityError("Basic gain artifact changed across its original mapping admission")
        check()
        if self.lease is None:
            original = self.artifact[0][1]
            T._reserve(self, _safe_bytes(65536 + 2 * (0 if original is None else original[3])), "Basic ABI5 verified gain code mapping")
            source.require(); check()
        library = load_basic_gain_kernel(self.owner._kernel_directory)
        if library is None: raise RuntimeError("Basic separate ABI5 artifact is absent; no unpack/arithmetic fallback")
        bindings = capture_basic_kernel_bindings(library, BASIC_GAIN_EXPORTS)
        self.library, self.bindings = library, bindings
        _CODE_BINDINGS[self] = library, bindings
        source.require(); check(); self.targets(bindings, library)
        return library
    def targets(self, bindings, library):
        original = _CODE_BINDINGS.get(self)
        if (original is None or library is not original[0] or bindings is not original[1]
                or self.library is not original[0] or self.bindings is not original[1]):
            raise BasicSourceIntegrityError("Basic gain original kernel/binding custody changed")
        return require_basic_kernel_bindings(bindings, library)


def close_gain_kernel(owner):
    current = _KERNELS.get(owner)
    if current is None: return
    if (not owner._closing_call or owner._phase != "closing" or owner._active_source is not None
            or threading.get_ident() != owner._closing_thread):
        raise RuntimeError("Basic gain mapping retires only in its original owner close")
    T._retire(current); current.library, current.bindings = None, None
    _CODE_BINDINGS.pop(current, None); _KERNELS.pop(owner, None)


class BasicGainReadSource:
    def __init__(self, key, view, inputs, gradient, step, binding, geometry):
        if key is not _KEY: raise TypeError("Basic gain Source has no generic callable/serialized issuer")
        self.view, self.origin = view, require_basic_gain(view)
        self.owner, self.policy = self.origin[2][1], self.origin[2][3]
        self.inputs, self.gradient, self.step, self.binding = inputs, gradient, step, binding
        self._thread, self._operation = threading.get_ident(), "gain-read"
        self._pin, self._fence, self._extra_fence, self._stats_fence, self._lease = None, None, None, None, None
        self._scratch, self._statistics, self._tile, self._dense, self._dense_gradient = None, None, None, None, None
        self._metadata, self._baseline, self._workspace, self._statistics_sha = None, None, None, None
        self._closed, self._busy, self._closing, self._callbacks_closed, self._integrity = False, False, False, False, None
        self._computed = False
        self.grant_field = "_lease"
        identity = lambda value: None if value is None else self._activity_binding(value)
        self._input_binding, self._gradient_binding = identity(inputs), identity(gradient)
        _READS[self] = (view, self.origin, self.owner, self.policy, inputs, gradient, step, binding,
            geometry, self._input_binding, self._gradient_binding)
        T._RAM_OWNERS.add(self)

    @classmethod
    def prepare(cls, view, inputs=None, gradient=None, *, step=None, binding=None):
        origin = require_basic_gain(view)
        declaration, owner = origin[0], origin[2][1]
        from .basic_host_phase import basic_host_projection_entry
        basic_host_projection_entry(owner)
        from .basic_connected_activity import basic_connected_activity_projection_entry
        basic_connected_activity_projection_entry(owner)
        from .basic_preview import basic_preview_projection_entry
        basic_preview_projection_entry(owner)
        if type(declaration) is BasicRmsDeclaration:
            leading, samples = activity_geometry(inputs, declaration.dimensions, allow_grad=step is not None)
            if gradient is not None and activity_geometry(gradient, declaration.dimensions) != (leading, samples):
                raise ValueError("Basic RMS downstream changed its original leading geometry")
            geometry = leading, samples, declaration.dimensions, (*leading, declaration.dimensions)
        else:
            if inputs is not None: raise ValueError("Basic residual scalar has no invented input projection")
            if gradient is not None and (tuple(gradient.shape) != () or gradient.dtype != torch.float32):
                raise ValueError("Basic scalar backward needs its actual scalar F32 downstream")
            geometry = (), 1, declaration.digits, ()
        if step is None:
            if gradient is not None or binding is not None or torch.is_grad_enabled() or owner.training:
                raise RuntimeError("Basic gain inference requires eval/no_grad, not silent derivative loss")
        elif binding is None and gradient is None and not torch.is_grad_enabled():
            step.require_compute_entry(owner)
        else:
            from .basic_gain_learning import require_gain_binding
            require_gain_binding(binding, view).require_read(gradient is not None)
            if binding.step is not step: raise RuntimeError("Basic gain read borrowed another Step")
        source = cls(_KEY, view, inputs, gradient, step, binding, geometry)
        if step is not None and binding is None:
            from .basic_learning import issue_basic_operational_read
            issue_basic_operational_read(step,source,owner)
        with owner._claim_lock:
            if (owner._closed or owner._closing_call or owner._phase != ("idle" if step is None else "basic-learning")
                    or owner._active_source is not None or owner._active_update is not None
                    or step is not None and owner.__dict__.get("_basic_learning_step") is not step):
                raise RuntimeError("Basic gain Source cannot replace another actual owner claim")
            owner._active_source, owner._phase = source, "read-preparation"
        try:
            source._busy = True  # BEFORE pin/allocation/quota callbacks, including inference.
            with source._barrier(): source._prepare()
            source._busy = False
            return source
        except BaseException as error:
            source._busy = False
            try: source.close()
            except BaseException as cleanup:
                cleanup.operation_error, cleanup.retirement_owner = error, source
                raise cleanup from error
            raise

    def _activity_binding(self, value):
        return (_tensor_binding(value) if type(self.origin[0]) is BasicScalarDeclaration else
            activity_binding(value, allow_grad=self.step is not None))
    def _digest(self, value):
        if value is None: return None
        if type(self.origin[0]) is BasicScalarDeclaration: return self.owner._digest(value)
        return self.owner._activity_digest(value)
    def _identity(self, *, cleanup=False):
        original = _READS.get(self)
        if (original is None or self._closed or threading.get_ident() != self._thread or self.owner._closed
                or self.owner._active_source is not self or self.owner._phase not in ("read-preparation", "read", "read-closing")
                or any(a is not b for a, b in zip((self.view, self.origin, self.owner, self.policy,
                    self.inputs, self.gradient, self.step, self.binding), original[:8]))):
            raise RuntimeError("Basic gain Source lost its exact original owner/thread/operands")
        if not cleanup and require_basic_gain(self.view) is not self.origin:
            raise BasicSourceIntegrityError("Basic gain changed its original composite/control semantics")
        return original
    @contextmanager
    def _barrier(self):
        self._identity(cleanup=True)
        if self.step is None: yield; return
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(self.step, self.owner)
        before = self.step._admitting
        if before: raise RuntimeError("Basic gain callback cannot reenter its actual Step")
        self.step._admitting = True
        try: yield
        finally: self.step._admitting = before
    def _prepare(self):
        owner, original = self.owner, self._identity()
        self._pin = owner._pager.pin_cpu_source(owner, expected_name=owner.owner_id, expected_policy=self.policy)
        canonical = tuple(value for _name, value in owner._canonical())
        activities = tuple(value for value in (self.inputs, self.gradient) if value is not None)
        if {v.untyped_storage()._cdata for v in canonical} & {v.untyped_storage()._cdata for v in activities}:
            raise BasicSourceIntegrityError("Basic gain activity aliases canonical storage")
        self._metadata = owner._metadata()
        self._fence = _Fence(canonical + activities); self._fence.enter()
        self._baseline = owner._digests(), self._digest(self.inputs), self._digest(self.gradient)
        _SEALS[self] = self._metadata, self._baseline
        if self._baseline[0] != owner._canonical_digest: raise BasicSourceIntegrityError("Basic gain raw owner drift before admission")
        stat_bytes = original[8][1] * 8 if self.gradient is not None and self.inputs is not None else 0
        amount = _safe_bytes(8192 + BASIC_GAIN_SCRATCH_BYTES + 128 * 4 + stat_bytes
            + sum(v.untyped_storage().nbytes() + (0 if v.is_contiguous() else v.numel() * 4) + v.ndim * 256 for v in activities))
        purpose = "Basic gain original activity and bounded statistics workspace"
        if _GAIN_FORWARD.get() is not self.view or not _prepay_gain_output(self, amount, purpose):
            T._reserve(self, amount, purpose)
        self.require()
        for field, value in (("_dense", self.inputs), ("_dense_gradient", self.gradient)):
            if value is not None and not value.is_contiguous():
                dense = torch.empty(tuple(value.shape), dtype=torch.float32)
                setattr(self, field, dense); self.require()
                before = _tensor_binding(dense); dense.copy_(value)
                if _tensor_binding(dense) != before[:-1] + (before[-1] + 1,) or self._digest(dense) != self._digest(value):
                    raise BasicSourceIntegrityError("Basic admitted gain activity copy changed original bytes")
                # Byte-check this copy only AFTER population, but protect it
                # through construction/callbacks for any later copy too.
                _DENSE_READY[self] = _DENSE_READY.get(self, ()) + ((field, dense, _tensor_binding(dense), self._digest(value)),)
        self._scratch = torch.empty((BASIC_GAIN_SCRATCH_BYTES // 8,), dtype=torch.int64)
        self._tile = torch.empty((128,), dtype=torch.float32)
        if stat_bytes: self._statistics = torch.empty((original[8][1],), dtype=torch.float64)
        derived = tuple(v for v in (self._dense, self._dense_gradient) if v is not None)
        if derived: self._extra_fence = _Fence(derived); self._extra_fence.enter()
        self._workspace = tuple(None if v is None else _tensor_binding(v) for v in self._work())
        _WORKSPACES[self] = self._workspace
        self.require(); owner._phase = "read"
    def _work(self): return self._scratch, self._tile, self._statistics, self._dense, self._dense_gradient
    def require(self, *, verify_bytes=True):
        from .basic_learning import require_basic_operational_read
        require_basic_operational_read(self)
        original = self._identity()
        if self._pin is None or self._baseline is None: raise RuntimeError("Basic gain Source is not prepared")
        self._pin.require()
        seal = _SEALS.get(self)
        if (seal is None or self._metadata is not seal[0] or self._baseline is not seal[1]
                or self.owner._metadata() != self._metadata or self._input_binding is not original[9] or self._gradient_binding is not original[10]
                or (None if self.inputs is None else self._activity_binding(self.inputs)) != self._input_binding
                or (None if self.gradient is None else self._activity_binding(self.gradient)) != self._gradient_binding):
            raise BasicSourceIntegrityError("Basic gain original window/owner/activity geometry changed")
        expected_workspace = _WORKSPACES.get(self)
        if not self._closing and expected_workspace is not None:
            if (self._workspace is not expected_workspace
                    or tuple(None if v is None else _tensor_binding(v) for v in self._work()) != self._workspace):
                raise BasicSourceIntegrityError("Basic gain workspace geometry/storage changed")
        call = _LIBRARIES.get(self)
        if call is not None:
            holder = _KERNELS.get(self.owner)
            if holder is None: raise BasicSourceIntegrityError("Basic gain Source lost its original code holder")
            holder.targets(call[1], call[0])
        if verify_bytes:
            if (self.owner._digests(), self._digest(self.inputs), self._digest(self.gradient)) != self._baseline:
                raise BasicSourceIntegrityError("Basic gain original canonical/activity bytes changed")
            if not self._closing:
                for field, dense, binding, expected in _DENSE_READY.get(self, ()):
                    if (getattr(self, field) is not dense or _tensor_binding(dense) != binding
                            or self._digest(dense) != expected):
                        raise BasicSourceIntegrityError("Basic gain original admitted logical copy changed")
                actual = _STATISTICS.get(self)
                if actual is not None:
                    if (self._statistics is not actual[0] or self._statistics_sha is not actual[1]
                            or self.owner._digest(self._statistics) != actual[1]):
                        raise BasicSourceIntegrityError("Basic gain original inverse-RMS statistics changed")
                elif self._statistics_sha is not None:
                    raise BasicSourceIntegrityError("Basic gain statistics have no actual native-issued original witness")
        return self
    def compute(self):
        self.require()
        if self._busy or self._computed or self._closing or self.owner._phase != "read" or torch.is_grad_enabled():
            raise RuntimeError("Basic gain native read has no exclusive no_grad phase")
        with self._barrier():
            self._busy = True
            promise = None
            try:
                holder = _KERNELS.get(self.owner)
                if holder is None: holder = _KernelCustody(self.owner); _KERNELS[self.owner] = holder
                library = holder.require(self)
                bindings = holder.bindings
                targets = holder.targets(bindings, library)
                _LIBRARIES[self] = library, bindings
                leading, samples, width, shape = _READS[self][8]
                count = samples * width if self.inputs is not None else 1
                promise = _GainOutput(_KEY, self)
                amount = _safe_bytes(4096 + count * 4)
                if self not in _GAIN_LOANS or not T._borrow_workspace_output(
                        _GAIN_LOANS, self, promise, amount, _GainOutput, _stock_gain_loan):
                    T._reserve(promise, amount, "Basic gain output native storage custody")
                self.require()
                output = torch.empty(shape, dtype=torch.float32); promise.bind(output); self.require()
                holder.targets(bindings, library)
                owner, declaration = self.owner, self.origin[0]
                common = (owner._basic_codes.data_ptr(), owner.layout.weights.code_bytes,
                    owner._basic_scales_le.data_ptr(), owner.layout.weights.scale_bytes)
                scratch = self._scratch.data_ptr(), BASIC_GAIN_SCRATCH_BYTES
                inputs = self.inputs if self._dense is None else self._dense
                gradient = self.gradient if self._dense_gradient is None else self._dense_gradient
                if inputs is not None:
                    arguments = (inputs.data_ptr(), count)
                    if gradient is None:
                        status = targets[0](*arguments, *common, samples, width,
                            declaration.eps, output.data_ptr(), count, *scratch)
                    else:
                        status = targets[1](*arguments, gradient.data_ptr(), count,
                            *common, samples, width, declaration.eps, output.data_ptr(), count,
                            self._statistics.data_ptr(), samples, *scratch)
                elif gradient is None:
                    status = targets[2](*common, width, declaration.base, output.data_ptr(), 1, *scratch)
                else:
                    status = targets[3](*common, width, declaration.base,
                        gradient.data_ptr(), 1, output.data_ptr(), 1, *scratch)
                require_basic_kernel_success(status)
                self._computed = True
                if self._statistics is not None:
                    self._statistics_sha = owner._digest(self._statistics)
                    _STATISTICS[self] = self._statistics, self._statistics_sha
                    self._stats_fence = _Fence((self._statistics,)); self._stats_fence.enter()
                self.require()
                if self.gradient is None:
                    from .basic_cortical_inspection import observe_basic_output
                    observe_basic_output(self,self.inputs,output)
                    self.require()
                return output
            finally:
                self._busy = False
                if promise is not None: promise.close()
    def gradient_group(self, span):
        from .basic_gain_learning import require_gain_binding
        require_gain_binding(self.binding, self.view).require_read(True)
        self.require(verify_bytes=False)
        if (self.inputs is None or self.gradient is None or self._statistics_sha is None or self._busy or self._closing
                or _JOURNAL_TILE.get() is not None):
            raise RuntimeError("Basic gain gradient tile has no original completed native backward statistics")
        _leading, samples, width, _shape = _READS[self][8]
        inputs = self.inputs if self._dense is None else self._dense
        gradient = self.gradient if self._dense_gradient is None else self._dense_gradient
        with self._barrier():
            self._busy = True
            try:
                library, bindings = _LIBRARIES[self]
                targets = _KERNELS[self.owner].targets(bindings, library)
                require_basic_kernel_success(targets[4](inputs.data_ptr(), inputs.numel(),
                    gradient.data_ptr(), gradient.numel(), self._statistics.data_ptr(), samples, samples, width,
                    span.logical_start, span.trits, self._tile.data_ptr(), span.trits))
                return self._tile[:span.trits]
            finally: self._busy = False

    @contextmanager
    def journal_tile(self, binding, span, gradient):
        """One actual emitted tile, held only through SAME journal staging."""
        from .basic_gain_learning import require_gain_binding
        require_gain_binding(binding, self.view).require_read(True)
        self.require(verify_bytes=False)
        if (binding is not self.binding or _JOURNAL_TILE.get() is not None or self._busy or self._closing
                or gradient.dtype != torch.float32 or tuple(gradient.shape) != (span.trits,)):
            raise RuntimeError("Basic gain journal tile has another original callback/geometry")
        frame = (self, binding, gradient, _tensor_binding(gradient), self.owner._digest(gradient))
        fence = _Fence((gradient,)); fence.enter()
        token = _JOURNAL_TILE.set(frame)
        try: yield
        finally: _JOURNAL_TILE.reset(token); fence.close()

    @contextmanager
    def _spill_boundary(self):
        """Stats+tile raw checks ONLY around one real fallible callback.

        This deliberately does not rehash x/dy on each callback-free tile.
        The existing Step guard owns x/dy; private native stats and <=512B
        emitted tile are the extra exact operands at selected-drive calls.
        """
        frame = _JOURNAL_TILE.get()
        if (type(frame) is not tuple or len(frame) != 5 or frame[0] is not self or frame[1] is not self.binding
                or self._busy or self._closing or not self.step._admitting):
            raise RuntimeError("Basic gain spill callback has no actual lexical journal tile")
        statistics = _STATISTICS.get(self)
        def check():
            self.require(verify_bytes=False)
            if (frame is not _JOURNAL_TILE.get() or _tensor_binding(frame[2]) != frame[3]
                    or self.owner._digest(frame[2]) != frame[4]):
                raise BasicSourceIntegrityError("Basic gain emitted derivative tile changed in selected-drive callback")
            if statistics is not None and (self._statistics is not statistics[0]
                    or self._statistics_sha is not statistics[1] or _STATISTICS.get(self) is not statistics
                    or self.owner._digest(statistics[0]) != statistics[1]):
                raise BasicSourceIntegrityError("Basic gain inverse-RMS statistics changed in selected-drive callback")
        check()
        values = (frame[2],) + (() if statistics is None else (statistics[0],))
        fence = _Fence(values); fence.enter()
        self._busy, operation_error = True, None
        try:
            try: yield
            except BaseException as error: operation_error = error; raise
            finally:
                try: check()
                except BaseException as integrity:
                    if operation_error is not None: integrity.operation_error = operation_error
                    raise integrity from operation_error
        finally:
            self._busy = False
            fence.close()
    def close(self):
        if self._closed: return
        self._identity(cleanup=True)
        frame = _JOURNAL_TILE.get()
        if self._busy or self._closing or frame is not None and frame[0] is self:
            raise RuntimeError("Basic gain callback cannot retire its in-flight Source")
        with self._barrier():
            self._closing = True; self.owner._phase = "read-closing"
            try:
                if not self._callbacks_closed and self._baseline is not None:
                    try: self.require()
                    except BaseException as error: self._integrity = error
                # Drop only derived workspace fences BEFORE their storage /
                # promise retirement. Original source fence/pin stay through
                # every real lease-release callback.
                if self._stats_fence is not None: self._stats_fence.close(); self._stats_fence = None
                if self._extra_fence is not None: self._extra_fence.close(); self._extra_fence = None
                _DENSE_READY.pop(self, None); _STATISTICS.pop(self, None)
                self._scratch, self._statistics, self._tile, self._dense, self._dense_gradient = None, None, None, None, None
                if self in _GAIN_LOANS:
                    T._handoff_workspace_output(_GAIN_LOANS, self)
                T._retire(self)
                if not self._callbacks_closed and self._baseline is not None:
                    try: self.require()
                    except BaseException as error:
                        if self._integrity is None: self._integrity = error
                self._callbacks_closed = True
                if self._pin is not None: self._pin.close(); self._pin = None
                if self._fence is not None: self._fence.close(); self._fence = None
                self.inputs, self.gradient = None, None
                self.owner._active_source, self.owner._phase = None, "idle" if self.step is None else "basic-learning"
                self._closed = True; _READS.pop(self, None); _LIBRARIES.pop(self, None)
                from .basic_learning import retire_basic_operational_read
                retire_basic_operational_read(self)
                _SEALS.pop(self, None); _WORKSPACES.pop(self, None); _STATISTICS.pop(self, None)
                _DENSE_READY.pop(self, None)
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


_GAIN_LOAN_METHODS = tuple((cls, name, fn, code, id(code)) for cls, names in (
    (BasicRMSNorm, ("forward",)), (BasicPackedScalar, ("forward",)),
    (BasicGainReadSource, ("_prepare", "compute", "close", "_work")),
    (_GainOutput, ("bind", "close"))) for name in names for fn in (getattr(cls, name),) for code in (fn.__code__,))


def _single_gain_candidate(view, inputs):
    if not T._TABLE_LOAN_TARGET or _GAIN_FORWARD.get() is not None:
        return False
    role = _VIEWS.get(view)
    if role is None:
        return False
    if type(view) is BasicPackedScalar:
        return inputs is None and 16 <= role[0].digits <= 137 and T._table_loan_quiet()
    if (type(view) is not BasicRMSNorm or type(inputs) is not torch.Tensor
            or inputs.device.type != "cpu" or inputs.dtype != torch.float32 or not inputs.is_contiguous()):
        return False
    width = role[0].dimensions
    if 256 <= width <= 4096 and inputs.numel() == width:
        return T._table_loan_quiet()
    if width not in _MEASURED_RMS_WORKSPACE_WIDTHS or not T._table_loan_quiet():
        return False
    # Do not add a new small-input tensor operation before the observer gate.
    samples, partial = divmod(inputs.numel(), width)
    return not partial and (samples, width) in _MEASURED_RMS_WORKSPACE_GEOMETRIES


def _stock_gain_loan(source):
    return T._stock_workspace_loan(source, _GAIN_LOAN_METHODS)


def _prepay_gain_output(source, amount, purpose):
    if (type(source) is not BasicGainReadSource or source.step is not None
            or source.gradient is not None or source._lease is not None):
        return False
    _, samples, width, _shape = _READS[source][8]
    if type(source.view) is BasicPackedScalar and source.inputs is None and samples == 1 and 16 <= width <= 137:
        output_count = 1
    elif (type(source.view) is BasicRMSNorm and source.inputs is not None
            and source.inputs.is_contiguous() and ((samples == 1 and 256 <= width <= 4096)
                or (samples, width) in _MEASURED_RMS_WORKSPACE_GEOMETRIES)):
        output_count = samples * width
    else:
        return False
    return (_stock_gain_loan(source)
        and T._prepay_workspace_output(_GAIN_LOANS, source, amount, 4096 + output_count * 4, purpose))


__all__ = ["BasicRMSNorm", "BasicPackedScalar", "BasicGainReadSource", "require_basic_gain"]

from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
