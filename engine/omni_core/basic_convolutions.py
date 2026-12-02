"""Genuinely born Basic convolution views and one original two-owner read.

The exact weight BasicPackedOwner and optional actual embedding bias owner
remain authoritative. ABI6 reads flat128 weights directly; ABI4 reads bias in
at most128-cell tiles. No im2col, padded-input expansion, decoded learned
matrix, floating master, private store, Source proxy or whole-brain grant.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import ctypes
import math
from pathlib import Path
import threading
from typing import NamedTuple
import weakref

import torch

from . import basic_activity as _activity
from .basic_activity import activity_binding
from .basic_convolution_layout import (BasicConvolutionDeclaration, BasicConvolutionGeometry,
    validate_convolution_declaration, convolution_bias_declaration)
from .basic_convolution_kernel import (BASIC_CONVOLUTION_SCRATCH_BYTES,
    BASIC_CONVOLUTION_EXPORTS, basic_convolution_library_name, load_basic_convolution_kernel)
from .basic_convolution_kernel import (BASIC_CONVOLUTION_VISION_PROCESS, BASIC_CONVOLUTION_VISION_EXPORTS,
    basic_convolution_vision_paths, load_basic_convolution_vision_kernel)
from .basic_table_kernel import BASIC_TABLE_SCRATCH_BYTES, basic_table_library_name, load_basic_table_kernel
from .basic_native_kernel import require_basic_kernel_success
from .basic_kernel_bindings import capture_basic_kernel_bindings, require_basic_kernel_bindings
from .basic_packed_owner import (BasicPackedOwner, BasicOwnerCleanupPending, BasicSourceIntegrityError,
    _OWNERS, _BasicOutputStorage, _Fence, _safe_bytes, _tensor_binding)
from .basic_ternary_layout import BasicOwnerLayout, GroupBitSpan, group_bit_span
from . import basic_tables as T


_KEY = object()
_VIEWS, _DECLARATIONS, _READS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_KERNELS = weakref.WeakKeyDictionary()
_VISION_KERNELS = weakref.WeakKeyDictionary()
# Keep the separate, packaged candidate off the ordinary runtime path until
# all complete-operation fallback timing controls have qualified.
_VISION_AUTO_QUALIFIED = False
_CODE_ORIGINS, _CODE_ARTIFACTS, _CODE_LIBRARIES = (weakref.WeakKeyDictionary() for _ in range(3))
_CODE_BINDINGS, _SOURCE_CALLS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_CODE_CUSTODY = set()
_CLAIMS, _CLAIM_PHASES = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_SOURCE_CUSTODY = set()
_RETIRED_SOURCES = weakref.WeakSet()
_SEALS, _WORKSPACES, _GEOMETRY_BYTES, _RESULTS, _PIN_ORIGINS, _DENSE_READY = (weakref.WeakKeyDictionary() for _ in range(6))


class _ViewOrigin(NamedTuple):
    declaration: object
    owner: object
    bias: object
    bias_origin: object
    layout: object
    policy: object
    modules: object
    buffers: object
    parameters: object


def _declaration_stamp(value):
    name, layout, scale = validate_convolution_declaration(value)
    return (name, layout, scale, value.module_name, value.dimensions, value.transposed, value.in_channels,
        value.out_channels, value.kernel_size, value.stride, value.padding, value.dilation, value.groups,
        value.bias, value.output_padding, value.padding_mode)


def require_basic_convolution(view):
    original = _VIEWS.get(view)
    if original is None or type(view) not in BASIC_CONVOLUTION_TYPES:
        raise TypeError("Basic convolution needs its actual private constructor/role witness")
    d, owner, bias, bias_origin, layout, policy, modules, buffers, parameters = original
    expected = {"owner"} | ({"bias_values"} if d.bias else set())
    if (type(d) is not BasicConvolutionDeclaration or _declaration_stamp(d) != _DECLARATIONS.get(view)
            or (view.dimensions, view.transposed) != (d.dimensions, d.transposed)
            or view._modules is not modules or set(modules) != expected or modules.get("owner") is not owner
            or view._buffers is not buffers or buffers or view._parameters is not parameters or parameters
            or type(owner) is not BasicPackedOwner or owner not in _OWNERS or owner.layout is not layout
            or owner.layout != d.weight_layout or owner.layout.bias or owner.owner_id != d.owner_name or owner._policy is not policy
            or view.training or view._non_persistent_buffers_set
            or any(getattr(view, name, {}) for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))):
        raise BasicSourceIntegrityError("Basic original convolution geometry/owner/structure changed")
    if d.bias:
        if (modules.get("bias_values") is not bias or T.require_basic_table(bias, kind="embedding") is not bias_origin
                or bias_origin[0] != convolution_bias_declaration(d) or bias_origin[1] is owner
                or bias_origin[1].layout != BasicOwnerLayout(1, d.out_channels)
                or bias_origin[1]._policy is not policy or bias_origin[1]._kernel_directory != owner._kernel_directory):
            raise BasicSourceIntegrityError("Basic convolution lost its original separate actual bias table")
    elif bias is not None or bias_origin is not None:
        raise BasicSourceIntegrityError("Basic bias-free convolution acquired another learned owner")
    return original


def create_basic_convolution_view(domain, declaration, owner, bias):
    from .basic_native_factory import require_basic_convolution_birth
    require_basic_convolution_birth(domain, declaration, owner, bias)
    index = declaration.dimensions - 1 + (3 if declaration.transposed else 0)
    return BASIC_CONVOLUTION_TYPES[index](_KEY, declaration, owner, bias)


class _ConvolutionView(torch.nn.Module):
    dimensions, transposed = 0, False

    def __init__(self, key, declaration, owner, bias):
        if key is not _KEY:
            raise TypeError("Basic convolution views have no public/JSON arbitrary-owner issuer")
        name, expected, _scale = validate_convolution_declaration(declaration)
        if (type(owner) is not BasicPackedOwner or owner not in _OWNERS or owner.owner_id != name
                or owner.layout != expected or owner.layout.bias):
            raise ValueError("Basic convolution differs from its exact original flat matrix owner")
        bias_origin = None if bias is None else T.require_basic_table(bias, kind="embedding")
        if (declaration.bias != (bias is not None) or bias_origin is not None
                and bias_origin[0] != convolution_bias_declaration(declaration)):
            raise ValueError("Basic convolution has another original bias role/cardinality")
        super().__init__()
        self._modules["owner"] = owner
        if bias is not None:
            self._modules["bias_values"] = bias
        self.training = False
        _VIEWS[self] = _ViewOrigin(declaration, owner, bias, bias_origin, owner.layout, owner._policy,
            self._modules, self._buffers, self._parameters)
        _DECLARATIONS[self] = _declaration_stamp(declaration)
        require_basic_convolution(self)

    @property
    def convolution_owner(self): return require_basic_convolution(self).owner
    @property
    def in_channels(self): return require_basic_convolution(self).declaration.in_channels
    @property
    def out_channels(self): return require_basic_convolution(self).declaration.out_channels
    @property
    def groups(self): return require_basic_convolution(self).declaration.groups
    @property
    def kernel_size(self): return require_basic_convolution(self).declaration.kernel_size
    @property
    def stride(self): return require_basic_convolution(self).declaration.stride
    @property
    def padding(self): return require_basic_convolution(self).declaration.padding
    @property
    def dilation(self): return require_basic_convolution(self).declaration.dilation
    @property
    def output_padding(self): return require_basic_convolution(self).declaration.output_padding
    @property
    def padding_mode(self): return require_basic_convolution(self).declaration.padding_mode
    @property
    def has_bias(self): return require_basic_convolution(self).declaration.bias
    def train(self, mode=True):
        if mode is not False:
            raise RuntimeError("Basic convolution learning requires its actual original causal Step")
        return super().train(False)
    def _apply(self, _method): raise RuntimeError("Basic convolution movement needs its actual CPU pager/source")
    def __deepcopy__(self, _memo): raise RuntimeError("Basic convolution restore requires genuine MSS/deferred birth")
    def forward(self, inputs, output_size=None):
        if output_size is not None:
            raise ValueError("Basic explicit convolution output_size is unsupported")
        from .basic_learning import current_basic_learning_step
        step = current_basic_learning_step(self.convolution_owner)
        if step is not None:
            from .basic_convolution_learning import convolution_projection
            return convolution_projection(step, self, inputs)
        with BasicConvolutionReadSource.prepare(self, inputs) as source:
            return source.compute()


class BasicPackedConv1d(_ConvolutionView): dimensions = 1
class BasicPackedConv2d(_ConvolutionView): dimensions = 2
class BasicPackedConv3d(_ConvolutionView): dimensions = 3
class BasicPackedConvTranspose1d(_ConvolutionView): dimensions, transposed = 1, True
class BasicPackedConvTranspose2d(_ConvolutionView): dimensions, transposed = 2, True
class BasicPackedConvTranspose3d(_ConvolutionView): dimensions, transposed = 3, True
BASIC_CONVOLUTION_TYPES = (BasicPackedConv1d, BasicPackedConv2d, BasicPackedConv3d,
    BasicPackedConvTranspose1d, BasicPackedConvTranspose2d, BasicPackedConvTranspose3d)


def convolution_geometry(view, inputs, *, allow_grad=False):
    d = require_basic_convolution(view).declaration
    identity = activity_binding(inputs, allow_grad=allow_grad)
    if len(identity[3]) != d.dimensions + 2 or identity[3][1] != d.in_channels:
        raise ValueError("Basic convolution needs its original channel-first activity geometry")
    return BasicConvolutionGeometry(d, identity[3][0], identity[3][2:])


class _ConvolutionOutput(_BasicOutputStorage):
    def __init__(self, key, source):
        if key is not _KEY or source not in _READS:
            raise TypeError("Basic convolution output lacks its actual original Source")
        super().__init__(source.owner)
        self.policy, self.grant_field = source.policy, "lease"
        T._RAM_OWNERS.add(self)  # Admission custody only, never a table Source/role grant.
    def retry_cleanup(self):
        pending = T._RAM_PENDING.get(self)
        if pending is not None:
            source = self.owner._active_source
            if not self.owner._releasing_outputs or source is None or source._operation != "cleanup":
                raise RuntimeError("Basic convolution pending output retires only in actual owner cleanup")
            pending.close()
        return super().retry_cleanup()


def convolution_output_pending(value):
    return type(value) is _ConvolutionOutput and value in T._RAM_PENDING


def _vision_eligible(source):
    # Static geometry only; range proof below is tied to the actual Source.
    g, d = source.geometry, source.geometry.declaration
    return (source.step is None and source.gradient is None and g.batch == 1
        and d.dimensions == 2 and not d.transposed and d.kernel_size == (3, 3) and d.stride == (2, 2)
        and source.owner.layout.columns <= 512 and g.input_shape[0] >= 8 and g.input_shape[1] >= 8
        and g.input_elements >= 256)


_VISION_DIGEST = BasicPackedOwner._activity_digest
_VISION_DIGEST_CODE = _VISION_DIGEST.__code__
_VISION_LOGICAL_DIGEST = _activity.logical_digest
_VISION_LOGICAL_DIGEST_CODE = _VISION_LOGICAL_DIGEST.__code__
_VISION_BYTE_READER = _activity._logical_bytes
_VISION_BYTE_READER_CODE = _VISION_BYTE_READER.__code__


def _vision_observers_clear(source):
    # The combined digest can skip these Python entry points. Unknown or
    # observed routes keep the original call chain, including late changes.
    from .execution_instrumentation import python_callbacks_clear
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    return (getattr(source.owner._activity_digest, "__func__", None) is _VISION_DIGEST
        and _VISION_DIGEST.__code__ is _VISION_DIGEST_CODE
        and _activity.logical_digest is _VISION_LOGICAL_DIGEST
        and _VISION_LOGICAL_DIGEST.__code__ is _VISION_LOGICAL_DIGEST_CODE
        and _activity._logical_bytes is _VISION_BYTE_READER
        and _VISION_BYTE_READER.__code__ is _VISION_BYTE_READER_CODE
        and ordinary_native_observers_qualified()
        and python_callbacks_clear((_VISION_DIGEST_CODE, _VISION_LOGICAL_DIGEST_CODE, _VISION_BYTE_READER_CODE)))


class _KernelCustody:
    def __init__(self, key, owner, *, bias, vision=False, artifact=None):
        if (key is not _KEY or type(bias) is not bool or type(vision) is not bool
                or (vision and bias) or (artifact is not None) is not vision):
            raise TypeError("Basic convolution code mapping has no public issuer")
        self.owner, self.bias, self.policy, self.vision = owner, bias, owner._policy, vision
        self.lease, self.library, self.artifact, self.grant_field = None, None, artifact, "lease"
        _CODE_ORIGINS[self] = owner, bias, self.policy, vision
        if vision: _CODE_ARTIFACTS[self] = artifact
        _CODE_CUSTODY.add(self)  # Hold any unreturned/retiring mapping through exact owner cleanup.
        T._RAM_OWNERS.add(self)
    def require_artifact(self, registry):
        identity = T._KernelCustody._file_identity
        if (registry is not (_VISION_KERNELS if self.vision else _KERNELS)
                or _CODE_ORIGINS.get(self) != (self.owner, self.bias, self.policy, self.vision)
                or registry.get(self.owner) is not self or self.artifact is not _CODE_ARTIFACTS.get(self)
                or any(identity(path) != before for path, before in self.artifact)):
            raise BasicSourceIntegrityError("Basic convolution code/source/manifest changed across admission")
    def require(self, source):
        if type(source) is not BasicConvolutionReadSource or source not in _READS:
            raise TypeError("Basic convolution code requires its actual original typed Source")
        original = source._identity()
        expected = source.bias_owner if self.bias else source.owner
        registry = _VISION_KERNELS if self.vision else _KERNELS
        if (registry.get(self.owner) is not self or source not in _READS or self.owner is not expected
                or self.policy is not source.policy or self.owner not in original.owners
                or _CODE_ORIGINS.get(self) != (self.owner, self.bias, self.policy, self.vision)
                or (self.vision and not (BASIC_CONVOLUTION_VISION_PROCESS and _vision_eligible(source)))):
            raise RuntimeError("Basic convolution code mapping lost its actual owner/role/Source")
        directory = Path(__file__).with_name("native") if self.owner._kernel_directory is None else self.owner._kernel_directory
        identity = T._KernelCustody._file_identity
        if self.artifact is None:
            name = basic_table_library_name() if self.bias else basic_convolution_library_name()
            manifest = "basic-tables-manifest.json" if self.bias else "basic-convolution-manifest.json"
            cpp = "basic_tables.cpp" if self.bias else "basic_convolution.cpp"
            self.artifact = tuple((path, identity(path)) for path in (directory / name,
                directory / manifest, Path(__file__).with_name("kernels") / cpp))
            _CODE_ARTIFACTS[self] = self.artifact
        self.require_artifact(registry)
        if self.library is not None:
            if self.library is not _CODE_LIBRARIES.get(self):
                raise BasicSourceIntegrityError("Basic convolution original native code cache was replaced")
            require_basic_kernel_bindings(_CODE_BINDINGS.get(self), self.library)
            return self.library
        if self in _CODE_LIBRARIES:
            raise BasicSourceIntegrityError("Basic convolution original native mapping was discarded without retirement")
        if self.lease is None:
            before = self.artifact[0][1]
            amount = _safe_bytes(65536 + 2 * (0 if before is None else before[3]))
            purpose = ("Basic convolution optional verified vision ABI6 code mapping" if self.vision else
                "Basic convolution original verified " + ("bias ABI4" if self.bias else "ABI6") + " code mapping")
            try:
                T._reserve(self, amount, purpose)
            except BaseException as error:
                if not self.vision: raise
                from .offload import NeuralStateResourcePause
                attempt = T._RAM_PENDING.get(self)
                # An optional mapping can decline only when the canonical
                # attempt already proved it never acquired a lease. Unknown
                # returns and Stops retain their original exception/holder.
                if (type(error) is not NeuralStateResourcePause or type(attempt) is not T._RamAttempt
                        or attempt.receiver is not self or attempt.policy is not self.policy or attempt.error is not error
                        or attempt.amount != amount or attempt.purpose != purpose
                        or attempt.pending or attempt.raw is not None or self.lease is not None
                        or not T._known_table_ram_refusal(error, self.policy, amount, purpose)):
                    raise
                source.require(); self.require_artifact(registry)
                T._retire(self)
                return None
            source.require(); self.require_artifact(registry)
        loader = (load_basic_convolution_vision_kernel if self.vision else
            load_basic_table_kernel if self.bias else load_basic_convolution_kernel)
        library = loader(self.owner._kernel_directory)
        if library is None:
            raise RuntimeError("Basic convolution separate native artifact is absent; no decode/arithmetic fallback")
        exports = (BASIC_CONVOLUTION_VISION_EXPORTS if self.vision else
            ("omni_basic_radix3_gather_f32",) if self.bias else BASIC_CONVOLUTION_EXPORTS)
        bindings = capture_basic_kernel_bindings(library, exports)
        source.require(); self.require_artifact(registry)
        if self.library is not None:
            raise BasicSourceIntegrityError("Basic convolution code callback replaced its unpublished mapping")
        self.library = library; _CODE_LIBRARIES[self] = library; _CODE_BINDINGS[self] = bindings
        return library


def _forget_convolution_holder(holders, owner, holder):
    if holders.get(owner) is not holder:
        raise BasicSourceIntegrityError("Basic convolution cannot retire another code holder")
    holder.library = None
    for registry in (_CODE_ORIGINS, _CODE_ARTIFACTS, _CODE_LIBRARIES, _CODE_BINDINGS): registry.pop(holder, None)
    _CODE_CUSTODY.discard(holder)
    # Final store: an interruption before this point remains retryable by
    # the closing owner, even if some metadata has already been retired.
    holders.pop(owner, None)


def close_convolution_kernel(owner):
    for holders in (_KERNELS, _VISION_KERNELS):
        holder = holders.get(owner)
        if holder is None:
            continue
        if (not owner._closing_call or owner._phase != "closing" or owner._active_source is not None
                or threading.get_ident() != owner._closing_thread):
            raise RuntimeError("Basic convolution mapping retires only in its original actual owner close")
        T._retire(holder)
        _forget_convolution_holder(holders, owner, holder)


class _ReadOrigin(NamedTuple):
    view: object
    origin: object
    owner: object
    bias_owner: object
    policy: object
    inputs: object
    gradient: object
    step: object
    binding: object
    geometry: object
    input_binding: object
    gradient_binding: object
    owners: object
    geometry_frame: object


def _geometry_frame(value):
    return (value.declaration, value.batch, value.input_shape, value.output_shape,
        value.input_elements, value.output_elements, value.words())


class _OwnerClaim(NamedTuple):
    owner: object
    lock: object
    name: str
    phase: str
    source: object


class BasicConvolutionReadSource:
    def __init__(self, key, view, inputs, gradient, step, binding, geometry):
        if key is not _KEY:
            raise TypeError("Basic convolution Source has no generic callable/serialized issuer")
        self.view, self.origin = view, require_basic_convolution(view)
        self.owner, self.policy = self.origin.owner, self.origin.policy
        self.bias_owner = None if self.origin.bias_origin is None else self.origin.bias_origin[1]
        self.inputs, self.gradient, self.step, self.binding, self.geometry = inputs, gradient, step, binding, geometry
        self._thread, self._operation = threading.get_ident(), "convolution-read"
        self._pins, self._fence, self._extra_fence, self._output_fence = {}, None, None, None
        self._lease, self.grant_field = None, "_lease"
        self._scratch, self._tile, self._geometry_tensor = None, None, None
        self._bias_scratch, self._bias_index, self._dense, self._dense_gradient = None, None, None, None
        self._metadata, self._baseline, self._workspace = None, None, None
        self._closed, self._busy, self._closing, self._callbacks_closed = False, False, False, False
        self._integrity, self._computed = None, False
        self._input_binding = activity_binding(inputs, allow_grad=step is not None)
        self._gradient_binding = None if gradient is None else activity_binding(gradient)
        owners = (self.owner,) if self.bias_owner is None else (self.owner, self.bias_owner)
        _READS[self] = _ReadOrigin(view, self.origin, self.owner, self.bias_owner, self.policy, inputs, gradient,
            step, binding, geometry, self._input_binding, self._gradient_binding, owners, _geometry_frame(geometry))
        T._RAM_OWNERS.add(self)

    @classmethod
    def prepare(cls, view, inputs, gradient=None, *, step=None, binding=None):
        origin = require_basic_convolution(view)
        from .basic_host_phase import basic_host_projection_entry
        basic_host_projection_entry(origin.owner)
        from .basic_connected_activity import basic_connected_activity_projection_entry
        basic_connected_activity_projection_entry(origin.owner)
        from .basic_preview import basic_preview_projection_entry
        basic_preview_projection_entry(origin.owner)
        geometry = convolution_geometry(view, inputs, allow_grad=step is not None)
        owners = (origin.owner,) if origin.bias_origin is None else (origin.owner, origin.bias_origin[1])
        if gradient is not None:
            identity = activity_binding(gradient)
            if identity[3] != (geometry.batch, geometry.declaration.out_channels, *geometry.output_shape):
                raise ValueError("Basic convolution downstream changed its original exact channel-first axes")
        if step is None:
            if binding is not None or gradient is not None or torch.is_grad_enabled() or any(owner.training for owner in owners):
                raise RuntimeError("Basic convolution inference requires actual eval/no_grad; no silent gradient loss")
            from .basic_native_factory import _OWNER_DOMAINS, require_basic_domain
            domain = require_basic_domain(_OWNER_DOMAINS.get(origin.owner))
            domain.require_ready()
            if any(_OWNER_DOMAINS.get(owner) is not domain for owner in owners):
                raise RuntimeError("Basic convolution cannot join another actual bias domain")
        elif binding is None and gradient is None and not torch.is_grad_enabled():
            for owner in owners:step.require_compute_entry(owner)
        else:
            from .basic_convolution_learning import require_convolution_binding
            require_convolution_binding(binding, view).require_read(gradient is not None)
            if binding.step is not step:
                raise RuntimeError("Basic convolution read borrowed another actual original Step")
        source = cls(_KEY, view, inputs, gradient, step, binding, geometry)
        if step is not None and binding is None:
            from .basic_learning import issue_basic_operational_read
            issue_basic_operational_read(step,source,origin.owner)
        try:
            # Custody and the immutable original field record exist BEFORE
            # the first mirror store. Python stores are NOT an atomic pair.
            _SOURCE_CUSTODY.add(source)
            with ExitStack() as locks:
                for owner in sorted(owners, key=lambda item: item.owner_id):
                    if not owner._claim_lock.acquire(blocking=False):
                        raise RuntimeError("Basic convolution actual owner has another claim")
                    locks.callback(owner._claim_lock.release)
                for owner in owners:
                    if (owner._closed or owner._closing_call or owner._active_source is not None or owner._active_update is not None
                            or owner._phase != ("idle" if step is None else "basic-learning")
                            or owner._policy is not source.policy or owner._pager is not origin.owner._pager
                            or step is not None and owner.__dict__.get("_basic_learning_step") is not step):
                        raise RuntimeError("Basic convolution cannot replace an active/foreign actual owner")
                _CLAIMS[source] = tuple(_OwnerClaim(owner, owner._claim_lock, owner.owner_id, owner._phase, owner._active_source)
                    for owner in owners)
                _CLAIM_PHASES[source] = "claiming"
                for owner in owners:
                    owner._active_source = source
                    owner._phase = "read-preparation"
                _CLAIM_PHASES[source] = "active"
            source._busy = True
            with source._barrier(): source._prepare()
            source._busy = False
            return source
        except BaseException as error:
            source._busy = False
            error.retirement_owner = source
            try: source.close()
            except BaseException as cleanup:
                cleanup.operation_error, cleanup.retirement_owner = error, source
                raise cleanup from error
            raise

    def _identity(self, *, cleanup=False):
        original = _READS.get(self)
        current = (self.view, self.origin, self.owner, self.bias_owner, self.policy, self.inputs,
            self.gradient, self.step, self.binding, self.geometry, self._input_binding, self._gradient_binding)
        if original is None or (not cleanup and self._closed) or threading.get_ident() != self._thread:
            raise RuntimeError("Basic convolution Source lost its exact original owners/thread/operands")
        # Original operands stay in the immutable read origin through final
        # retirement, even after one current operand mirror has been cleared.
        indices = (0, 1, 2, 3, 4, 7, 8, 9, 10, 11) if cleanup else range(12)
        if any(current[index] is not original[index] for index in indices):
            raise RuntimeError("Basic convolution Source changed its original cleanup/control anchors")
        if not cleanup and (_CLAIM_PHASES.get(self) not in ("active", "retiring")
                or any(owner._closed or owner._active_source is not self
                    or owner._phase not in ("read-preparation", "read", "read-closing") for owner in original.owners)):
            raise RuntimeError("Basic convolution has no complete original owner claim")
        if not cleanup and require_basic_convolution(self.view) is not self.origin:
            raise BasicSourceIntegrityError("Basic convolution changed its original role/geometry")
        if not cleanup and _geometry_frame(self.geometry) != original.geometry_frame:
            raise BasicSourceIntegrityError("Basic convolution original activity geometry was rebound")
        return original

    @contextmanager
    def _barrier(self):
        original = self._identity(cleanup=True)
        if self.step is None:
            yield
            return
        from .basic_learning import require_basic_learning_step
        for owner in original.owners:
            require_basic_learning_step(self.step, owner)
        before = self.step._admitting
        if before:
            raise RuntimeError("Basic convolution callback cannot borrow original Step authority")
        self.step._admitting = True
        try: yield
        finally: self.step._admitting = before

    def _prepare(self):
        from .acceleration import acceleration_enabled
        original = self._identity()
        for owner in original.owners:
            self._pins[owner] = owner._pager.pin_cpu_source(owner, expected_name=owner.owner_id, expected_policy=self.policy)
        _PIN_ORIGINS[self] = self._pins, tuple(self._pins.items())
        canonical = tuple(value for owner in original.owners for _name, value in owner._canonical())
        activities = (self.inputs,) if self.gradient is None else (self.inputs, self.gradient)
        if {value.untyped_storage()._cdata for value in canonical} & {value.untyped_storage()._cdata for value in activities}:
            raise BasicSourceIntegrityError("Basic convolution activity aliases actual canonical learned storage")
        self._metadata = tuple(owner._metadata() for owner in original.owners)
        self._fence = _Fence(canonical + activities); self._fence.enter()
        if (acceleration_enabled() and _VISION_AUTO_QUALIFIED and BASIC_CONVOLUTION_VISION_PROCESS
                and _vision_eligible(self) and _vision_observers_clear(self)):
            weights = tuple(owner._digests() for owner in original.owners)
            input_digest, bounded = self.owner._vision_activity_digest(self.inputs)
            self._baseline = weights, input_digest, None
        else:
            self._baseline = (tuple(owner._digests() for owner in original.owners),
                self.owner._activity_digest(self.inputs), None if self.gradient is None else self.owner._activity_digest(self.gradient))
            bounded = False
        # The hint authorizes no native access. require() proves these same
        # logical bytes and any admitted dense copy again before dispatch.
        _SEALS[self] = (self._metadata, self._baseline, True) if bounded else (self._metadata, self._baseline)
        if self._baseline[0] != tuple(owner._canonical_digest for owner in original.owners):
            raise BasicSourceIntegrityError("Basic convolution raw owner bytes drifted before admission")
        bias_workspace = self.bias_owner is not None and self.gradient is None
        amount = _safe_bytes(16384 + BASIC_CONVOLUTION_SCRATCH_BYTES + 128 * 4 + 25 * 8
            + (BASIC_TABLE_SCRATCH_BYTES + 8 if bias_workspace else 0)
            + sum(value.untyped_storage().nbytes() + value.ndim * 256
                + (0 if value.is_contiguous() else value.numel() * 4) for value in activities))
        T._reserve(self, amount, "Basic convolution original activity and bounded direct native workspace")
        self.require()
        for field, value in (("_dense", self.inputs), ("_dense_gradient", self.gradient)):
            if value is not None and not value.is_contiguous():
                dense = torch.empty(tuple(value.shape), dtype=torch.float32)
                setattr(self, field, dense); self.require()
                before = _tensor_binding(dense); dense.copy_(value)
                if (_tensor_binding(dense) != before[:-1] + (before[-1] + 1,)
                        or self.owner._activity_digest(dense) != self.owner._activity_digest(value)):
                    raise BasicSourceIntegrityError("Basic convolution admitted activity copy changed original logical bytes")
                _DENSE_READY[self] = _DENSE_READY.get(self, ()) + ((field, dense, self.owner._activity_digest(value)),)
        self._scratch = torch.empty((BASIC_CONVOLUTION_SCRATCH_BYTES // 8,), dtype=torch.int64)
        self._tile = torch.empty((128,), dtype=torch.float32)
        self._geometry_tensor = torch.empty((25,), dtype=torch.int64)
        for index, value in enumerate(self.geometry.words()):
            self._geometry_tensor[index] = value
        if bias_workspace:
            self._bias_scratch = torch.empty((BASIC_TABLE_SCRATCH_BYTES // 8,), dtype=torch.int64)
            self._bias_index = torch.zeros((1,), dtype=torch.int64)
        derived = tuple(value for value in (self._dense, self._dense_gradient, self._geometry_tensor, self._bias_index, self._tile)
            if value is not None)
        self._extra_fence = _Fence(derived); self._extra_fence.enter()
        _GEOMETRY_BYTES[self] = (self._geometry_tensor, self.owner._digest(self._geometry_tensor),
            self._bias_index, None if self._bias_index is None else self.owner._digest(self._bias_index))
        self._workspace = tuple(None if value is None else _tensor_binding(value) for value in self._work())
        _WORKSPACES[self] = self._workspace
        self.require()
        for owner in original.owners: owner._phase = "read"

    def _work(self):
        return (self._scratch, self._tile, self._geometry_tensor, self._bias_scratch, self._bias_index, self._dense, self._dense_gradient)

    def require(self, *, verify_bytes=True):
        from .basic_learning import require_basic_operational_read
        require_basic_operational_read(self)
        original = self._identity()
        if len(self._pins) != len(original.owners) or self._baseline is None:
            raise RuntimeError("Basic convolution original Source is not completely prepared")
        pins = _PIN_ORIGINS.get(self)
        if pins is None or self._pins is not pins[0] or tuple(self._pins.items()) != pins[1]:
            raise BasicSourceIntegrityError("Basic convolution lost its exact original residency receipts")
        for owner in original.owners: self._pins[owner].require()
        seal = _SEALS.get(self)
        if (seal is None or self._metadata is not seal[0] or self._baseline is not seal[1]
                or tuple(owner._metadata() for owner in original.owners) != self._metadata
                or activity_binding(self.inputs, allow_grad=self.step is not None) != original.input_binding
                or (None if self.gradient is None else activity_binding(self.gradient)) != original.gradient_binding):
            raise BasicSourceIntegrityError("Basic convolution original owner/activity metadata changed")
        if not self._closing and self._workspace is not None:
            if (self._workspace is not _WORKSPACES.get(self)
                    or tuple(None if value is None else _tensor_binding(value) for value in self._work()) != self._workspace):
                raise BasicSourceIntegrityError("Basic convolution original bounded workspace changed")
        if verify_bytes:
            if (tuple(owner._digests() for owner in original.owners), self.owner._activity_digest(self.inputs),
                    None if self.gradient is None else self.owner._activity_digest(self.gradient)) != self._baseline:
                raise BasicSourceIntegrityError("Basic convolution original learned/activity bytes changed")
            if not self._closing:
                for field, dense, expected in _DENSE_READY.get(self, ()):
                    if getattr(self, field) is not dense or self.owner._activity_digest(dense) != expected:
                        raise BasicSourceIntegrityError("Basic convolution original admitted activity copy changed")
                geometry = _GEOMETRY_BYTES.get(self)
                if geometry is not None and (self._geometry_tensor is not geometry[0] or self._bias_index is not geometry[2]
                        or self.owner._digest(geometry[0]) != geometry[1]
                        or geometry[2] is not None and self.owner._digest(geometry[2]) != geometry[3]):
                    raise BasicSourceIntegrityError("Basic convolution original geometry/index bytes changed")
            returned = _RESULTS.get(self)
            if returned is not None and (_tensor_binding(returned[0]) != returned[1]
                    or self.owner._activity_digest(returned[0]) != returned[2]):
                raise BasicSourceIntegrityError("Basic convolution output changed before original Source retirement")
        for holder, bindings in _SOURCE_CALLS.get(self, ()):
            holders = _VISION_KERNELS if holder.vision else _KERNELS
            if (holders.get(holder.owner) is not holder or _CODE_BINDINGS.get(holder) is not bindings
                    or (holder.vision and _CODE_ORIGINS.get(holder) != (holder.owner, False, self.policy, True))):
                raise BasicSourceIntegrityError("Basic convolution original code-call custody changed")
            require_basic_kernel_bindings(bindings, holder.library)
        return self

    def _code(self, *, bias=False, vision=False):
        owner = self.bias_owner if bias else self.owner
        holders = _VISION_KERNELS if vision else _KERNELS
        holder = holders.get(owner)
        if holder is None:
            if vision:
                if not (BASIC_CONVOLUTION_VISION_PROCESS and _vision_eligible(self)):
                    raise BasicSourceIntegrityError("Basic vision code selected outside its actual original read scope")
                paths = basic_convolution_vision_paths(owner._kernel_directory)
                identity = T._KernelCustody._file_identity
                binary, manifest = identity(paths[0]), identity(paths[1])
                if binary is None and manifest is None:
                    return None
                if binary is None or manifest is None:
                    raise BasicSourceIntegrityError("Basic vision convolution is only partially installed")
                artifact = ((paths[0], binary), (paths[1], manifest)) + tuple(
                    (path, identity(path)) for path in paths[2:])
                holder = _KernelCustody(_KEY, owner, bias=False, vision=True, artifact=artifact)
            else:
                holder = _KernelCustody(_KEY, owner, bias=bias)
            holders[owner] = holder
        if holder.bias is not bias or holder.vision is not vision:
            raise BasicSourceIntegrityError("Basic convolution canonical owner acquired another code role")
        library = holder.require(self)
        if library is None:
            if (not vision or holder in T._RAM_PENDING or holder.lease is not None
                    or holder.library is not None
                    or holder in _CODE_LIBRARIES or holder in _CODE_BINDINGS):
                raise BasicSourceIntegrityError("Basic vision convolution has no settled optional mapping decline")
            # Keep its original artifact witness, but no budget or mapped
            # code. A later eligible read can retry without a new issuer.
            return None
        bindings = _CODE_BINDINGS.get(holder)
        require_basic_kernel_bindings(bindings, library)
        current = _SOURCE_CALLS.get(self, ())
        if any(actual is holder and original is not bindings for actual, original in current):
            raise BasicSourceIntegrityError("Basic convolution Source changed its original native call binding")
        if not any(actual is holder for actual, _original in current):
            _SOURCE_CALLS[self] = current + ((holder, bindings),)
        return library

    def _functions(self, *, bias=False, vision=False):
        expected = self.bias_owner if bias else self.owner
        holders = _VISION_KERNELS if vision else _KERNELS
        for holder, bindings in _SOURCE_CALLS.get(self, ()):
            if holder.owner is expected and holder.vision is vision:
                if holders.get(expected) is not holder or _CODE_BINDINGS.get(holder) is not bindings:
                    raise BasicSourceIntegrityError("Basic convolution lost its original native call custody")
                if vision: holder.require_artifact(holders)
                return require_basic_kernel_bindings(bindings, holder.library)
        raise RuntimeError("Basic convolution Source has no original verified call binding")

    def compute(self):
        from .acceleration import acceleration_enabled
        self.require()
        if self._busy or self._computed or self._closing or self.owner._phase != "read" or torch.is_grad_enabled():
            raise RuntimeError("Basic convolution native read has no exclusive original no_grad phase")
        with self._barrier():
            self._busy = True; promise = None
            try:
                accelerated = acceleration_enabled()
                vision = (accelerated and _VISION_AUTO_QUALIFIED and BASIC_CONVOLUTION_VISION_PROCESS
                    and _SEALS[self][-1] is True and _vision_eligible(self) and _vision_observers_clear(self)
                    and self._code(vision=True) is not None)
                if not vision: self._code()
                # Admit/map both participating artifacts before writing even an unpublished output.
                bias_present = self.bias_owner is not None and self.gradient is None
                if bias_present: self._code(bias=True)
                shape = tuple(self.inputs.shape) if self.gradient is not None else (
                    self.geometry.batch, self.geometry.declaration.out_channels, *self.geometry.output_shape)
                count = self.geometry.input_elements if self.gradient is not None else self.geometry.output_elements
                promise = _ConvolutionOutput(_KEY, self)
                T._reserve(promise, _safe_bytes(4096 + count * 4), "Basic convolution output native storage custody")
                self.require()
                output = torch.empty(shape, dtype=torch.float32); promise.bind(output); self.require()
                actual = (self.gradient if self._dense_gradient is None else self._dense_gradient) if self.gradient is not None else (
                    self.inputs if self._dense is None else self._dense)
                functions = self._functions(vision=True) if vision else self._functions()
                function = functions[1 if self.gradient is not None else (0 if accelerated else 3)]
                require_basic_kernel_success(function(self._geometry_tensor.data_ptr(), 25, actual.data_ptr(), actual.numel(),
                    self.owner._basic_codes.data_ptr(), self.owner.layout.weights.code_bytes,
                    self.owner._basic_scales_le.data_ptr(), self.owner.layout.weights.scale_bytes,
                    output.data_ptr(), count, self._scratch.data_ptr(), BASIC_CONVOLUTION_SCRATCH_BYTES))
                if bias_present:
                    gather = self._functions(bias=True)[0]
                    width = self.geometry.declaration.out_channels
                    flat_output = output.view(self.geometry.batch, width, math.prod(self.geometry.output_shape))
                    owner = self.bias_owner
                    for first in range(0, width, 128):
                        take = min(128, width - first)
                        require_basic_kernel_success(gather(
                            owner._basic_codes.data_ptr(), owner.layout.weights.code_bytes,
                            owner._basic_scales_le.data_ptr(), owner.layout.weights.scale_bytes,
                            1, width, self._bias_index.data_ptr(), 1, 8, 0, -1, first, take,
                            self._tile.data_ptr(), take, self._bias_scratch.data_ptr(), BASIC_TABLE_SCRATCH_BYTES))
                        # Only a bounded decoded bias tile, broadcast into the
                        # already-admitted output. No full learned bias row.
                        flat_output[:, first:first + take].add_(self._tile[:take].view(1, take, 1))
                self._computed = True
                _RESULTS[self] = output, _tensor_binding(output), self.owner._activity_digest(output)
                # Close retires workspace first. Nest its guard above the
                # output guard so clearing that workspace pops the right mode
                # while original inputs and the completed output stay fenced.
                if self._extra_fence is not None: self._extra_fence.close()
                self._output_fence = _Fence((output,)); self._output_fence.enter()
                if self._extra_fence is not None: self._extra_fence.enter()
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
        from .acceleration import acceleration_enabled
        from .basic_convolution_learning import require_convolution_binding
        require_convolution_binding(self.binding, self.view).require_read(True)
        self.require(verify_bytes=False)
        if (self.gradient is None or not self._computed or self._busy or self._closing
                or type(span) is not GroupBitSpan or span != group_bit_span(self.owner.layout.weights, span.group)):
            raise RuntimeError("Basic convolution derivative lacks its actual completed original dx/group")
        inputs = self.inputs if self._dense is None else self._dense
        gradient = self.gradient if self._dense_gradient is None else self._dense_gradient
        with self._barrier():
            self._busy = True
            try:
                require_basic_kernel_success(self._functions()[2 if acceleration_enabled() else 4](
                    self._geometry_tensor.data_ptr(), 25, inputs.data_ptr(), inputs.numel(), gradient.data_ptr(), gradient.numel(),
                    span.group, self._tile.data_ptr(), span.trits))
                return self._tile[:span.trits]
            finally: self._busy = False

    def bias_gradient_group(self, span):
        from .basic_convolution_learning import require_convolution_binding
        require_convolution_binding(self.binding, self.view).require_read(True)
        self.require(verify_bytes=False)
        if (self.bias_owner is None or self.gradient is None or not self._computed or self._busy or self._closing
                or type(span) is not GroupBitSpan or span != group_bit_span(self.bias_owner.layout.weights, span.group)):
            raise RuntimeError("Basic convolution bias derivative has no exact original table group/dx")
        gradient = self.gradient if self._dense_gradient is None else self._dense_gradient
        flat_gradient = gradient.view(self.geometry.batch, self.geometry.declaration.out_channels, math.prod(self.geometry.output_shape))
        with self._barrier():
            self._busy = True
            try:
                for offset in range(span.trits):
                    channel, total = span.logical_start + offset, 0.
                    for batch in range(self.geometry.batch):
                        for position in range(flat_gradient.shape[2]):
                            total += float(flat_gradient[batch, channel, position])
                    if not math.isfinite(total) or abs(total) > 3.4028234663852886e38:
                        raise ValueError("Basic original convolution bias derivative is not finite F32")
                    # Write ONLY the prepaid scratch tile; never canonical
                    # learned storage or an unadmitted full bias gradient.
                    ctypes.c_float.from_address(self._tile.data_ptr() + offset * 4).value = total
                return self._tile[:span.trits]
            finally: self._busy = False

    def _retire_mirrors(self):
        claims = _CLAIMS.get(self)
        if claims is None:
            # Failure before the first mirror store owns no participant.
            if any(owner._active_source is self for owner in _READS[self].owners):
                raise RuntimeError("Basic convolution has a mirror without its original claim record")
            return
        with ExitStack() as locks:
            for claim in sorted(claims, key=lambda value: value.name):
                if claim.owner._claim_lock is not claim.lock or not claim.lock.acquire(blocking=False):
                    raise RuntimeError("Basic convolution retirement lost its original participant lock")
                locks.callback(claim.lock.release)
            for claim in claims:
                owner = claim.owner
                if owner._active_source is self:
                    if owner._phase not in (claim.phase, "read-preparation", "read", "read-closing"):
                        raise RuntimeError("Basic convolution refuses another participant retirement phase")
                    # Restore phase FIRST while our source still excludes any
                    # foreign claim. Clearing active_source is the LAST single
                    # publication store, so every interrupted prefix retries.
                    owner._phase = claim.phase
                    owner._active_source = claim.source
                # Untouched / already-retired / foreign claims are never
                # rewritten or closed by this Source's cleanup continuation.

    def _finish_close_records(self):
        if self not in _RETIRED_SOURCES:
            raise RuntimeError("Basic convolution metadata cannot retire before its actual resource/mirror fate")
        for registry in (_READS, _SOURCE_CALLS, _SEALS, _WORKSPACES, _GEOMETRY_BYTES, _RESULTS,
                _PIN_ORIGINS, _DENSE_READY, _CLAIMS, _CLAIM_PHASES):
            registry.pop(self, None)
        _SOURCE_CUSTODY.discard(self)

    def close(self):
        if self in _RETIRED_SOURCES:
            self._closed = True
            from .basic_learning import retire_basic_operational_read
            retire_basic_operational_read(self)
            self._finish_close_records()
            return
        original = self._identity(cleanup=True)
        if self._busy or self._closing:
            raise RuntimeError("Basic convolution callback cannot retire its in-flight actual Source")
        with self._barrier():
            try:
                self._closing = True; _CLAIM_PHASES[self] = "retiring"
                for owner in original.owners:
                    if owner._active_source is self: owner._phase = "read-closing"
                if not self._callbacks_closed and self._baseline is not None:
                    try: self.require()
                    except BaseException as error: self._integrity = error
                if self._extra_fence is not None: self._extra_fence.close(); self._extra_fence = None
                # Protected ready-copy/geometry witnesses also own Tensor
                # references. Drop those DERIVED references before the RAM
                # release callback; original operands/output remain fenced.
                _DENSE_READY.pop(self, None); _GEOMETRY_BYTES.pop(self, None)
                self._scratch, self._tile, self._geometry_tensor = None, None, None
                self._bias_scratch, self._bias_index, self._dense, self._dense_gradient = None, None, None, None
                T._retire(self)
                if not self._callbacks_closed and self._baseline is not None:
                    try: self.require()
                    except BaseException as error:
                        if self._integrity is None: self._integrity = error
                self._callbacks_closed = True
                for owner, pin in tuple(self._pins.items()):
                    pin.close(); self._pins.pop(owner)
                if self._output_fence is not None: self._output_fence.close(); self._output_fence = None
                if self._fence is not None: self._fence.close(); self._fence = None
                self._retire_mirrors()
                self.inputs, self.gradient = None, None
                _RETIRED_SOURCES.add(self)
                self._closed = True
                self._finish_close_records()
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


__all__ = ["BASIC_CONVOLUTION_TYPES", "BasicPackedConv1d", "BasicPackedConv2d", "BasicPackedConv3d",
    "BasicPackedConvTranspose1d", "BasicPackedConvTranspose2d", "BasicPackedConvTranspose3d",
    "BasicConvolutionReadSource", "require_basic_convolution"]

from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
