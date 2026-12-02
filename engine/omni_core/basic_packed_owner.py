"""Read-only CPU custody for Basic's canonical radix3/g128/F16 streams.

This is an explicitly supplied packed owner, not a brain constructor, random
initializer, training adapter or saved-architecture selector. Its only learned
buffers are U8 codes and U8 little-endian half-scale bytes. Groups cross rows.
There is no resident decoded/2-bit weight copy or per-connection strength.

The existing NativeCorePager owns residency and the existing bounded tensor /
MutableStateStore path owns checkpoint files. A private read source adds raw
integrity, not another store. A conservative pending RAM promise covers the
whole compressed mapping while this small untiled CPU implementation exists;
this is deliberately NOT a large-model fit or hard allocator-isolation claim.
All original operands must remain stable on other threads/foreign native code
as well: the dispatch fence guards synchronous Torch callbacks, not arbitrary
external C writes followed by restoration between integrity checks.
"""
from __future__ import annotations

from contextvars import ContextVar
import ctypes
import hashlib
import math
import os
from pathlib import Path
import stat
import struct
import threading
import weakref

import torch

from .basic_best_work_reads import host_read
from .basic_native_kernel import (BASIC_SCRATCH_BYTES, basic_library_name,
    BASIC_EXPORTS, load_basic_native_kernel, require_basic_kernel_success)
from .basic_kernel_bindings import capture_basic_kernel_bindings, require_basic_kernel_bindings
from .basic_ternary_codec import _group_rank, _valid_scale_bits, validate_plain_streams
from .basic_ternary_layout import BasicOwnerLayout, MAX_SAFE_INTEGER, group_bit_span
from .chat_finalization import _ReadOnlyOriginals
from .bounded_tensor_io import BoundedTensorFile, TensorSpec, load_module_bounded
from .native_core_paging import (NativeCorePager, NativePackedModuleMixin, _NativeCpuSourcePin,
    current_native_core_pager)
from .offload import ResourcePolicy


READ_WINDOW_BYTES = 65536
OWNER_CONTROL_BYTES = 65536
READ_CONTROL_BYTES = 4096
OUTPUT_CONTROL_BYTES = 4096
_SOURCE_KEY = object()
_SOURCES = weakref.WeakSet()
_OWNERS = weakref.WeakSet()
_WINDOWS = weakref.WeakKeyDictionary()
_READ_GEOMETRIES = weakref.WeakKeyDictionary()
_READ_PROJECTION_TARGETS = weakref.WeakKeyDictionary()
_DENSE_ACTIVITY = weakref.WeakKeyDictionary()
_OUTPUT_CUSTODY = set()
_LOAD_KEY = object()
_LOADS = weakref.WeakSet()
_MATRIX_KERNEL_ORIGINS = weakref.WeakKeyDictionary()  # Values contain library/binding, NEVER the owner key.
_SINGLE_MATRIX = ContextVar("omni_basic_single_matrix_workspace", default=None)
_MATRIX_LOANS = weakref.WeakKeyDictionary()
_MATRIX_WORKSPACE_ATTEMPTS = weakref.WeakSet()
# Timed complete single-token CPU owner shapes (rows, columns). A faster
# allocator is not enough to guess at the crossover for a large projection.
_MATRIX_WORKSPACE_GEOMETRIES = frozenset({
    (64, 64), (192, 64), (384, 64), (64, 192),
    (128, 128), (384, 128), (768, 128), (128, 384),
    (192, 192), (576, 192), (1152, 192), (192, 576),
    (256, 256), (768, 256), (1536, 256), (256, 768),
    (320, 320), (960, 320), (1920, 320), (320, 960),
    (2304, 384), (384, 1152), (512, 1536),
    (1152, 384), (512, 512), (1536, 512),
    (672, 672), (2016, 672), (672, 2016), (4032, 672),
    (261, 320), (261, 384), (261, 512),
    (2304, 768), (768, 768),
    (1024, 1024), (3072, 1024), (1024, 3072),
})
_MATRIX_BIAS_WORKSPACE_GEOMETRIES = frozenset({
    (128, 128), (256, 256), (768, 384), (384, 768), (1024, 512), (512, 1024),
    (1344, 672), (672, 1344), (2048, 1024), (1024, 2048),
})
# Complete owned QKV+RoPE, attention and SwiGLU timings for short
# (1, tokens, width) causal windows. Keep batch ABI3 and distinct result loans.
_MATRIX_PREFILL_WORKSPACE_GEOMETRIES = frozenset(
    (tokens, 3 * width, width) for tokens in (2, 4) for width in (64, 192, 256, 384, 512, 672)) | frozenset(
    (tokens, rows, columns) for tokens in (2, 4) for width in (64, 128, 192, 256, 320, 384, 512, 672, 768, 1024)
    for rows, columns in ((6 * width, width), (width, 3 * width))) | frozenset(
    (tokens, width, width) for tokens, widths in ((2, (64, 256, 384, 512, 1024)),
        (4, (64, 192, 256, 320, 384, 672, 768))) for width in widths)
_MATRIX_PREFILL_WORKSPACE_LAYOUTS = frozenset((rows, columns) for _, rows, columns in _MATRIX_PREFILL_WORKSPACE_GEOMETRIES)
# Complete warm forwards on the resident Basic decoder vocabulary owner.
# These use the original ABI3 projection and emit every row in order.
_MATRIX_VOCABULARY_WORKSPACE_GEOMETRIES = frozenset(
    (tokens, width) for tokens, widths in ((1, (128, 192, 448, 576)),
        (2, (128, 192, 256, 384, 512)), (4, (128, 192, 256, 384, 512))) for width in widths)
_MATRIX_VOCABULARY_WORKSPACE_LAYOUTS = frozenset(width for _, width in _MATRIX_VOCABULARY_WORKSPACE_GEOMETRIES)
_OPERATIONAL_OUTPUTS=weakref.WeakSet()


class BasicSourceIntegrityError(RuntimeError):
    """An original owner/activity changed; no result is qualified."""


class BasicOwnerCleanupPending(RuntimeError):
    def __init__(self, owner, error):
        self.retirement_owner, self.operation_error = owner, error
        super().__init__("Basic owner retains exact resources for cleanup retry")


class _Fence:
    """An exact idempotent owner around the existing generic dispatch mode."""
    def __init__(self, values):
        self.mode, self.active = _ReadOnlyOriginals(values), False

    def enter(self):
        self.mode.__enter__()
        self.active = True

    def close(self):
        if self.active:
            self.mode.__exit__(None, None, None)
            self.active = False


def _safe_bytes(value):
    if type(value) is not int or not 0 <= value <= MAX_SAFE_INTEGER:
        raise ValueError("Basic allocation exceeds exact safe byte arithmetic")
    return value


def _output_pending(value):
    """Closed actual output-admission owners; never a duck status flag."""
    from .basic_tables import table_output_pending
    from .basic_gains import gain_output_pending
    from .basic_convolutions import convolution_output_pending
    from .basic_liquid import cfc_output_pending
    from .basic_ltc import ltc_output_pending
    from .basic_router_runtime import router_output_pending
    from .basic_brain_factory import basic_brain_control_output_pending
    from .basic_substrate import basic_memory_output_pending
    from .basic_experience_learning import basic_objective_output_pending
    from .basic_media_learning import basic_media_output_pending
    from .basic_tables import _RAM_PENDING
    from .basic_preview import basic_preview_output_pending
    from .basic_connected_activity import basic_connected_activity_output_pending
    from .basic_connected_brain import basic_connected_host_output_pending
    return (table_output_pending(value) or gain_output_pending(value) or convolution_output_pending(value)
        or cfc_output_pending(value) or ltc_output_pending(value) or router_output_pending(value)
        or basic_brain_control_output_pending(value) or basic_memory_output_pending(value)
        or basic_objective_output_pending(value)or basic_media_output_pending(value)or basic_preview_output_pending(value)
        or basic_connected_activity_output_pending(value)
        or basic_connected_host_output_pending(value)
        or type(value)is _OperationalOutput and value in _OPERATIONAL_OUTPUTS and value in _RAM_PENDING)


def _tensor_binding(value):
    if (type(value) is not torch.Tensor or value.device.type != "cpu"
            or value.layout != torch.strided or not value.is_contiguous()
            or value.is_conj() or value.is_neg() or value.requires_grad):
        raise ValueError("Basic reads require original contiguous non-autograd CPU tensors")
    storage = value.untyped_storage()
    return (id(value), storage._cdata, storage.nbytes(), value.data_ptr(), str(value.dtype),
        tuple(value.shape), tuple(value.stride()), value.storage_offset(), int(value._version))


def _original_digest(value):
    digest, view = hashlib.sha256(), memoryview(value)
    for start in range(0, len(view), READ_WINDOW_BYTES):
        digest.update(view[start:start + READ_WINDOW_BYTES])
    return digest.digest()


class _BasicOutputStorage:
    """Basic-private native weak storage witnesses; never globally reaped.

    The private strong set keeps an unreturned/retiring grant reachable. No
    weakref finalizer or ResourcePolicy.status performs a release callback.
    Only the original owner's explicit fenced cleanup may retire this lease.
    """
    def __init__(self, owner):
        self.owner, self.lease, self.active, self.storages = owner, None, True, {}
        owner._outputs.append(self)
        _OUTPUT_CUSTODY.add(self)

    def bind(self, value):
        if not self.active or self.lease is None:
            raise RuntimeError("Basic output witness has no original active lease")
        storage = value.untyped_storage()
        if storage._cdata not in self.storages:
            self.storages[storage._cdata] = storage._weak_ref()

    def close(self): self.active = False

    def retry_cleanup(self):
        for key, weak in tuple(self.storages.items()):
            if torch.UntypedStorage._expired(weak):
                torch.UntypedStorage._free_weak_ref(weak)
                del self.storages[key]
        if self.active or self.storages: return
        owner = self.owner
        source = owner._active_source
        if (not owner._releasing_outputs or source is None or source._operation != "cleanup"
                or threading.get_ident() != source._thread):
            raise RuntimeError("Basic output cleanup is retained until its owner's explicit safe retry")
        if self.lease is not None:
            self.lease.release()
            self.lease = None
        _OUTPUT_CUSTODY.discard(self)


class _OperationalOutput(_BasicOutputStorage):
    def __init__(self,source):
        from .basic_learning import _OPERATIONAL_READS
        if source not in _OPERATIONAL_READS:raise TypeError("Basic operational output requires its actual issued Source")
        super().__init__(source._owner)
        self.policy,self.grant_field=source._owner._policy,"lease"
        from .basic_tables import _RAM_OWNERS
        _RAM_OWNERS.add(self);_OPERATIONAL_OUTPUTS.add(self)
    def retry_cleanup(self):
        from .basic_tables import _RAM_PENDING
        pending=_RAM_PENDING.get(self)
        if pending is not None:
            source=self.owner._active_source
            if not self.owner._releasing_outputs or source is None or source._operation!="cleanup":
                raise RuntimeError("Basic operational pending output retains its actual owner cleanup")
            pending.close()
        return super().retry_cleanup()


def _file_identity(value):
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


class _BasicBoundedLoad:
    """One actual reader's immutable raw stream expectations, before copying.

    This is not a selector/save receipt: the caller still verifies the existing
    MutableStateStore generation. It prevents allocation/on_chunk callbacks
    from silently turning modified valid target ranks into the load baseline.
    """
    def __init__(self, key, owner, reader, prefix, on_chunk, cancelled):
        if key is not _LOAD_KEY: raise TypeError("Basic bounded loads require their actual owner")
        self.owner, self.reader, self.prefix = owner, reader, prefix
        self.on_chunk, self.cancelled = on_chunk, cancelled
        self.thread, self.file, self.identity, self.path = threading.get_ident(), None, None, reader.path
        self.specs, self.chunk_bytes, self.expected, self.records = reader.specs, reader.chunk_bytes, None, None
        self.lease, self.complete, self.closed, self.busy = None, False, False, False
        self.metadata = owner._metadata()
        self.targets = tuple((name, _tensor_binding(value)[:-1]) for name, value in owner._canonical())
        _LOADS.add(self)

    def require(self):
        owner = self.owner
        if (type(self) is not _BasicBoundedLoad or self not in _LOADS
                or owner._load_source is not self or threading.get_ident() != self.thread
                or owner._phase not in ("loading", "load-closing")
                or self.reader.path != self.path or self.reader.specs is not self.specs
                or self.reader.chunk_bytes != self.chunk_bytes or not owner._native_loading_checkpoint
                or owner._metadata() != self.metadata
                or tuple((name, _tensor_binding(value)[:-1]) for name, value in owner._canonical()) != self.targets):
            raise BasicSourceIntegrityError("Basic load lost its exact original reader/owner scope")
        if _file_identity(self.path.stat(follow_symlinks=False)) != self.identity:
            raise BasicSourceIntegrityError("Basic immutable checkpoint name/identity changed")
        if self.file is not None and not self.file.closed and _file_identity(os.fstat(self.file.fileno())) != self.identity:
            raise BasicSourceIntegrityError("Basic immutable checkpoint descriptor changed")
        for name, original, geometry in self.records or ():
            value = self.specs.get(name)
            if value is not original or (value.shape, value.dtype, value.offset, value.byte_count) != geometry:
                raise BasicSourceIntegrityError("Basic original reader tensor inventory changed")

    def prepare(self):
        self.owner._require_window()
        descriptor = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        # Store the real descriptor owner before any later work can fail.
        try: self.file = os.fdopen(descriptor, "rb", buffering=0)
        except BaseException:
            os.close(descriptor)
            raise
        value = os.fstat(self.file.fileno())
        if not stat.S_ISREG(value.st_mode): raise ValueError("Basic checkpoint is not an immutable regular file")
        self.identity = _file_identity(value)
        records, expected = [], []
        for name, count in self.owner._expected():
            full = self.prefix + name
            spec = self.specs.get(full)
            if (type(spec) is not TensorSpec or spec.dtype != torch.uint8 or spec.shape != (count,)
                    or spec.byte_count != count or spec.offset < 0 or spec.offset + count > value.st_size):
                raise ValueError("Basic checkpoint is missing its exact U8 stream shape/dtype")
            records.append((full, spec, (spec.shape, spec.dtype, spec.offset, spec.byte_count)))
            digest, remaining = hashlib.sha256(), count
            self.file.seek(spec.offset)
            while remaining:
                target = memoryview(self.owner._window)[:min(READ_WINDOW_BYTES, remaining)]
                read = self.file.readinto(target)
                if not read: raise ValueError("Basic immutable source stream was truncated")
                digest.update(target[:read])
                remaining -= read
            expected.append((name, digest.digest()))
        self.records, self.expected = tuple(records), tuple(expected)
        self.require()
        self.busy = True
        try:
            self.lease = self.owner._policy.reserve_ram(READ_WINDOW_BYTES + READ_CONTROL_BYTES,
                "Basic bounded checkpoint read/copy")
        finally:
            self.busy = False
        self.require()

    def chunk(self, *args):
        self.require()
        self.busy = True
        try:
            if self.on_chunk is not None: self.on_chunk(*args)
        finally:
            self.busy = False
        self.require()

    def cancellation(self):
        self.require()
        self.busy = True
        try: result = False if self.cancelled is None else self.cancelled()
        finally: self.busy = False
        self.require()
        return result

    def verify_target(self):
        self.require()
        actual = self.owner._digests()
        if actual != self.expected:
            raise BasicSourceIntegrityError("Basic copied target differs from original pre-callback checkpoint bytes")
        return actual

    def close(self):
        if self.closed: return
        if self.busy: raise RuntimeError("Basic load cannot close during its own callback/admission")
        self.busy = True
        try:
            if self.lease is not None:
                self.lease.release()
                self.lease = None
            if self.file is not None: self.file.close()
            self.closed = True
        finally:
            self.busy = False


class BasicPackedOwner(NativePackedModuleMixin, torch.nn.Module):
    """An exact supplied Basic packed matrix on one genuine native pager.

    Fresh arguments are immutable caller-owned bytes; copying/validation is
    bounded. All four arguments must be absent ONLY inside the pager's actual
    from_checkpoint construction scope. Such an owner remains unreadable until
    strict load_module_bounded validation and pager.finish_load complete.

    kernel_directory is a trusted Python installation/test-build path, never a
    renderer/RPC/model/imported-data field. The ordinary SHA/ABI loader still
    verifies it; missing artifacts refuse rather than unpack/fall back.
    """
    def __init__(self, layout, *, policy, owner_id, codes=None, scales=None,
            bias_codes=None, bias_scales=None, kernel_directory=None, birth_source=None, _deferred_custody=None):
        super().__init__()
        self._phase, self._closed, self._active_source = "constructing", False, None
        self._claim_lock, self._active_update, self._canonical_state = threading.RLock(), None, (0, None)
        self._custody_lease, self._kernel_lease, self._kernel = None, None, None
        self._kernel_bindings = None
        self._basic_measured_projection = None
        self._window, self._window_tensor, self._window_address = None, None, None
        self._outputs, self._releasing_outputs = [], False
        self._load_prepared = False
        self._load_source, self._load_verified = None, False
        self._pager_retired, self._buffers_retired = False, False
        self._closing_call = False
        self._closing_thread = None
        self._init_native_paging()
        self._pager, self._policy = self._native_core_pager, policy
        self._layout, self._owner_id = layout, owner_id
        self._kernel_directory = None if kernel_directory is None else Path(kernel_directory)
        actual_pager=type(self._pager)is NativeCorePager
        if not actual_pager:
            from .basic_native_factory import require_basic_cow_birth
            actual_pager=require_basic_cow_birth(self._pager,birth_source,self)
        if (type(layout) is not BasicOwnerLayout or type(policy) is not ResourcePolicy
                or type(self) is not BasicPackedOwner or not actual_pager
                or current_native_core_pager() is not self._pager
                or self._pager.shared_resource_policy is not policy):
            raise ValueError("Basic owner needs its actual layout/policy/current native construction pager")
        _OWNERS.add(self)
        if (type(owner_id) is not str or not owner_id or len(owner_id) > 512
                # ModuleList/Sequential register numeric components such as
                # decoder.blocks.0; these are real module paths, not attrs.
                or any(not part or not (part.isidentifier() or part.isdecimal()) for part in owner_id.split("."))):
            raise ValueError("Basic owner needs its exact qualified module name")
        provided = (codes, scales, bias_codes, bias_scales)
        if self._native_loading_checkpoint:
            if birth_source is not None or any(value is not None for value in provided):
                raise ValueError("deferred Basic construction cannot replace checkpoint bytes with defaults")
            if _deferred_custody is not None:
                from .basic_native_factory import require_basic_deferred_custody
                _deferred_custody = require_basic_deferred_custody(_deferred_custody, self)
        elif birth_source is not None:
            if _deferred_custody is not None: raise ValueError("deferred custody cannot authorize fresh bytes")
            if any(value is not None for value in provided):
                raise ValueError("actual Basic birth source cannot overlap caller-supplied streams")
            from .basic_native_factory import require_basic_birth_source
            birth_source = require_basic_birth_source(birth_source, self)
        else:
            if _deferred_custody is not None: raise ValueError("deferred custody requires the actual checkpoint construction context")
            streams = [(layout.weights, codes, scales)]
            if layout.bias_stream is not None:
                streams.append((layout.bias_stream, bias_codes, bias_scales))
            elif bias_codes is not None or bias_scales is not None:
                raise ValueError("bias bytes supplied to a bias-free Basic layout")
            for spec, code_bytes, scale_bytes in streams:
                if type(code_bytes) is not bytes or type(scale_bytes) is not bytes:
                    raise ValueError("fresh Basic streams must be stable immutable caller-owned bytes")
                validate_plain_streams(spec, code_bytes, scale_bytes)
        values = [("_basic_codes", layout.weights.code_bytes, codes),
            ("_basic_scales_le", layout.weights.scale_bytes, scales)]
        if layout.bias_stream is not None:
            values += [("_basic_bias_codes", layout.bias_stream.code_bytes, bias_codes),
                ("_basic_bias_scales_le", layout.bias_stream.scale_bytes, bias_scales)]
        originals = None if self._native_loading_checkpoint or birth_source is not None else tuple(
            (name, _original_digest(original)) for name, _count, original in values)
        construction_metadata, construction_inventory = self._metadata(), self._inventory()
        try:
            # In addition to pager allocation accounting, prepay full canonical
            # mapping touches, bounded raw read/copy window and source framing.
            self._custody_lease = policy.reserve_ram(_safe_bytes(
                layout.payload_bytes + READ_WINDOW_BYTES + OWNER_CONTROL_BYTES), "Basic packed owner/read custody")
            if birth_source is not None: birth_source.require(self)
            if _deferred_custody is not None: _deferred_custody.require(self)
            if self._metadata() != construction_metadata or self._inventory() != construction_inventory:
                raise BasicSourceIntegrityError("Basic first construction callback changed its original owner binding")
            self._window = bytearray(READ_WINDOW_BYTES)
            self._window_address = ctypes.addressof(ctypes.c_ubyte.from_buffer(self._window))
            self._window_tensor = torch.frombuffer(self._window, dtype=torch.uint8)
            _WINDOWS[self] = (self._window, self._window_tensor, self._window_address, _tensor_binding(self._window_tensor))
            construction_metadata = self._metadata()
            for name, count, original in values:
                previous = tuple(self._buffers.values())
                before = tuple((_tensor_binding(value), self._digest(value)) for value in previous)
                inventory = self._inventory()
                # Protect already-published buffers during the next real pager
                # allocation's budget/RCC callbacks. Immutable source bytes are
                # compared after copying; no callback may redefine the source.
                with _ReadOnlyOriginals(previous):
                    target = self._native_buffer(name, (count,), fill=None)
                    if birth_source is not None: birth_source.require(self)
                    if _deferred_custody is not None: _deferred_custody.require(self)
                    # Compare CURRENT fields, not just still-live old tensor
                    # references, BEFORE touching any raw pointer/window.
                    if self._metadata() != construction_metadata or self._inventory() != inventory:
                        raise BasicSourceIntegrityError("Basic construction callback replaced its original registered closure")
                    self._require_window()
                    if before != tuple((_tensor_binding(value), self._digest(value)) for value in previous):
                        raise BasicSourceIntegrityError("Basic initialization callback changed earlier canonical bytes")
                self.register_buffer(name, target)
                if original is not None:
                    self._copy_original(target, original)
                    if self._digest(target) != dict(originals)[name]:
                        raise BasicSourceIntegrityError("Basic copied stream differs from its original immutable bytes")
            if birth_source is not None: originals = birth_source.fill(self)
            if not self._native_loading_checkpoint:
                if self._metadata() != construction_metadata or self._digests() != originals:
                    raise BasicSourceIntegrityError("Basic current streams do not match every supplied immutable original")
                self._validate_packed()
            self._finish_native_paging()
            self.training = False
            self._phase = "idle"
            if birth_source is not None: birth_source.finish(self)
        except BaseException as error:
            self._phase = "initialization-failed"
            error.retirement_owner = self
            raise

    @property
    def layout(self): return self._layout

    @property
    def owner_id(self): return self._owner_id

    @property
    def mutation_epoch(self): return self._canonical_state[0]

    @property
    def _canonical_digest(self): return self._canonical_state[1]

    def prepare_group_update(self, replacements, *, expected_epoch):
        from .basic_group_update import prepare_basic_group_update
        return prepare_basic_group_update(self, replacements, expected_epoch=expected_epoch)

    def apply_group_update(self, update):
        from .basic_group_update import require_basic_group_update
        return require_basic_group_update(update, self).apply()

    def _expected(self):
        values = [("_basic_codes", self._layout.weights.code_bytes),
            ("_basic_scales_le", self._layout.weights.scale_bytes)]
        if self._layout.bias_stream is not None:
            values += [("_basic_bias_codes", self._layout.bias_stream.code_bytes),
                ("_basic_bias_scales_le", self._layout.bias_stream.scale_bytes)]
        return tuple(values)

    def _canonical(self):
        if (self._parameters or self._modules or self._non_persistent_buffers_set
                or set(self._buffers) != {name for name, _count in self._expected()}):
            raise BasicSourceIntegrityError("Basic learned inventory is not its exact plain-stream closure")
        result = []
        for name, count in self._expected():
            value = self._buffers[name]
            _tensor_binding(value)
            if value.dtype != torch.uint8 or tuple(value.shape) != (count,):
                raise BasicSourceIntegrityError("Basic learned stream dtype/extent changed")
            result.append((name, value))
        if len({value.untyped_storage()._cdata for _name, value in result}) != len(result):
            raise BasicSourceIntegrityError("Basic canonical streams must have separate actual storages")
        return tuple(result)

    def _inventory(self):
        return (id(self._buffers), tuple((name, id(value)) for name, value in self._buffers.items()),
            id(self._parameters), tuple(self._parameters), id(self._modules), tuple(self._modules),
            id(self._non_persistent_buffers_set), frozenset(self._non_persistent_buffers_set))

    def _require_window(self):
        original = _WINDOWS.get(self)
        if (original is None or type(self._window) is not bytearray or len(self._window) != READ_WINDOW_BYTES
                or self._window is not original[0] or self._window_tensor is not original[1]
                or self._window_address != original[2] or _tensor_binding(self._window_tensor) != original[3]
                or self._window_tensor.dtype != torch.uint8
                or self._window_tensor.data_ptr() != original[2]):
            raise BasicSourceIntegrityError("Basic original prepaid byte-window binding changed")
        return original

    def _read_bytes(self, value, start, count):
        # No mutable Python numeric pointer becomes ctypes authority. Validate
        # both original allocations/geometry before the first native read.
        window, _tensor, address, _binding = self._require_window()
        _tensor_binding(value)
        if not 0 <= count <= READ_WINDOW_BYTES or start < 0 or start + count > value.numel() * value.element_size():
            raise ValueError("Basic raw read exceeds its prepaid bounded window")
        if count:
            ctypes.memmove(address, value.data_ptr() + start, count)
        return memoryview(window)[:count]

    def _digest(self, value):
        digest = hashlib.sha256()
        for start in range(0, value.numel() * value.element_size(), READ_WINDOW_BYTES):
            digest.update(self._read_bytes(value, start,
                min(READ_WINDOW_BYTES, value.numel() * value.element_size() - start)))
        return digest.digest()

    def _activity_digest(self, value):
        from .basic_activity import logical_digest
        window, _tensor, address, _binding = self._require_window()
        return logical_digest(value, window, address)

    def _vision_activity_digest(self, value):
        from .basic_activity import logical_vision_digest
        window, _tensor, address, _binding = self._require_window()
        return logical_vision_digest(value, window, address)

    def _digests(self):
        return tuple((name, self._digest(value)) for name, value in self._canonical())

    def _copy_original(self, target, original):
        self._require_window()
        view = memoryview(original)
        with torch.no_grad():
            for start in range(0, len(view), READ_WINDOW_BYTES):
                count = min(READ_WINDOW_BYTES, len(view) - start)
                self._window[:count] = view[start:start + count]
                target[start:start + count].copy_(self._window_tensor[:count])

    def _validate_packed(self):
        if self._closed or self._active_source is not None:
            raise RuntimeError("Basic validation cannot reenter an active/closed owner")
        buffers = dict(self._canonical())
        streams = [(self._layout.weights, buffers["_basic_codes"], buffers["_basic_scales_le"])]
        if self._layout.bias_stream is not None:
            streams.append((self._layout.bias_stream, buffers["_basic_bias_codes"], buffers["_basic_bias_scales_le"]))
        for spec, codes, scales in streams:
            if spec.code_bits % 8 and self._read_bytes(codes, spec.code_bytes - 1, 1)[0] >> (spec.code_bits % 8):
                raise ValueError("Basic final padding is not canonical")
            for group in range(spec.groups):
                span = group_bit_span(spec, group)
                _group_rank(self._read_bytes(codes, span.byte_start, span.byte_count), span)
                pair = self._read_bytes(scales, group * 2, 2)
                _valid_scale_bits(pair[0] | pair[1] << 8)
        from .basic_tables import validate_table_canonical
        validate_table_canonical(self)
        actual = self._digests()
        if self._phase == "constructing":
            self._canonical_state = (self.mutation_epoch, actual)
        elif self._native_loading_checkpoint:
            if self._load_source is not None:
                if self._phase != "loading" or self._load_source.busy:
                    raise RuntimeError("Basic cannot validate/publish during a bounded-load callback")
                self._load_source.verify_target()
            elif not self._load_verified or self._canonical_digest != actual:
                raise BasicSourceIntegrityError("Basic deferred bytes have no verified original bounded load")
        elif self._canonical_digest != actual:
            raise BasicSourceIntegrityError("Basic original learned bytes changed outside a supported publication")

    def prepare_bounded_state_load(self, specs, prefix):
        if (self._phase != "loading" or not self._native_loading_checkpoint or self._closed
                or self._active_source is not None or self._load_source is None
                or self._load_source.reader.specs is not specs or self._load_source.prefix != prefix):
            raise RuntimeError("Basic bounded load requires its actual owner.load_bounded reader scope")
        self._load_source.require()
        for name, count in self._expected():
            spec = specs.get(prefix + name)
            if spec is None or spec.dtype != torch.uint8 or spec.shape != (count,) or spec.byte_count != count:
                raise ValueError("Basic checkpoint is missing its exact U8 stream shape/dtype")
        self._load_prepared = True

    def validate_bounded_state_load(self):
        if not self._native_loading_checkpoint or not self._load_prepared:
            raise RuntimeError("Basic bounded validation has no prepared deferred load")
        self._validate_packed()

    def load_bounded(self, reader, prefix="", *, on_chunk=None, cancelled=None):
        """Use the existing strict loader, bound to original pre-copy hashes.

        Caller supplies the actual BoundedTensorFile from its already-verified
        existing checkpoint. There is no default/JSON verified flag, selector
        replacement or Basic-specific persistence store.
        """
        if (type(reader) is not BoundedTensorFile or type(reader.specs) is not dict
                or not 8 <= reader.chunk_bytes <= READ_WINDOW_BYTES
                or type(prefix) is not str or prefix and not prefix.endswith(".")):
            raise ValueError("Basic bounded load requires its actual <=64KiB reader and exact module prefix")
        with self._claim_lock:
            if (self._closed or self._phase != "idle" or self._closing_call or not self._native_loading_checkpoint
                    or self._load_source is not None or self._active_source is not None or self._active_update is not None):
                raise RuntimeError("Basic bounded load requires an idle actual deferred owner")
            source = _BasicBoundedLoad(_LOAD_KEY, self, reader, prefix, on_chunk, cancelled)
            self._load_source, self._phase, self._load_verified = source, "loading", False
        try:
            source.prepare()
            load_module_bounded(self, reader, prefix, on_chunk=source.chunk, cancelled=source.cancellation)
            source.verify_target()
            source.complete = True
        except BaseException as error:
            try: self._finish_load_source()
            except BaseException as cleanup:
                cleanup.retirement_owner, cleanup.operation_error = self, error
                raise cleanup from error
            raise
        self._finish_load_source()

    def _finish_load_source(self):
        source = self._load_source
        if source is None: return
        if source.busy: raise RuntimeError("Basic load callback cannot retire its in-flight source")
        self._phase = "load-closing"
        try:
            source.close()
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        try:
            if source.complete:
                # Includes lease-release/close callbacks, not only chunk copy.
                self._canonical_state = (self.mutation_epoch, source.verify_target())
                self._load_verified = True
        finally:
            # Integrity failure is not a publication. Once real source/lease
            # close ACKs settle, the original deferred target may be disposed
            # or strictly reloaded, never silently marked loaded/readable.
            self._load_source, self._phase = None, "idle"

    def _metadata(self):
        layout = self._layout
        def spec(value):
            return None if value is None else (id(value), value.count, value.groups,
                value.code_bits, value.code_bytes, value.scale_bytes, value.payload_bytes)
        return (id(layout), layout.rows, layout.columns, layout.bias, spec(layout.weights),
            spec(layout.bias_stream), layout.logical_parameters, layout.payload_bytes,
            self._owner_id, id(self._pager), id(self._native_core_pager), id(self._policy), id(self._window),
            id(self._window_tensor), self._window_address, self._kernel_directory,
            self._native_loading_checkpoint, str(self._native_compute_device), self.training,
            id(self._claim_lock), id(self._canonical_state), self.mutation_epoch)

    def read_source(self, activity, *, operation="forward"):
        from .basic_connected_factory import basic_connected_projection_entry
        basic_connected_projection_entry(self)
        from .basic_connected_brain import basic_connected_host_projection_entry
        basic_connected_host_projection_entry(self)
        from .basic_preview import basic_preview_projection_entry
        basic_preview_projection_entry(self)
        from .basic_overlay import basic_overlay_projection_entry
        basic_overlay_projection_entry(self)
        from .basic_brain_growth import basic_brain_growth_projection_entry
        basic_brain_growth_projection_entry(self)
        from .basic_host_phase import basic_host_projection_entry
        basic_host_projection_entry(self)
        from .basic_connected_activity import basic_connected_activity_projection_entry
        basic_connected_activity_projection_entry(self)
        from .basic_native_factory import _OWNER_DOMAINS,require_basic_host_ready
        domain=_OWNER_DOMAINS.get(self)
        if domain is not None:require_basic_host_ready(domain)
        from .basic_brain_factory import basic_brain_projection_entry
        basic_brain_projection_entry(self)
        from .basic_liquid import cfc_projection_entry
        cfc_projection_entry(self)
        from .basic_ltc import ltc_projection_entry
        ltc_projection_entry(self)
        # Claim only; NEVER retain this lock through pager entry/RCC callbacks.
        # Pager callbacks already run under pager._lock (pager->owner order).
        with self._claim_lock:
            if (self._closed or self._phase != "idle" or self._closing_call
                    or self._active_source is not None or self._active_update is not None):
                raise RuntimeError("Basic source cannot reenter an active/closed owner")
            if self.training or torch.is_grad_enabled():
                raise RuntimeError("Basic owner is inference-only; require eval/no_grad, not silent gradient loss")
            if operation not in ("forward", "input-adjoint"):
                raise ValueError("Basic source operation is not a supported read-only CPU projection")
            from .basic_activity import activity_geometry
            width = self._layout.columns if operation == "forward" else self._layout.rows
            activity_geometry(activity, width)
            source = BasicReadSource(_SOURCE_KEY, self, activity, operation)
            self._active_source, self._phase = source, "read-preparation"
        try:
            source._prepare()
            return source
        except BaseException as error:
            try: source.close()
            except BaseException as cleanup:
                cleanup.operation_error = error
                cleanup.retirement_owner = source
                raise cleanup from error
            raise

    def forward(self, activity):
        borrowed = host_read("matrix", self, activity)
        if borrowed is not NotImplemented: return borrowed
        from .basic_learning import current_basic_learning_step
        step = current_basic_learning_step(self)
        if step is not None:
            if not torch.is_grad_enabled():
                with self._read_for_operation(step,activity,operation="forward")as source:return source.forward()
            from .basic_autograd import basic_training_projection
            return basic_training_projection(step, self, activity)
        if _single_matrix_candidate(self, activity):
            token = _SINGLE_MATRIX.set(self)
            try:
                with self.read_source(activity) as source:
                    return source.forward()
            finally:
                _SINGLE_MATRIX.reset(token)
        with self.read_source(activity) as source:
            return source.forward()

    @property
    def in_features(self): return self._layout.columns

    @property
    def out_features(self): return self._layout.rows

    @property
    def has_bias(self): return self._layout.bias

    def _read_for_learning(self, step, binding, activity, *, operation):
        """Exact private step borrowing; public inference guards stay closed."""
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(step, self)
        step.require_read(binding, self, operation)
        detached = activity.detach()
        from .basic_activity import activity_geometry
        width = self.layout.columns if operation == "forward" else self.layout.rows
        activity_geometry(detached, width)
        with self._claim_lock:
            if (self._phase != "basic-learning" or self.__dict__.get("_basic_learning_step") is not step
                    or self._active_source is not None or self._active_update is not None or self._closing_call):
                raise RuntimeError("Basic learning read has no original idle step claim")
            source = BasicReadSource(_SOURCE_KEY, self, detached, operation)
            source._learning_step = step
            self._active_source, self._phase = source, "read-preparation"
        try:
            source._prepare()
            return source
        except BaseException as error:
            try: source.close()
            except BaseException as cleanup:
                cleanup.operation_error, cleanup.retirement_owner = error, source
                raise cleanup from error
            raise

    def input_gradient(self, activity):
        with self.read_source(activity, operation="input-adjoint") as source:
            return source.input_gradient()

    def transpose_projection(self,activity):
        """Actual unchanged weight transpose, no bias or invented derivative."""
        from .basic_learning import current_basic_learning_step
        step=current_basic_learning_step(self)
        if step is not None:
            if torch.is_grad_enabled():raise RuntimeError("Basic transpose activity read requires genuine no_grad")
            with self._read_for_operation(step,activity,operation="input-adjoint")as source:return source.input_gradient()
        with self.read_source(activity,operation="input-adjoint")as source:return source.input_gradient()

    def _read_for_operation(self,step,activity,*,operation):
        from .basic_learning import issue_basic_operational_read
        step.require_compute_entry(self)
        if torch.is_grad_enabled()or operation not in("forward","input-adjoint"):
            raise RuntimeError("Basic operational Source has no actual no-grad projection route")
        from .basic_activity import activity_geometry
        value=activity.detach();activity_geometry(value,self.layout.columns if operation=="forward"else self.layout.rows)
        with self._claim_lock:
            if(self._phase!="basic-learning"or self.__dict__.get("_basic_learning_step")is not step
                    or self._active_source is not None or self._active_update is not None or self._closing_call):
                raise RuntimeError("Basic operational read cannot replace an actual owner Source")
            source=BasicReadSource(_SOURCE_KEY,self,value,operation);source._learning_step=step
            issue_basic_operational_read(step,source,self)
            from .basic_tables import _RAM_OWNERS
            _RAM_OWNERS.add(source)
            self._active_source,self._phase=source,"read-preparation"
        try:source._prepare();return source
        except BaseException as error:
            try:source.close()
            except BaseException as cleanup:
                cleanup.operation_error,cleanup.retirement_owner=error,source
                raise cleanup from error
            raise

    def _read_for_router(self,route,activity):
        """Authentic activity-only recurrence read, not a fake autograd binding."""
        from .basic_router_runtime import require_basic_router_route
        require_basic_router_route(route);route.require()
        step=route.step
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(step,self)
        from .basic_activity import activity_binding
        activity_binding(activity)
        with self._claim_lock:
            if(self._phase!="basic-learning"or self.__dict__.get("_basic_learning_step")is not step
                    or self._active_source is not None or self._active_update is not None or self._closing_call):
                raise RuntimeError("router read cannot borrow another current owner operation")
            source=BasicReadSource(_SOURCE_KEY,self,activity,"forward")
            source._learning_step=step;source._router_route=route
            self._active_source,self._phase=source,"read-preparation"
        try:source._prepare();return source
        except BaseException as error:
            try:source.close()
            except BaseException as cleanup:
                cleanup.operation_error,cleanup.retirement_owner=error,source
                raise cleanup from error
            raise

    def _cleanup_learning_outputs(self, step):
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(step, self)
        if self._active_source is not None: self._active_source.close()
        with self._claim_lock:
            if self._phase != "basic-learning" or self.__dict__.get("_basic_learning_step") is not step:
                raise RuntimeError("Basic learning output cleanup lost its exact owning step")
            if not self._outputs: return
            source = BasicReadSource(_SOURCE_KEY, self, None, "cleanup")
            source._learning_step = step
            self._active_source, self._phase = source, "read-preparation"
        try:
            source._prepare()
            self._releasing_outputs = True
            for promise in tuple(self._outputs):
                promise.retry_cleanup()
                source.require()
            self._outputs[:] = [promise for promise in self._outputs if promise.lease is not None or _output_pending(promise)]
        finally:
            self._releasing_outputs = False
            source.close()

    def train(self, mode=True):
        if mode is not False:
            raise RuntimeError("Basic .train(True) is unsupported; training requires its exact privately issued causal step")
        return super().train(False)

    def _apply(self, _function):
        raise RuntimeError("Basic read-only owner cannot move/cast its canonical CPU streams")

    def __deepcopy__(self, _memo):
        raise RuntimeError("Basic owners require actual deferred checkpoint construction, not shallow/deep copies")

    def load_state_dict(self, *args, **kwargs):
        raise RuntimeError("Basic state restoration requires strict existing load_module_bounded custody")

    def _load_kernel(self, source):
        if self._kernel is not None:
            self._kernel_targets(self._kernel)
            return self._kernel
        if self in _MATRIX_KERNEL_ORIGINS or self._kernel_bindings is not None:
            raise BasicSourceIntegrityError("Basic original kernel custody cannot be rebound from mutable fields")
        if self._kernel_lease is None:
            directory = Path(__file__).with_name("native") if self._kernel_directory is None else self._kernel_directory
            path = directory / basic_library_name()
            # Known tiny code mapping + loader/header/hash framing, separate
            # from learned streams. Actual process RSS remains policy-owned.
            count = path.stat().st_size if path.is_file() else 0
            self._kernel_lease = self._policy.reserve_ram(_safe_bytes(2 * count + READ_WINDOW_BYTES),
                "Basic verified CPU kernel load custody")
            source.require()
        library = load_basic_native_kernel(self._kernel_directory)
        if library is None:
            raise RuntimeError("Basic separate CPU ABI3 artifact is absent; no arithmetic fallback is permitted")
        bindings = capture_basic_kernel_bindings(library, BASIC_EXPORTS)
        self._kernel, self._kernel_bindings = library, bindings
        _MATRIX_KERNEL_ORIGINS[self] = library, bindings
        source.require()
        self._kernel_targets(library)
        return library

    def _kernel_targets(self, library):
        original = _MATRIX_KERNEL_ORIGINS.get(self)
        if (original is None or library is not original[0] or self._kernel is not original[0]
                or self._kernel_bindings is not original[1]):
            raise BasicSourceIntegrityError("Basic original verified kernel/binding custody changed")
        return require_basic_kernel_bindings(original[1], library)

    def retry_cleanup(self):
        with self._claim_lock:
            if self._closing_call and self._closing_thread != threading.get_ident():
                raise RuntimeError("Basic cleanup cannot replace another thread's exclusive close claim")
        if self._active_update is not None:
            self._active_update.retry_cleanup()
        if self._load_source is not None:
            self._finish_load_source()
        if self._active_source is not None:
            self._active_source.close()
        if self._closed: return
        if self._phase not in ("idle", "initialization-failed"):
            raise RuntimeError("Basic cleanup cannot reenter an active operation")
        if not self._outputs: return
        # This privately issued CLEANUP-only scope can seal current bytes even
        # after integrity drift. It cannot compute or replace the birth/load
        # seal, and retains the same pin/fence if a close ACK is lost.
        with self._claim_lock:
            if (self._phase not in ("idle", "initialization-failed") or self._active_update is not None
                    or self._closing_call and self._closing_thread != threading.get_ident()):
                raise RuntimeError("Basic cleanup cannot replace another active claim")
            source = BasicReadSource(_SOURCE_KEY, self, None, "cleanup")
            self._active_source, self._phase = source, "read-preparation"
        try:
            source._prepare()
            self._releasing_outputs = True
            for promise in tuple(self._outputs):
                promise.retry_cleanup()
                source.require()
            self._outputs[:] = [promise for promise in self._outputs if promise.lease is not None or _output_pending(promise)]
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally:
            self._releasing_outputs = False
            source.close()

    def close(self):
        # Same atomic claim used by read/load/update entry. Release before
        # any pager/RCC entry, whose lock order is pager -> owner.
        with self._claim_lock:
            if self._closed: return
            if self._closing_call:
                raise BasicOwnerCleanupPending(self, RuntimeError("Basic close callback cannot reenter its own retirement"))
            if self._active_source is not None or self._active_update is not None or self._phase not in ("idle", "initialization-failed", "closing"):
                raise BasicOwnerCleanupPending(self, RuntimeError("Basic owner must retain its active read/source before closing"))
            self._closing_call, self._closing_thread = True, threading.get_ident()
        try:
            if self._phase != "closing":
                self.retry_cleanup()
                if any(promise.lease is not None or _output_pending(promise) for promise in self._outputs):
                    raise RuntimeError("Basic output native storage/view is still live")
                self._phase = "closing"
            measured = self.__dict__.get("_basic_measured_projection")
            if measured is not None:
                measured.close()
                self.__dict__["_basic_measured_projection"] = None
            if not self._pager_retired:
                self._pager.retire(self)
                self._pager_retired = True
            from .basic_tables import close_table_kernel
            close_table_kernel(self)
            from .basic_gains import close_gain_kernel
            close_gain_kernel(self)
            from .basic_convolutions import close_convolution_kernel
            close_convolution_kernel(self)
            from .basic_ltc import close_ltc_kernel
            close_ltc_kernel(self)
            if not self._buffers_retired:
                for name in self._buffers: self._buffers[name] = None
                self._kernel, self._window_tensor, self._window = None, None, None
                self._kernel_bindings = None
                _MATRIX_KERNEL_ORIGINS.pop(self, None)
                self._window_address = None
                _WINDOWS.pop(self, None)
                self._buffers_retired = True
            if self._kernel_lease is not None:
                self._kernel_lease.release()
                self._kernel_lease = None
            if self._custody_lease is not None:
                self._custody_lease.release()
                self._custody_lease = None
            self._closed, self._phase = True, "closed"
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally:
            with self._claim_lock:
                self._closing_call, self._closing_thread = False, None


class BasicReadSource:
    """Private exact read scope, retained on its original owner until ACKs end."""
    def __init__(self, key, owner, activity, operation):
        if key is not _SOURCE_KEY: raise TypeError("Basic sources require their original packed owner issuer")
        self._owner, self._activity, self._operation = owner, activity, operation
        self._thread, self._pin, self._fence, self._lease = threading.get_ident(), None, None, None
        self._scratch, self._ones, self._bias = None, None, None
        self._workspace_bindings, self._ones_digest, self._extra_fence = None, None, None
        self._baseline, self._activity_binding, self._owner_metadata = None, None, None
        self._closed, self._computing = False, False
        self._callbacks_closed, self._integrity_error = False, None
        self._admitting, self._closing_call = False, False
        self._learning_step = None
        self._geometry, self._dense_activity = None, None
        self._dense_digest = None
        self._preparing = False
        self._cfc_family_fence = None
        self._ltc_family_fence = None
        self._optional_projection = None
        _SOURCES.add(self)

    def _identity(self):
        owner = self._owner
        if (type(self) is not BasicReadSource or self not in _SOURCES or self._closed
                or type(owner) is not BasicPackedOwner or owner not in _OWNERS or owner._closed
                or threading.get_ident() != self._thread or owner._active_source is not self
                or owner._phase not in ("read-preparation", "read", "read-closing")):
            raise RuntimeError("Basic source lost its exact owner/thread/live scope")
        return owner

    @property
    def policy(self):return self._owner._policy

    @property
    def owner(self):return self._owner

    @property
    def grant_field(self):return "_lease"

    def _prepare(self):
        if self._preparing: raise RuntimeError("Basic source preparation cannot recursively reenter")
        self._preparing = True
        try:
            from .basic_learning import basic_operational_read_barrier
            with basic_operational_read_barrier(self):return self._prepare_scoped()
        finally: self._preparing = False

    def _prepare_scoped(self):
        owner = self._identity()
        from .basic_optional_execution import basic_projection_device
        _READ_PROJECTION_TARGETS[self] = basic_projection_device(owner._policy)
        self._pin = owner._pager.pin_cpu_source(owner, expected_name=owner._owner_id, expected_policy=owner._policy)
        values = owner._canonical()
        canonical = tuple(value for _name, value in values)
        if self._activity is not None and {value.untyped_storage()._cdata for value in canonical} & {self._activity.untyped_storage()._cdata}:
            raise BasicSourceIntegrityError("Basic activity aliases canonical learned storage")
        self._owner_metadata = owner._metadata()
        from .basic_activity import activity_binding, activity_geometry
        self._activity_binding = None if self._activity is None else (id(self._activity), activity_binding(self._activity))
        self._fence = _Fence(canonical + (() if self._activity is None else (self._activity,)))
        self._fence.enter()
        from .basic_liquid import prepare_cfc_source_fence
        prepare_cfc_source_fence(self)
        from .basic_ltc import prepare_ltc_source_fence
        prepare_ltc_source_fence(self)
        from .basic_router_runtime import prepare_router_source_fence
        prepare_router_source_fence(self)
        self._baseline = (owner._digests(), None if self._activity is None else owner._activity_digest(self._activity))
        if self._operation != "cleanup" and self._baseline[0] != owner._canonical_digest:
            raise BasicSourceIntegrityError("Basic original learned bytes changed before read admission")
        if self._operation == "cleanup":
            owner._phase = "read"
            return
        leading, batch = activity_geometry(self._activity,
            owner.layout.columns if self._operation == "forward" else owner.layout.rows)
        self._geometry = leading, batch
        _READ_GEOMETRIES[self] = self._geometry
        bias_bytes = 4 * batch * (owner._layout.rows + 1) if owner._layout.bias and self._operation == "forward" else 0
        copy_bytes = 0 if self._activity.is_contiguous() else self._activity.numel() * 4
        charge = _safe_bytes(self._activity.untyped_storage().nbytes() + copy_bytes + BASIC_SCRATCH_BYTES + bias_bytes
            + READ_CONTROL_BYTES + self._activity.ndim * 256)
        from .basic_optional_execution import basic_projection_control_bytes
        charge = _safe_bytes(charge + basic_projection_control_bytes(owner._policy))
        self._admitting = True
        try:
            from .basic_learning import _OPERATIONAL_READS
            purpose = "Basic CPU original activity/scratch full-touch"
            if self in _OPERATIONAL_READS:
                from .basic_tables import _reserve
                _reserve(self, charge, purpose)
            elif _SINGLE_MATRIX.get() is not owner or not _prepay_matrix_output(self, charge, purpose):
                self._lease = owner._policy.reserve_ram(charge, purpose)
        finally:
            self._admitting = False
        self.require()
        if copy_bytes:
            dense = torch.empty(tuple(self._activity.shape), dtype=torch.float32)
            self._dense_activity = dense  # Retain actual admitted storage before the copy callback.
            binding = _tensor_binding(dense)
            self.require()
            dense.copy_(self._activity)
            if (self._dense_activity is not dense or _tensor_binding(dense) != binding[:-1] + (binding[-1] + 1,)
                    or owner._digest(dense) != self._baseline[1]):
                raise BasicSourceIntegrityError("Basic admitted dense activity differs from original logical source bytes")
            self._dense_digest = self._baseline[1]
            _DENSE_ACTIVITY[self] = dense, _tensor_binding(dense), self._dense_digest
            self.require()
        self._scratch = torch.empty((BASIC_SCRATCH_BYTES // 4,), dtype=torch.int32)
        if bias_bytes:
            self._ones = torch.ones((batch, 1), dtype=torch.float32)
            self._bias = torch.empty((batch, owner._layout.rows), dtype=torch.float32)
            self._ones_digest = owner._digest(self._ones)
        extra = (() if self._dense_activity is None else (self._dense_activity,)) + (() if self._ones is None else (self._ones,))
        if extra:
            self._extra_fence = _Fence(extra)
            self._extra_fence.enter()
        self._workspace_bindings = tuple((name, None if value is None else _tensor_binding(value))
            for name, value in (("scratch", self._scratch), ("ones", self._ones), ("bias", self._bias), ("dense", self._dense_activity)))
        self.require()
        owner._phase = "read"

    def require(self):
        from .basic_activity import activity_binding, activity_geometry
        from .basic_optional_execution import basic_projection_device
        owner = self._identity()
        from .basic_learning import require_basic_operational_read
        require_basic_operational_read(self)
        if self._pin is None or self._baseline is None:
            raise RuntimeError("Basic read source is not fully prepared")
        self._pin.require()
        if (basic_projection_device(owner._policy) != _READ_PROJECTION_TARGETS.get(self)
                or owner._metadata() != self._owner_metadata
                or (None if self._activity is None else (id(self._activity), activity_binding(self._activity))) != self._activity_binding
                or (owner._digests(), None if self._activity is None else owner._activity_digest(self._activity)) != self._baseline
                or self._operation != "cleanup" and (self._geometry is not _READ_GEOMETRIES.get(self)
                    or activity_geometry(self._activity, owner.layout.columns if self._operation == "forward" else owner.layout.rows) != self._geometry)):
            raise BasicSourceIntegrityError("Basic original owner/activity bytes or metadata changed")
        if self._workspace_bindings is not None and owner._phase != "read-closing":
            current = tuple((name, None if value is None else _tensor_binding(value))
                for name, value in (("scratch", self._scratch), ("ones", self._ones), ("bias", self._bias), ("dense", self._dense_activity)))
            if current != self._workspace_bindings or (
                    self._ones is not None and owner._digest(self._ones) != self._ones_digest) or (
                    self._dense_activity is not None and owner._digest(self._dense_activity) != self._dense_digest):
                raise BasicSourceIntegrityError("Basic admitted native workspace/derived activity changed")
        dense = _DENSE_ACTIVITY.get(self)
        if owner._phase != "read-closing" and dense is not None and (
                self._dense_activity is not dense[0] or _tensor_binding(self._dense_activity) != dense[1]
                or owner._digest(self._dense_activity) != dense[2]):
            raise BasicSourceIntegrityError("Basic admitted dense copy changed its original source binding")
        from .basic_liquid import cfc_read_boundary
        cfc_read_boundary(self)
        from .basic_ltc import ltc_read_boundary
        ltc_read_boundary(self)
        from .basic_router_runtime import router_read_boundary
        router_read_boundary(self)
        return self

    def _compute(self, operation):
        owner = self._identity()
        if (self._operation != operation or self._computing or owner._phase != "read"
                or self._admitting or self._preparing or self._closing_call or self._callbacks_closed or owner._releasing_outputs):
            raise RuntimeError("Basic source cannot substitute/reenter a different projection")
        if torch.is_grad_enabled():
            raise RuntimeError("Basic native computation requires no_grad; autograd is not qualified")
        self._computing = True
        promise, output = None, None
        from .basic_learning import basic_operational_read_barrier
        barrier=basic_operational_read_barrier(self);barrier.__enter__()
        try:
            self.require()
            from .basic_optional_execution import basic_projection_device, BasicProjectionWorkspace
            projection_target = basic_projection_device(owner._policy)
            library = owner._load_kernel(self) if projection_target == "cpu" else None
            targets = owner._kernel_targets(library) if library is not None else None
            leading, batch = self._geometry
            layout = owner._layout
            activity = self._activity if self._dense_activity is None else self._dense_activity
            width = layout.rows if operation == "forward" else layout.columns
            count = _safe_bytes(batch * width)
            from .basic_learning import _OPERATIONAL_READS
            operational=self in _OPERATIONAL_READS
            promise = _OperationalOutput(self)if operational else _BasicOutputStorage(owner)
            # Minimal strong custody exists BEFORE the fallible admission;
            # neither a global reaper nor a finalizer can retire its grant.
            amount = _safe_bytes(4 * count + OUTPUT_CONTROL_BYTES)
            if operational:
                from .basic_tables import _reserve
                _reserve(promise, amount, "Basic CPU output native storage custody")
            elif self not in _MATRIX_LOANS or not _borrow_matrix_output(self, promise, amount):
                promise.lease = owner._policy.reserve_ram(amount,
                    "Basic CPU output native storage custody")
            self.require()
            output = torch.empty((*leading, width), dtype=torch.float32)
            promise.bind(output)
            self.require()
            measured_handled = False
            if getattr(owner._policy, "_cooperative_basic_projection_auto", False) is True:
                from .basic_measured_projection import maybe_measured_basic_projection
                measured_handled = maybe_measured_basic_projection(self, activity, output,
                    cpu_targets=None if library is None or operation != "forward" else (library, targets))
            if measured_handled is True:
                self.require()
                if operation == "forward":
                    from .basic_cortical_inspection import observe_basic_output
                    observe_basic_output(self, self._activity, output)
                    self.require()
                return output
            if projection_target != "cpu":
                workspace = BasicProjectionWorkspace(self)
                workspace.execute(activity, output)
                workspace.close()
                self.require()
                if operation == "forward":
                    from .basic_cortical_inspection import observe_basic_output
                    observe_basic_output(self, self._activity, output)
                    self.require()
                return output
            owner._kernel_targets(library)  # Quota/allocation callbacks cannot replace exports/prototypes.
            buffers = dict(owner._canonical())
            from .acceleration import acceleration_enabled
            forward, adjoint = (targets[1:3] if acceleration_enabled() else targets[3:5])
            function = forward if operation == "forward" else adjoint
            if measured_handled != "cpu-weight-only":
                require_basic_kernel_success(function(activity.data_ptr(), activity.numel(),
                    buffers["_basic_codes"].data_ptr(), layout.weights.code_bytes,
                    buffers["_basic_scales_le"].data_ptr(), layout.weights.scale_bytes,
                    batch, layout.columns, layout.rows, output.data_ptr(), output.numel(),
                    self._scratch.data_ptr(), BASIC_SCRATCH_BYTES))
            if self._bias is not None:
                spec = layout.bias_stream
                owner._kernel_targets(library)
                require_basic_kernel_success(forward(self._ones.data_ptr(), batch,
                    buffers["_basic_bias_codes"].data_ptr(), spec.code_bytes,
                    buffers["_basic_bias_scales_le"].data_ptr(), spec.scale_bytes,
                    batch, 1, layout.rows, self._bias.data_ptr(), self._bias.numel(),
                    self._scratch.data_ptr(), BASIC_SCRATCH_BYTES))
                output.add_(self._bias.view(*leading, layout.rows))
                # Diagnostic finite checking uses the prepaid raw window, not
                # an unadmitted whole-output Boolean tensor.
                for start in range(0, output.numel() * 4, READ_WINDOW_BYTES):
                    block = owner._read_bytes(output, start, min(READ_WINDOW_BYTES, output.numel() * 4 - start))
                    if any(not math.isfinite(value) for (value,) in struct.iter_unpack("<f", block)):
                        raise ValueError("Basic bias addition exceeds finite F32 output")
            self.require()
            if operation=="forward":
                from .basic_cortical_inspection import observe_basic_output
                observe_basic_output(self,self._activity,output)
                self.require()
            return output
        finally:
            barrier.__exit__(None,None,None)
            self._computing = False
            try:
                if self._optional_projection is not None: self._optional_projection.close()
            finally:
                if promise is not None: promise.close()

    def forward(self): return self._compute("forward")

    def input_gradient(self): return self._compute("input-adjoint")

    def close(self):
        if self._closed: return
        if self._closing_call:
            raise RuntimeError("Basic source close callback cannot reenter its own retirement")
        from .basic_learning import basic_operational_read_barrier
        with basic_operational_read_barrier(self):return self._close_scoped()

    def _close_scoped(self):
        owner = self._identity()
        if self._computing or self._admitting or self._preparing or owner._releasing_outputs:
            raise RuntimeError("Basic source cannot close inside computation/admission/retirement callbacks")
        self._closing_call = True
        owner._phase = "read-closing"
        if not self._callbacks_closed and self._baseline is not None:
            try: self.require()
            except BaseException as error: self._integrity_error = error
        try:
            if self._optional_projection is not None: self._optional_projection.close()
            measured = owner.__dict__.get("_basic_measured_projection")
            if measured is not None: measured.settle()
            from .basic_liquid import require_cfc_source_retirement
            require_cfc_source_retirement(self)
            from .basic_ltc import require_ltc_source_retirement
            require_ltc_source_retirement(self)
            from .basic_router_runtime import require_router_source_retirement
            require_router_source_retirement(self)
            self._scratch, self._ones, self._bias, self._dense_activity = None, None, None, None
            self._workspace_bindings, self._ones_digest, self._dense_digest = None, None, None
            if self in _MATRIX_LOANS:
                from .basic_tables import _handoff_workspace_output
                _handoff_workspace_output(_MATRIX_LOANS, self)
            from .basic_learning import _OPERATIONAL_READS
            if self in _OPERATIONAL_READS:
                from .basic_tables import _retire
                _retire(self)
            elif self in _MATRIX_WORKSPACE_ATTEMPTS:
                from .basic_tables import _retire
                _retire(self)
            elif self._lease is not None:
                self._lease.release();self._lease=None
            if not self._callbacks_closed and self._baseline is not None:
                try: self.require()
                except BaseException as error:
                    if self._integrity_error is None: self._integrity_error = error
            self._callbacks_closed = True
            if self._pin is not None:
                self._pin.close()
                self._pin = None
            require_cfc_source_retirement(self)
            require_ltc_source_retirement(self)
            require_router_source_retirement(self)
            if self._extra_fence is not None:
                self._extra_fence.close()
                self._extra_fence = None
            from .basic_liquid import close_cfc_source_fence
            from .basic_ltc import close_ltc_source_fence
            from .basic_router_runtime import close_router_source_fence
            close_router_source_fence(self)
            close_ltc_source_fence(self)
            close_cfc_source_fence(self)
            if self._fence is not None:
                self._fence.close()
                self._fence = None
            self._activity, self._baseline = None, None
            _READ_GEOMETRIES.pop(self, None)
            _READ_PROJECTION_TARGETS.pop(self, None)
            _DENSE_ACTIVITY.pop(self, None)
            if self in _MATRIX_WORKSPACE_ATTEMPTS:
                from .basic_tables import _RAM_OWNERS
                _RAM_OWNERS.discard(self)
                _MATRIX_WORKSPACE_ATTEMPTS.discard(self)
            if self._learning_step is not None:
                from .basic_learning import require_basic_learning_step
                require_basic_learning_step(self._learning_step, owner)
                owner._active_source, owner._phase = None, "basic-learning"
            else:
                owner._active_source, owner._phase = None, "idle"
            self._closed = True
            from .basic_learning import retire_basic_operational_read
            retire_basic_operational_read(self)
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally:
            self._closing_call = False
        if self._integrity_error is not None: raise self._integrity_error

    def retry_cleanup(self): self.close()

    def __enter__(self): return self.require()

    def __exit__(self, _kind, error, _traceback):
        try: self.close()
        except BaseException as cleanup:
            if isinstance(error, InterruptedError) and getattr(error, "basic_cpu_worker_source", None) is self:
                error.basic_cpu_worker_cleanup_error = cleanup
                error.basic_cpu_worker_retirement_owner = self
                raise error from cleanup
            if error is not None: cleanup.operation_error = error
            raise


_MATRIX_LOAN_METHODS = tuple((cls, name, fn, code, id(code)) for cls, names in (
    (BasicPackedOwner, ("forward", "read_source", "_load_kernel", "_kernel_targets")),
    (BasicReadSource, ("_prepare_scoped", "_compute", "_close_scoped")))
    for name in names for fn in (getattr(cls, name),) for code in (fn.__code__,))
_MATRIX_BIAS_LOAN_METHODS = _MATRIX_LOAN_METHODS + tuple((cls, name, fn, code, id(code)) for cls, names in (
    (_Fence, ("__init__", "enter", "close")), (_ReadOnlyOriginals, ("__init__", "__torch_dispatch__")))
    for name in names for fn in (getattr(cls, name),) for code in (fn.__code__,))
_MATRIX_BIAS_ONES = torch.ones


def _matrix_loan_cpu(policy):
    if policy.__dict__.get("_basic_projection_device", "cpu") != "cpu":
        return False
    from .device_resources import DeviceResourceManager
    manager = policy.device_resources
    # Preserve measured routing and its original acquire/Stop boundaries on
    # potentially accelerated Auto and nonordinary regional configurations.
    if manager is not None and (type(manager) is not DeviceResourceManager
            or callable(manager.regional_execution_provider)
            or (manager.settings.get("regionalExecution") or {}).get("enabled") is True):
        return False
    return policy.__dict__.get("_cooperative_basic_projection_auto") is not True or (
        manager is not None and all(not row.get("enabled") or row.get("deviceId") == "ram:system"
            for row in manager.settings["allocations"]))


def _single_matrix_candidate(owner, activity):
    from .basic_tables import _TABLE_LOAN_TARGET, _table_loan_quiet
    layout = owner._layout
    if (not _TABLE_LOAN_TARGET or type(owner) is not BasicPackedOwner or type(activity) is not torch.Tensor
            or owner not in _MATRIX_KERNEL_ORIGINS
            or (not (single_geometry := _matrix_workspace_geometry(layout))
                and (layout.bias or (layout.rows, layout.columns) not in _MATRIX_PREFILL_WORKSPACE_LAYOUTS)
                and (layout.rows != 261 or layout.bias or layout.columns not in _MATRIX_VOCABULARY_WORKSPACE_LAYOUTS
                    or owner._owner_id != "decoder.language_head"))
            or _SINGLE_MATRIX.get() is not None or not _matrix_loan_cpu(owner._policy)
            or not _table_loan_quiet()):
        return False
    return (activity.device.type == "cpu" and activity.dtype == torch.float32
        and (activity.numel() == layout.columns and single_geometry or (not layout.bias and activity.ndim == 3
            and activity.shape[0] == 1 and activity.shape[-1] == layout.columns
            and ((activity.shape[1], layout.rows, layout.columns) in _MATRIX_PREFILL_WORKSPACE_GEOMETRIES
                or (layout.rows == 261 and (activity.shape[1], layout.columns) in _MATRIX_VOCABULARY_WORKSPACE_GEOMETRIES
                    and owner._owner_id == "decoder.language_head"))))
        and activity.is_contiguous())


def _matrix_workspace_geometry(layout):
    if layout.bias:
        return (layout.rows, layout.columns) in _MATRIX_BIAS_WORKSPACE_GEOMETRIES
    return ((layout.rows == 261 and 672 <= layout.columns <= 4096)
        or (layout.rows, layout.columns) in _MATRIX_WORKSPACE_GEOMETRIES)


def _stock_matrix_loan(source):
    from .basic_tables import _stock_workspace_loan
    owner = source._owner
    original = _MATRIX_KERNEL_ORIGINS.get(owner)
    if (_SINGLE_MATRIX.get() is not owner or original is None or owner._kernel is not original[0]
            or owner._kernel_bindings is not original[1] or _READ_PROJECTION_TARGETS.get(source) != "cpu"
            or not _matrix_loan_cpu(source.policy)):
        return False
    if not owner._layout.bias:
        return _stock_workspace_loan(source, _MATRIX_LOAN_METHODS)
    extra = source._extra_fence
    if torch.ones is not _MATRIX_BIAS_ONES or source._dense_activity is not None:
        return False
    if extra is not None:
        work = source._workspace_bindings
        if (type(extra) is not _Fence or type(extra.mode) is not _ReadOnlyOriginals or work is None
                or work[1][0] != "ones" or work[1][1] is None or id(source._ones) != work[1][1][0]
                or type(extra.mode.storages) is not frozenset or len(extra.mode.storages) != 1
                or work[1][1][1] not in extra.mode.storages):
            return False
    elif source._ones is not None:
        return False
    return _stock_workspace_loan(source, _MATRIX_BIAS_LOAN_METHODS, derivative_fence=extra, bias_ones=True)


def _prepay_matrix_output(source, amount, purpose):
    from .basic_tables import _prepay_workspace_output, _RAM_OWNERS
    batch, layout = source._geometry[1], source._owner._layout
    if source._operation != "forward" or source._learning_step is not None or source._lease is not None:
        return False
    if (layout.rows == 261 and not layout.bias and (batch, layout.columns) in _MATRIX_VOCABULARY_WORKSPACE_GEOMETRIES
            and source._owner._owner_id == "decoder.language_head"):
        if type(source._pin) is not _NativeCpuSourcePin or source._pin._owner.maps:
            return False
    elif batch != 1 and (layout.bias or (batch, layout.rows, layout.columns) not in _MATRIX_PREFILL_WORKSPACE_GEOMETRIES):
        return False
    if not _stock_matrix_loan(source):
        return False
    _MATRIX_WORKSPACE_ATTEMPTS.add(source)
    _RAM_OWNERS.add(source)
    if _prepay_workspace_output(_MATRIX_LOANS, source, amount,
            4 * batch * layout.rows + OUTPUT_CONTROL_BYTES, purpose):
        return True
    _MATRIX_WORKSPACE_ATTEMPTS.discard(source)
    _RAM_OWNERS.discard(source)
    return False


def _borrow_matrix_output(source, promise, amount):
    from .basic_tables import _borrow_workspace_output
    return _borrow_workspace_output(_MATRIX_LOANS, source, promise, amount, _BasicOutputStorage, _stock_matrix_loan)


__all__ = ["BasicPackedOwner", "BasicReadSource", "BasicSourceIntegrityError",
    "BasicOwnerCleanupPending", "READ_WINDOW_BYTES", "OWNER_CONTROL_BYTES"]

from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
