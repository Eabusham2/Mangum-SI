"""Explicit fresh native constructors producing Ultra authority directly.

The trusted source callable runs under a task-local native __new__ hook. Exact
native leaf classes are replaced before any legacy initializer is entered.
Packed signs come from a private CPU RNG in <=4096-element chunks; no complete
legacy state or floating learned matrix is made. A supplied page pool is used
directly and never silently replaced by a resident construction path.

Declared metadata, fixed-auxiliary and build-scratch envelopes are admitted
before the source callable. This is a trusted constructor contract, not generic
Python allocation containment. Publication audits the actual module closure
and adopts it into the existing UltraNativeFactoryResult/registry lifetime.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
import hashlib
import inspect
import math
import struct
import sys
import threading
from collections.abc import Mapping

import torch
from torch import nn

from . import model as native
from .spiking import STDPSynapses as NativeSTDPSynapses
from .vsa import NeuralSubstrate as NativeNeuralSubstrate
from .native_core_paging import NativePackedModuleMixin
from .native_projection_construction import native_projection_construction
from .ultra_connections import UltraConnectionMatrix
from .ultra_paged_connections import UltraPagePool, UltraPagedConnectionMatrix
from .ultra_temporal import ResourceHooks
from .ultra_torch import UltraTorchMatrixOwner, UltraPackedLinear, UltraPackedEmbedding
from . import ultra_torch_ops as ops
from .ultra_native_factory import (UltraNativeFactoryResult, OWNER_REGISTRY, REGISTRY_DOMAIN,
    RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY, _direct_substrate_owners)
from .ultra_native_cortical_ownership import (CORTICAL_REGISTRY, cortical_plan,
    CorticalRegionRetirement, CorticalControlRetirement)


RNG_CHUNK = 4096
_CONVS = {native.PackedAdaptiveBitConv1d: ops.UltraPackedConv1d,
    native.PackedAdaptiveBitConv2d: ops.UltraPackedConv2d,
    native.PackedAdaptiveBitConv3d: ops.UltraPackedConv3d,
    native.PackedAdaptiveBitConvTranspose1d: ops.UltraPackedConvTranspose1d,
    native.PackedAdaptiveBitConvTranspose2d: ops.UltraPackedConvTranspose2d,
    native.PackedAdaptiveBitConvTranspose3d: ops.UltraPackedConvTranspose3d}
_SUPPORTED = (native.PackedAdaptiveBitLinear, native.PackedAdaptiveTernaryEmbedding,
    *_CONVS, native.RMSNorm, native.PackedAdaptiveTernaryScalar)
# Capture exact public signatures before a diagnostic patches old initializers.
_SIGNATURES = {kind: inspect.signature(kind.__init__) for kind in _SUPPORTED}
_RECURRENCE_SIGNATURE = inspect.signature(NativeSTDPSynapses.__init__)
_SUBSTRATE_SIGNATURE = inspect.signature(NativeNeuralSubstrate.__init__)
_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks",
    "_state_dict_hooks", "_state_dict_pre_hooks", "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks")


class UltraNativeConstructionError(ValueError): pass


class UltraNativeConstructionCleanupError(RuntimeError):
    def __init__(self, count, *, committed, owner, result=None):
        self.pending_retirements, self.committed, self.retirement_owner = count, committed, owner
        if result is not None: self.result_owner = result
        super().__init__(f"Ultra direct construction retains {count} cleanup actions; committed={committed}")


class _Lease:
    def __init__(self, backend, lease): self.backend, self.lease, self.released = backend, lease, False
    def release(self):
        if self.released: return
        with self.backend._callback_phase(): self.lease.release()
        self.released = True


class _Resources:
    def __init__(self, backend, hooks): self.backend, self.hooks = backend, hooks
    def device_allocator(self):
        resolver = self.hooks.device_allocator
        if not callable(resolver):
            raise RuntimeError("Ultra native device execution requires its original main-granted resource binding")
        with self.backend._callback_phase():
            return resolver()
    def acquire(self, size, purpose):
        with self.backend._callback_phase(): lease = self.hooks.acquire(size, purpose)
        result = _Lease(self.backend, lease)
        if self.backend._publishing and getattr(self.backend, "_thread", None) == threading.get_ident():
            self.backend._publication_leases.append(result)
        return result


class _Action:
    def __init__(self, value, method): self.value, self.method = value, method
    def release(self): getattr(self.value, self.method)()


class _OwnerAction:
    def __init__(self, owner): self.owner = owner
    def release(self):
        self.owner.retry_retired_leases()
        self.owner.close()


class _RecurrenceAction:
    """Exact typed startup cleanup, including a failed trace allocation."""
    def __init__(self, owner): self.owner = owner
    def release(self):
        from .ultra_spiking import UltraSTDPSynapses
        owner = self.owner
        if type(owner) is not UltraSTDPSynapses: raise TypeError("recurrence cleanup type differs")
        metadata = vars(owner).get("_metadata")
        if metadata is None: return
        if {"pre_trace", "post_trace", "plasticity_events", "decay_cycles"} <= set(owner._buffers):
            owner.retry_cleanup(); owner.close(); return
        if owner._blocks or owner._next_layer: raise RuntimeError("partly initialized recurrence unexpectedly owns learned blocks")
        owner._buffers.clear()
        metadata.release(); owner._closed = True


class _SubstrateAction:
    def __init__(self, owner): self.owner = owner
    def release(self):
        from .ultra_substrate import UltraNeuralSubstrate
        if type(self.owner) is not UltraNeuralSubstrate: raise TypeError("substrate cleanup type differs")
        if "_metadata" not in vars(self.owner): return
        self.owner.retry_cleanup(); self.owner.close()


class _SnapshotRetirement:
    def __init__(self, value): self.value = value
    def release(self):
        from .ultra_paged_connections import release_snapshot_readers
        release_snapshot_readers(self.value)
        self.value = None


def _integer(value, label, minimum=1):
    try: result = int(value)
    except (TypeError, ValueError, OverflowError) as cause: raise UltraNativeConstructionError(label + " is invalid") from cause
    if not minimum <= result <= (1 << 63) - 1: raise UltraNativeConstructionError(label + " is out of range")
    return result


def _finite(value, label, *, positive=False, nonnegative=False, float32=False):
    try:
        result = float(value)
        if float32: result = struct.unpack("<f", struct.pack("<f", result))[0]
    except (ValueError, TypeError, OverflowError) as cause: raise UltraNativeConstructionError(label + " is invalid") from cause
    if not math.isfinite(result) or (positive and result <= 0) or (nonnegative and result < 0):
        raise UltraNativeConstructionError(label + " is out of range")
    return result


def _spatial(value, dimensions, label, minimum=0):
    if isinstance(value, int): result = (int(value),) * dimensions
    elif type(value) in (tuple, list) and len(value) == dimensions: result = tuple(_integer(item, label, minimum) for item in value)
    else: raise UltraNativeConstructionError(label + " has invalid spatial geometry")
    if any(item < minimum for item in result): raise UltraNativeConstructionError(label + " has invalid values")
    return result


def _bytes(rows, columns): return rows * sum((columns * bits + 7) // 8 for bits in (2, 5, 4))


class UltraNativeConstruction:
    """Reusable trusted backend; each successful publish advances private RNG."""
    def __init__(self, owner_id, *, seed=0, resources=None, executor=None, page_pool=None,
                 metadata_budget_bytes=1024 * 1024, auxiliary_budget_bytes=0, build_scratch_bytes=256 * 1024,
                 cancelled=None, private_rng_state=None):
        if type(owner_id) is not str or not owner_id or len(owner_id) > 128 or any(ord(c) < 32 for c in owner_id):
            raise UltraNativeConstructionError("direct constructor needs a stable owner namespace")
        if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64: raise UltraNativeConstructionError("private RNG seed is invalid")
        for value, minimum in ((metadata_budget_bytes, 8192), (auxiliary_budget_bytes, 0), (build_scratch_bytes, 65536)):
            if type(value) is not int or not minimum <= value <= (1 << 63) - 1: raise UltraNativeConstructionError("constructor envelope is invalid")
        if page_pool is not None and type(page_pool) is not UltraPagePool: raise UltraNativeConstructionError("page pool must be the explicit authorized UltraPagePool")
        if cancelled is not None and not callable(cancelled): raise TypeError("construction cancellation must be callable")
        self.owner_id, self.seed, self.executor, self.page_pool = owner_id, seed, executor, page_pool
        self.metadata_budget_bytes, self.auxiliary_budget_bytes, self.build_scratch_bytes = metadata_budget_bytes, auxiliary_budget_bytes, build_scratch_bytes
        self.cancelled, self._lock, self._callbacks = cancelled, threading.RLock(), threading.local()
        self._active, self._constructing, self._publishing, self._closed, self._closing = False, False, False, False, False
        self._retired, self._publication_leases, self._committed = deque(), [], (0, None)
        self.resources = _Resources(self, resources or ResourceHooks())
        self._backend_lease = self.resources.acquire(16384, "Ultra direct constructor namespace and private RNG")
        self._result = None
        if private_rng_state is not None:
            try:
                if (type(private_rng_state) is not torch.Tensor or private_rng_state.dtype != torch.uint8
                        or private_rng_state.device.type != "cpu" or private_rng_state.ndim != 1
                        or not 1 <= private_rng_state.numel() <= 65536):
                    raise UltraNativeConstructionError("private constructor RNG state needs a bounded owned CPU byte vector")
                generator = torch.Generator(device="cpu")
                generator.set_state(private_rng_state)
                self._committed = 0, generator.get_state().clone()
            except BaseException:
                self._retire(self._backend_lease); self._backend_lease = None
                self._cleanup(committed=False)
                raise

    @contextmanager
    def _callback_phase(self):
        if self._callback: raise RuntimeError("direct construction cannot recursively reenter resource callbacks")
        self._callbacks.active = True
        try:
            from .ultra_source_initialization import source_backend_callback
            with source_backend_callback(self): yield
        finally: self._callbacks.active = False

    @property
    def _callback(self): return getattr(self._callbacks, "active", False)

    def _check(self):
        if self.cancelled is not None:
            with self._callback_phase(): stopped = self.cancelled()
            if stopped: raise InterruptedError("direct Ultra construction cancelled before publication")

    @property
    def committed_counter(self): return self._committed[0]

    def private_rng_state(self):
        with self._lock:
            if self._closed or self._closing or self._active or self._callback or self._committed[1] is None:
                raise RuntimeError("private constructor RNG is unavailable before successful publication")
            return self._committed[1].clone()
    @property
    def pending_retirements(self): return len(self._retired)

    def _retire(self, value, method="release"):
        self._retired.append(_Action(value, method))

    def _cleanup(self, *, committed=False):
        while self._retired:
            try: self._retired[0].release()
            except BaseException as cause:
                raise UltraNativeConstructionCleanupError(len(self._retired), committed=committed,
                    owner=self, result=self._result if committed else None) from cause
            self._retired.popleft()

    def retry_cleanup(self):
        with self._lock:
            if self._active or self._callback: raise RuntimeError("cannot retry an active direct construction")
            self._cleanup(committed=self._result is not None)
            if self.page_pool is not None: self.page_pool.retry_cleanup()
            if self._closing and self._backend_lease is None: self._closed = True

    @contextmanager
    def scope(self):
        if self._active and getattr(self, "_thread", None) != threading.get_ident():
            raise RuntimeError("a direct constructor cannot cross its active source thread")
        with self._lock:
            if self._closed or self._closing or self._active or self._callback or self._retired:
                raise RuntimeError("direct constructor is closed, active or awaiting cleanup")
            self._active, self._thread = True, threading.get_ident()
            self._owners, self._records, self._temporary_matrices = [], [], []
            self._recurrences, self._recurrence_records = [], []
            self._substrates, self._substrate_records = [], []
            self._cortical_regions, self._cortical_controls, self._cortical_records = [], [], []
            self._building_cortex = False
            self._metadata, self._auxiliary, self._scratch, self._result = None, None, None, None
            self._work_counter, state = self._committed
            self._publication_leases = []
            try:
                self._metadata = self.resources.acquire(self.metadata_budget_bytes, "Ultra direct source metadata envelope")
                self._auxiliary = self.resources.acquire(self.auxiliary_budget_bytes + 512, "Ultra trusted fixed auxiliary envelope")
                self._scratch = self.resources.acquire(self.build_scratch_bytes, "Ultra direct source packed-build scratch envelope")
                self._generator = torch.Generator(device="cpu")
                if state is None: self._generator.manual_seed(self.seed)
                else: self._generator.set_state(state)
                self._check()
                with native_projection_construction(self):
                    yield self
                if self._result is None: raise UltraNativeConstructionError("direct construction scope must publish its actual module root")
            finally:
                committed = self._result is not None
                if not committed:
                    for region in reversed(self._cortical_regions): self._retired.append(CorticalRegionRetirement(region))
                    for owner in reversed(self._cortical_controls): self._retired.append(CorticalControlRetirement(owner))
                    for owner in reversed(self._substrates): self._retired.append(_SubstrateAction(owner))
                    for owner in reversed(self._recurrences): self._retired.append(_RecurrenceAction(owner))
                    for owner in reversed(self._owners): self._retired.append(_OwnerAction(owner))
                    for matrix in self._temporary_matrices:
                        if callable(getattr(matrix, "close", None)): self._retire(matrix, "close")
                    for lease in self._publication_leases: self._retire(lease)
                    if self._auxiliary is not None: self._retire(self._auxiliary)
                    if self._metadata is not None: self._retire(self._metadata)
                if self._scratch is not None: self._retire(self._scratch)
                self._active, self._constructing, self._publishing = False, False, False
                self._generator = None
                self._cleanup(committed=committed)
                if not committed and self.page_pool is not None: self.page_pool.collect()

    def build(self, source):
        if not callable(source): raise TypeError("direct Ultra source must be a trusted callable")
        with self.scope():
            root = source()
            result = self.publish(root)
        return result

    def _signs(self, rows, columns, *, level=None, padding_idx=None):
        total, offset = rows * columns, 0
        while offset < total:
            self._check()
            count = min(RNG_CHUNK, total - offset)
            block = None if level is not None else torch.randint(-1, 2, (count,), dtype=torch.int8,
                device="cpu", generator=self._generator)
            for index in range(count):
                value = level if block is None else int(block[index].item())
                yield 0 if padding_idx is not None and (offset + index) // columns == padding_idx else value
            offset += count

    def _matrix(self, rows, columns, *, level=None, padding_idx=None):
        signs = self._signs(rows, columns, level=level, padding_idx=padding_idx)
        if self.page_pool is not None:
            result = UltraPagedConnectionMatrix.from_values(self.page_pool, rows, columns, signs)
            self._temporary_matrices.append(result)
            return result
        return UltraConnectionMatrix.from_values(rows, columns, signs)

    def _spec(self, kind, arguments, keywords):
        try:
            bound = _SIGNATURES[kind].bind(None, *arguments, **keywords); bound.apply_defaults()
        except TypeError as cause: raise UltraNativeConstructionError("native constructor arguments differ from its exact signature") from cause
        values = dict(bound.arguments); values.pop("self")
        level, padding_idx, bias_columns, view = None, None, None, {}
        if kind is native.PackedAdaptiveBitLinear:
            columns, rows = _integer(values["in_features"], "input width"), _integer(values["out_features"], "output width")
            bias_columns = rows if bool(values["bias"]) else None
            scale = math.sqrt(3.0 / (rows + columns)) if values["scale"] is None else values["scale"]
        elif kind is native.PackedAdaptiveTernaryEmbedding:
            rows, columns = _integer(values["num_embeddings"], "embedding rows"), _integer(values["embedding_dim"], "embedding width")
            padding_idx = None if values["padding_idx"] is None else _integer(values["padding_idx"], "padding row", 0)
            if padding_idx is not None and padding_idx >= rows: raise UltraNativeConstructionError("embedding padding row is out of range")
            level = values["initial_level"]
            if level is not None and (isinstance(level, bool) or level not in (-1, 0, 1)):
                raise UltraNativeConstructionError("embedding initial level is invalid")
            level = None if level is None else int(level)
            scale, view = values["scale"], {"padding_idx": padding_idx}
        elif kind in _CONVS:
            dimensions, transposed = kind.dimensions, kind.transposed
            inputs, outputs, groups = (_integer(values[name], name) for name in ("in_channels", "out_channels", "groups"))
            if inputs % groups or outputs % groups: raise UltraNativeConstructionError("convolution groups do not divide channels")
            kernel = _spatial(values["kernel_size"], dimensions, "kernel", 1)
            stride = _spatial(values["stride"], dimensions, "stride", 1)
            dilation = _spatial(values["dilation"], dimensions, "dilation", 1)
            extra = _spatial(values.get("output_padding", values.get("_output_padding", 0)), dimensions, "output padding")
            padding = values["padding"]
            if type(padding) is str:
                if transposed or padding not in ("same", "valid") or (padding == "same" and any(value != 1 for value in stride)):
                    raise UltraNativeConstructionError("convolution padding string/stride is unsupported")
            else: padding = _spatial(padding, dimensions, "padding")
            mode = values["padding_mode"]
            if mode not in ("zeros", "reflect", "replicate", "circular") or (transposed and mode != "zeros"):
                raise UltraNativeConstructionError("convolution padding mode is invalid")
            if (transposed and any(value >= max(step, rate) for value, step, rate in zip(extra, stride, dilation))) or (not transposed and any(extra)):
                raise UltraNativeConstructionError("convolution output padding is invalid")
            count = math.prod(kernel)
            rows, columns = (outputs * count, inputs // groups) if transposed else (outputs, (inputs // groups) * count)
            bias_columns = outputs if bool(values["bias"]) else None
            scale = math.sqrt(3.0 / (rows + columns)) if values["scale"] is None else values["scale"]
            view = dict(in_channels=inputs, out_channels=outputs, kernel_size=kernel, stride=stride, padding=padding,
                dilation=dilation, groups=groups, padding_mode=mode, output_padding=extra)
        elif kind is native.RMSNorm:
            rows, columns, level, scale = 1, _integer(values["dimensions"], "RMS width"), 0, 0.125
            values["online_learning_rate"] = 1.0
            view = {"eps": _finite(values["eps"], "RMS epsilon", positive=True)}
        else:
            rows, columns, level, scale = 1, _integer(values["digits"], "scalar digits"), 0, values["digit_scale"]
            values["online_learning_rate"] = 1.0
            view = {"base": _finite(values["base"], "scalar base")}
        rate = _finite(values["online_learning_rate"], "learning rate", nonnegative=True, float32=True)
        scale = _finite(scale, "projection scale", positive=True, float32=True)
        return rows, columns, bias_columns, level, padding_idx, scale, rate, view

    def construct(self, native_type, arguments, keywords):
        if self._active and self._thread != threading.get_ident(): raise RuntimeError("direct constructor belongs to another thread")
        with self._lock:
            if (not self._active or self._thread != threading.get_ident() or self._callback or self._constructing
                    or self._publishing or self._result is not None):
                raise RuntimeError("direct constructor is unavailable or recursively reentered")
            if native_type not in _SUPPORTED: raise UltraNativeConstructionError("unsupported exact native constructor type")
            self._constructing = True
            matrix = bias = owner = lease = None
            try:
                rows, columns, bias_width, level, padding, scale, rate, view = self._spec(native_type, arguments, keywords)
                packed = _bytes(rows, columns) + (0 if bias_width is None else _bytes(1, bias_width))
                lease = self.resources.acquire(65536 + (3 * packed if self.page_pool is None else 0), "Ultra direct bounded packed leaf build")
                matrix = self._matrix(rows, columns, level=level, padding_idx=padding)
                bias = None if bias_width is None else self._matrix(1, bias_width, level=0)
                digest = hashlib.sha256((self.owner_id + "\x00" + str(self._work_counter)).encode()).hexdigest()
                owner = UltraTorchMatrixOwner("ultra-direct:" + digest, matrix, bias=bias, scale=scale,
                    learning_rate=rate, executor=self.executor, resources=self.resources, paged_state_pool=self.page_pool)
                self._owners.append(owner); self._work_counter += 1
                if native_type is native.PackedAdaptiveBitLinear: result = UltraPackedLinear(owner)
                elif native_type is native.PackedAdaptiveTernaryEmbedding: result = UltraPackedEmbedding(owner, **view)
                elif native_type in _CONVS: result = _CONVS[native_type](owner, **view)
                elif native_type is native.RMSNorm: result = ops.UltraRMSNorm(owner, **view)
                else: result = ops.UltraPackedScalar(owner, **view)
                self._records.append({"sourceType": native_type.__name__, "targetType": type(result).__name__,
                    "ownerId": owner.owner_id, "shape": matrix.shape, "biasShape": None if bias is None else bias.shape,
                    "initialSignature": owner.generation_signature()[:-1]})
                return result
            except BaseException as error:
                abandoned = getattr(error, "result_owner", None)
                if abandoned is not None and callable(getattr(abandoned, "close", None)): self._retire(abandoned, "close")
                cleanup_owner = getattr(error, "retirement_owner", None)
                if isinstance(cleanup_owner, UltraTorchMatrixOwner): self._retired.append(_OwnerAction(cleanup_owner))
                raise
            finally:
                failure = None
                for value in (matrix, bias):
                    if value is not None and callable(getattr(value, "close", None)):
                        try: value.close()
                        except BaseException as error:
                            self._retire(value, "close"); failure = failure or error
                if lease is not None:
                    try: lease.release()
                    except BaseException as error:
                        self._retire(lease); failure = failure or error
                self._constructing = False
                if failure is not None:
                    raise UltraNativeConstructionCleanupError(len(self._retired), committed=False, owner=self) from failure

    def initialize_fresh_projection(self, view, *, level=None, row_values=None):
        """Trusted source initialization of one unpublished backend-owned leaf.

        Constant levels and one explicit bounded row are encoded directly into
        the same26-level packed authority/pool. Bias is separate and untouched.
        No learned/adopted/external owner can be reset by this constructor API.
        """
        from .ultra_paged_connections import release_snapshot_readers
        with self._lock:
            if (not self._active or self._thread != threading.get_ident() or self._callback or self._constructing
                    or self._publishing or self._result is not None):
                raise RuntimeError("fresh projection initialization requires its active unpublished source scope")
            if type(view) not in (UltraPackedLinear, UltraPackedEmbedding):
                raise UltraNativeConstructionError("fresh initialization requires an exact linear or embedding view")
            owner = view.owner
            records = [record for record in self._records if record["ownerId"] == owner.owner_id]
            if (type(owner) is not UltraTorchMatrixOwner or not any(owner is candidate for candidate in self._owners)
                    or len(records) != 1 or owner.revision != 0
                    or owner.generation_signature()[:-1] != records[0]["initialSignature"]):
                raise UltraNativeConstructionError("projection is external, learned or changed outside its fresh initializer")
            if (level is None) == (row_values is None):
                raise UltraNativeConstructionError("choose one constant packed level or one bounded row")
            if level is not None and (type(level) is not int or not -26 <= level <= 26):
                raise UltraNativeConstructionError("initial packed level must be an integer between-26and26")
            rows, columns = owner.matrix.shape
            if row_values is not None and (rows != 1 or type(row_values) not in (tuple, list, torch.Tensor)):
                raise UltraNativeConstructionError("explicit initialization values must be one actual output row")
            if type(row_values) is torch.Tensor and (tuple(row_values.shape) not in ((columns,), (1, columns))
                    or row_values.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)):
                raise UltraNativeConstructionError("initial row must contain exactly the declared integer packed levels")
            if type(row_values) in (tuple, list) and len(row_values) != columns:
                raise UltraNativeConstructionError("initial row length differs from the packed projection")
            self._constructing = True
            matrix, scratch, original, state = None, None, None, None
            try:
                with owner._lock:
                    with owner._mutation("fresh-source-initialization") as capability:
                        size = 65536 + columns * 16 + (3 * owner.matrix.packed_authoritative_bytes if self.page_pool is None else 0)
                        scratch = self.resources.acquire(size, "Ultra bounded unpublished packed initialization")
                        values = None
                        if row_values is not None:
                            values = tuple(int(item) for item in row_values.detach().reshape(-1).cpu()) if type(row_values) is torch.Tensor else tuple(row_values)
                            if any(type(item) is not int or not -26 <= item <= 26 for item in values):
                                raise UltraNativeConstructionError("initial row contains a noninteger or out-of-range packed level")
                        count = rows * columns
                        def levels():
                            if values is not None: yield from values
                            else:
                                for _index in range(count): yield level
                        signs = ((value > 0) - (value < 0) for value in levels())
                        strengths = (max(1, abs(value)) for value in levels())
                        matrix = (UltraConnectionMatrix.from_values(rows, columns, signs, strengths) if self.page_pool is None else
                            UltraPagedConnectionMatrix.from_values(self.page_pool, rows, columns, signs, strengths))
                        original = owner._extra_state_in_phase(capability=capability)
                        state = dict(original); state["matrix"] = matrix.snapshot()
                    owner.set_extra_state(state)
                    records[0]["initialSignature"] = owner.generation_signature()[:-1]
                    records[0]["explicitFreshInitialization"] = "constant" if values is None else "bounded-row"
            finally:
                failure = None
                try: release_snapshot_readers((original, state))
                except BaseException as error:
                    self._retire(_SnapshotRetirement((original, state))); failure = error
                if matrix is not None and callable(getattr(matrix, "close", None)):
                    try: matrix.close()
                    except BaseException as error: self._retire(matrix, "close"); failure = failure or error
                if scratch is not None:
                    try: scratch.release()
                    except BaseException as error: self._retire(scratch); failure = failure or error
                self._constructing = False
                if failure is not None:
                    raise UltraNativeConstructionCleanupError(len(self._retired), committed=False, owner=self) from failure

    def _audit(self, root, domain=None):
        if not isinstance(root, nn.Module): raise UltraNativeConstructionError("published root is not an actual module tree")
        from .ultra_spiking import UltraSTDPSynapses
        from .ultra_substrate import UltraNeuralSubstrate
        from .ultra_torch_cortex import UltraCorticalControlOwner
        nodes, aliases, visiting, tensors, owners, recurrences, substrates, metadata_seen = {}, [], set(), {}, {}, {}, {}, set()
        metadata = 8192
        def inspect_value(value):
            nonlocal metadata
            if id(value) in metadata_seen: return
            metadata_seen.add(id(value))
            # These exact host handles already own their own quota/lifetime.
            # Walking back through them would visit the constructor journal
            # and closed temporary paged matrices, not new model authority.
            if value is self or value is self.resources or value is self.page_pool:
                return
            if isinstance(value, NativeNeuralSubstrate) or getattr(value, "_ultra_native_substrate", False):
                if type(value) is not UltraNeuralSubstrate or id(value) not in substrates:
                    raise UltraNativeConstructionError("foreign, nested-only or unmapped substrate learned owner")
                return
            if isinstance(value, nn.Module):
                if id(value) not in nodes: raise UltraNativeConstructionError("unregistered or consumed module alias escapes the actual tree")
                return
            if isinstance(value, torch.Tensor):
                if (isinstance(value, nn.Parameter) or value.layout != torch.strided or value.is_meta or not value.is_contiguous()
                        or value.requires_grad or value.grad_fn is not None):
                    raise UltraNativeConstructionError("unmapped learned/gradient/noncontiguous auxiliary Tensor")
                key = (str(value.device), value.untyped_storage()._cdata)
                tensors[id(value)] = (key, value, value.untyped_storage().nbytes())
                return
            metadata += sys.getsizeof(value)
            if metadata > self.metadata_budget_bytes: raise UltraNativeConstructionError("actual source metadata exceeds declared envelope")
            if isinstance(value, Mapping):
                for key, item in value.items(): inspect_value(key); inspect_value(item)
            elif isinstance(value, (tuple, list, set, frozenset)):
                for item in value: inspect_value(item)
            elif is_dataclass(value) and not isinstance(value, type):
                for field in fields(value): inspect_value(getattr(value, field.name))
            elif inspect.isfunction(value):
                for cell in value.__closure__ or ():
                    try: captured = cell.cell_contents
                    except ValueError: continue
                    inspect_value(captured)
                inspect_value(value.__defaults__)
                inspect_value(value.__kwdefaults__)
            elif hasattr(value, "__dict__") and not callable(value): inspect_value(vars(value))
        def visit(module, path):
            nonlocal metadata
            if id(module) in visiting: raise UltraNativeConstructionError("cyclic module closure is unsupported")
            if id(module) in nodes: aliases.append((path, nodes[id(module)][1])); return
            visiting.add(id(module)); nodes[id(module)] = module, path; metadata += 2048
            if any(getattr(module, name, {}) for name in _HOOKS) or "forward" in module.__dict__:
                raise UltraNativeConstructionError("custom module hooks/instance forwards need explicit constructor mapping")
            if any(value is not None for value in module._parameters.values()): raise UltraNativeConstructionError("dense learned Parameters are not Ultra packed authority")
            if isinstance(module, (NativePackedModuleMixin, NativeSTDPSynapses)) or isinstance(module, _SUPPORTED) or getattr(module, "ternary_eligible", False):
                raise UltraNativeConstructionError("legacy or unsupported eligible leaf escaped direct construction")
            if isinstance(module, UltraTorchMatrixOwner):
                if type(module) is not UltraTorchMatrixOwner or module not in self._owners: raise UltraNativeConstructionError("foreign/unsupported owner in direct tree")
                if set(module._buffers) != {"_autograd_trigger"} or module._modules or module.resources is not self.resources:
                    raise UltraNativeConstructionError("constructed owner has unmapped buffers/modules/resources")
                if self.page_pool is not None:
                    if type(module.matrix) is not UltraPagedConnectionMatrix or module.matrix.pool is not self.page_pool or module.activity_state_format != "paged-integer-v3":
                        raise UltraNativeConstructionError("requested page pool was not used by the constructed owner")
                elif type(module.matrix) is not UltraConnectionMatrix or module.activity_state_format != "resident-int16-v2":
                    raise UltraNativeConstructionError("resident constructor did not retain its exact representation")
                owners[id(module)] = module
            if isinstance(module, UltraSTDPSynapses) or getattr(module, "_ultra_native_recurrence", False):
                if (type(module) is not UltraSTDPSynapses or module not in self._recurrences or module.resources is not self.resources
                        or module.pool is not self.page_pool or module._modules
                        or set(module._buffers) != {"pre_trace", "post_trace", "plasticity_events", "decay_cycles"}):
                    raise UltraNativeConstructionError("foreign or unmapped recurrent learned authority")
                recurrences[id(module)] = module
            if isinstance(module, UltraCorticalControlOwner) or getattr(module, "_ultra_cortical_authority", False):
                if (type(module) is not UltraCorticalControlOwner or module not in self._cortical_controls or
                        module.resources is not self.resources or module._closed or module._active_wave is not None or
                        module._readers or module._mutation_phase is not None or module.pending_retirements or
                        set(module._buffers) != {"_autograd_trigger"}):
                    raise UltraNativeConstructionError("foreign or unowned cortical learned controls")
            existing = module.__dict__.get(REGISTRY_DOMAIN)
            if existing is not None and existing is not domain: raise UltraNativeConstructionError("module already belongs to another registry lifetime")
            for substrate in _direct_substrate_owners(module):
                if substrate not in self._substrates or substrate.resources is not self.resources or substrate._closed:
                    raise UltraNativeConstructionError("foreign substrate allocation scope in direct tree")
                substrates[id(substrate)] = substrate
            for name, child in module._modules.items():
                if child is not None: visit(child, path + "." + name if path else name)
            visiting.remove(id(module))
        visit(root, "")
        cortical_plan(root, self._cortical_regions)
        if ((not owners and not recurrences and not substrates) or set(owners) != {id(owner) for owner in self._owners}
                or set(recurrences) != {id(owner) for owner in self._recurrences}
                or set(substrates) != {id(owner) for owner in self._substrates}):
            raise UltraNativeConstructionError("all and only constructed owners must be used by the published closure")
        for module, _path in nodes.values():
            if type(module) in (UltraTorchMatrixOwner, UltraSTDPSynapses, UltraCorticalControlOwner): continue  # Separately admitted learned payload/activity.
            for name, value in module.__dict__.items():
                if name not in ("_modules", OWNER_REGISTRY, REGISTRY_DOMAIN, RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY, CORTICAL_REGISTRY): inspect_value(value)
        for owner, record in zip(self._owners, self._records):
            if owner.generation_signature()[:-1] != record["initialSignature"]: raise UltraNativeConstructionError("constructed authority changed before publication")
        for owner, record in zip(self._recurrences, self._recurrence_records):
            buffers = tuple((name, id(value), int(value._version), tuple(value.shape), str(value.dtype)) for name, value in owner._buffers.items())
            if owner.generation_signature() != record["signature"] or buffers != record["buffers"]:
                raise UltraNativeConstructionError("recurrent authority/activity changed before publication")
        for owner, record in zip(self._substrates, self._substrate_records):
            if owner.generation_signature() != record["signature"]:
                raise UltraNativeConstructionError("substrate authority/activity changed before publication")
        for region, record in zip(self._cortical_regions, self._cortical_records):
            if self._cortical_boundary(region) != record["boundary"]:
                raise UltraNativeConstructionError("cortical controls/activity changed before publication")
        storages = {}
        for key, value, size in tensors.values(): storages[key] = max(size, storages.get(key, 0))
        auxiliary = sum(storages.values())
        if auxiliary > self.auxiliary_budget_bytes or metadata > self.metadata_budget_bytes:
            raise UltraNativeConstructionError("actual fixed auxiliary/metadata exceeds declared constructor envelope")
        graph = tuple((identity, tuple((name, id(child)) for name, child in module._modules.items()),
            tuple((name, id(value)) for name, value in vars(module).items() if type(value) is UltraNeuralSubstrate))
            for identity, (module, _path) in nodes.items())
        tensor_boundary = tuple((identity, int(value._version), tuple(value.shape), tuple(value.stride()), str(value.dtype), str(value.device))
            for identity, (_key, value, _size) in tensors.items())
        return nodes, tuple(owners.values()), tuple(aliases), auxiliary, metadata, (graph, tensor_boundary), tuple(recurrences.values()), tuple(substrates.values())

    @staticmethod
    def _cortical_boundary(region):
        control = region.control_owner
        with control._lock:
            digest = hashlib.sha256()
            for collection in (control.codes, control.remainders):
                for role in sorted(collection):
                    for family, values in sorted(collection[role].items()):
                        digest.update((role + "\0" + family + "\0").encode())
                        view = memoryview(values).cast("B")
                        for start in range(0, len(view), 4096): digest.update(view[start:start + 4096])
            return (region.signature(), digest.hexdigest(), region.width, control.width, control.owner_id,
                control.seed, id(control._resident_lease), control.learning_rate, region.best_pick_enabled,
                id(region._view_lease), tuple(sorted(key for key in vars(region) if key not in
                    (OWNER_REGISTRY, REGISTRY_DOMAIN, RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY, CORTICAL_REGISTRY))),
                tuple(id(cursor) for cursor in region._cursors),
                tuple(region._scopes), region._active_wave,
                tuple((name, id(value), int(value._version)) for name, value in control._buffers.items()))

    def construct_cortical_region(self, width, *, control_learning_rate=.04, best_pick_enabled=True):
        """Build36 role projections and separately journal their learned controls.

        The core applies its single sum normalization; supplied owners use
        scale1. This is available only inside the explicit Ultra source scope.
        """
        from .ultra_torch_cortex import UltraTorchCorticalRegion, UltraCorticalControlOwner, CORTICAL_ROLES
        with self._lock:
            if (not self._active or self._thread != threading.get_ident() or self._callback or self._constructing or
                    self._publishing or self._result is not None or self._building_cortex):
                raise RuntimeError("cortical constructor is unavailable or recursively reentered")
            width = _integer(width, "cortical width")
            if type(best_pick_enabled) is not bool: raise UltraNativeConstructionError("Best Pick enablement must be boolean")
            rate = _finite(control_learning_rate, "cortical control learning rate", nonnegative=True)
            if rate > 1: raise UltraNativeConstructionError("cortical control learning rate exceeds1")
            self._building_cortex = True
            try:
                projections = {}
                for source in CORTICAL_ROLES:
                    for target in CORTICAL_ROLES:
                        view = self.construct(native.PackedAdaptiveBitLinear, (width, width), {"scale": 1.0})
                        projections[source, target] = view.owner
                self._constructing = True
                identifier = "ultra-direct-cortex:" + hashlib.sha256(
                    (self.owner_id + "\0cortex\0" + str(self._work_counter)).encode()).hexdigest()
                seed = int(torch.randint(0, 1 << 31, (1,), generator=self._generator).item())
                control = object.__new__(UltraCorticalControlOwner)
                self._cortical_controls.append(control)
                UltraCorticalControlOwner.__init__(control, identifier + ":controls", width,
                    resources=self.resources, seed=seed, learning_rate=rate)
                region = UltraTorchCorticalRegion(identifier, projections, resources=self.resources,
                    seed=seed, control_learning_rate=rate, best_pick_enabled=best_pick_enabled, control_owner=control,
                    coordination_enabled=True, coordination_workers=max(1, min(6, torch.get_num_threads())))
                self._cortical_regions.append(region)
                self._cortical_records.append({"ownerId": identifier, "width": width,
                    "boundary": self._cortical_boundary(region)})
                self._work_counter += 1
                return region
            finally:
                self._constructing = self._building_cortex = False

    def construct_substrate(self, native_type, arguments, keywords):
        if self._active and self._thread != threading.get_ident(): raise RuntimeError("substrate constructor belongs to another thread")
        with self._lock:
            if not self._active or self._callback or self._constructing or self._publishing or self._result is not None:
                raise RuntimeError("direct substrate construction is unavailable/reentered")
            if native_type is not NativeNeuralSubstrate: raise UltraNativeConstructionError("unsupported native substrate type")
            self._constructing = True
            try:
                bound = _SUBSTRATE_SIGNATURE.bind(None, *arguments, **keywords); bound.apply_defaults()
                values = dict(bound.arguments); values.pop("self")
                from .ultra_substrate import UltraNeuralSubstrate
                digest = hashlib.sha256((self.owner_id + "\x00substrate\x00" + str(self._work_counter)).encode()).hexdigest()
                owner = object.__new__(UltraNeuralSubstrate); self._substrates.append(owner)
                UltraNeuralSubstrate.__init__(owner, **values, owner_id="ultra-direct-substrate:" + digest,
                    resources=self.resources, pool=self.page_pool)
                self._work_counter += 1
                self._substrate_records.append(dict(ownerId=owner.owner_id, sourceType=native_type.__name__,
                    dimensions=owner.space.dimensions, strengthLevels=26, signature=owner.generation_signature()))
                return owner
            finally: self._constructing = False

    def construct_recurrence(self, native_type, arguments, keywords):
        """One exact STDP learned-owner mapping; never a generic closable hook."""
        if self._active and self._thread != threading.get_ident(): raise RuntimeError("recurrence constructor belongs to another thread")
        with self._lock:
            if (not self._active or self._callback or self._constructing or self._publishing or self._result is not None):
                raise RuntimeError("direct recurrence construction is unavailable/reentered")
            if native_type is not NativeSTDPSynapses: raise UltraNativeConstructionError("unsupported exact recurrent constructor")
            try:
                bound = _RECURRENCE_SIGNATURE.bind(None, *arguments, **keywords); bound.apply_defaults()
            except TypeError as cause: raise UltraNativeConstructionError("recurrent constructor arguments differ") from cause
            values = dict(bound.arguments); values.pop("self")
            pre, post = values.pop("pre_neurons"), values.pop("post_neurons")
            if any(type(value) is not int or value < 1 for value in (pre, post)):
                raise UltraNativeConstructionError("recurrent geometry must be exact positive integers")
            if _finite(values.pop("weight_limit"), "native recurrence weight limit") != 1.0:
                raise UltraNativeConstructionError("a custom legacy weight limit needs an explicit Ultra26 policy decision")
            self._constructing = True
            try:
                from .ultra_spiking import UltraSTDPSynapses
                digest = hashlib.sha256((self.owner_id + "\x00recurrence\x00" + str(self._work_counter)).encode()).hexdigest()
                owner = UltraSTDPSynapses.__new__(UltraSTDPSynapses)
                self._recurrences.append(owner)
                UltraSTDPSynapses.__init__(owner, pre, post, owner_id="ultra-direct-recurrence:" + digest,
                    resources=self.resources, pool=self.page_pool, **values)
                self._work_counter += 1
                self._recurrence_records.append({"ownerId": owner.owner_id, "sourceType": native_type.__name__,
                    "targetType": "UltraSTDPSynapses", "shape": (post, pre), "signature": owner.generation_signature(),
                    "buffers": tuple((name, id(value), int(value._version), tuple(value.shape), str(value.dtype))
                        for name, value in owner._buffers.items())})
                return owner
            finally: self._constructing = False

    def publish(self, root):
        if self._active and self._thread != threading.get_ident(): raise RuntimeError("direct publication belongs to another thread")
        with self._lock:
            if (not self._active or self._thread != threading.get_ident() or self._callback or self._constructing
                    or self._publishing or self._result is not None): raise RuntimeError("direct publication is unavailable/reentered")
            self._publishing = True
            result = None
            try:
                self._check()
                nodes, owners, aliases, auxiliary, metadata, boundary, recurrences, substrates = self._audit(root)
                rng = self._generator.get_state()
                receipt = {"format": "omni-ultra-native-direct-construction", "version": 1, "owner": self.owner_id,
                    "directPackedInitialization": True, "legacySourceTreeCreated": False, "fullFloatLearnedMatrixCreated": False,
                    "privateCpuRng": True, "rngChunkElements": RNG_CHUNK,
                    "converted": tuple({key: value for key, value in record.items() if key != "initialSignature"} for record in self._records),
                    "moduleAliases": aliases, "uniquePackedOwners": len(owners), "actualAuxiliaryBufferBytes": auxiliary,
                    "actualMetadataEstimateBytes": metadata, "declaredAuxiliaryEnvelopeBytes": self.auxiliary_budget_bytes,
                    "declaredMetadataEnvelopeBytes": self.metadata_budget_bytes, "trustedSourceAllocationContract": True,
                    "genericPythonAllocationContainment": False, "pagePoolProvided": self.page_pool is not None,
                    "ownerRegistryAttribute": OWNER_REGISTRY, "freshTreePublished": True, "sourceTreeChanged": False,
                    "nativeRuntimeIntegrationComplete": False, "processRssMeasured": False}
                if recurrences:
                    receipt.update(recurrentOwners=tuple({key: value for key, value in record.items() if key not in ("signature", "buffers")}
                        for record in self._recurrence_records), recurrenceLifetimeVerified=True,
                        projectionOnlyCheckpointOmitsRecurrence=True, completeHostNeuralCheckpointVerified=False)
                if substrates:
                    receipt.update(substrateOwners=tuple({key: value for key, value in record.items() if key != "signature"}
                        for record in self._substrate_records), substrateLifetimeVerified=True,
                        projectionOnlyCheckpointOmitsSubstrate=True, completeHostNeuralCheckpointVerified=False)
                if self._cortical_regions:
                    receipt.update(corticalRegions=tuple({key: value for key, value in record.items() if key != "boundary"}
                        for record in self._cortical_records), corticalLifetimeVerified=True,
                        projectionOnlyCheckpointOmitsCortex=True, completeHostNeuralCheckpointVerified=False)
                result = UltraNativeFactoryResult(root, owners, receipt, (self._auxiliary,), self._metadata,
                    auxiliary, self.metadata_budget_bytes, recurrence_owners=recurrences, substrate_owners=substrates,
                    cortical_regions=tuple(self._cortical_regions))
                if self._audit(root, domain=result.registry_domain)[5] != boundary:
                    raise UltraNativeConstructionError("source closure/auxiliary changed during domain admission")
                self._check()
                # Callback-free single-authority publication of private RNG/counter.
                self._committed = self._work_counter, rng
                self._result = result
                self._metadata = self._auxiliary = None
                self._publication_leases = []
                return result
            except BaseException:
                if result is not None: self._retire(result, "close")
                raise
            finally: self._publishing = False

    def close(self):
        if self._active and self._thread != threading.get_ident(): raise RuntimeError("cannot close another active source thread")
        with self._lock:
            if self._closed: return
            if self._active or self._callback: raise RuntimeError("cannot close an active direct constructor")
            self._closing = True
            self._cleanup(committed=self._result is not None)
            self._committed = self._committed[0], None
            if self._backend_lease is not None:
                self._retire(self._backend_lease); self._backend_lease = None
            self._cleanup(committed=self._result is not None)
            self._closed = True

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


def current_ultra_native_construction():
    """Trusted exact backend on its own active source thread, otherwise None."""
    from .native_projection_construction import _FACTORY
    value = _FACTORY.get()
    return value if (type(value) is UltraNativeConstruction and value._active
        and value._thread == threading.get_ident()) else None


# Capture the stock wrapper before scoped plugins can modify construction.
# CPU decode proves these definitions without audited live __code__ access.
_CPU_PAGED_TILE_TYPES = _Resources, _Lease, UltraNativeConstruction
_CPU_PAGED_TILE_WRAPPER = tuple((owner, name, fn, code, id(code), default, None if default is None else id(default),
        keyword, None if keyword is None else id(keyword)) for owner, names in (
    (_Resources, ("acquire", "device_allocator")), (_Lease, ("release",)),
    (UltraNativeConstruction, ("_callback_phase",)))
    for name in names for fn in (getattr(owner, name),)
    for code, default, keyword in ((fn.__code__, fn.__defaults__, fn.__kwdefaults__),))
_CPU_PAGED_TILE_BODY = UltraNativeConstruction._callback_phase.__wrapped__
_CPU_PAGED_TILE_BODY_CODE = _CPU_PAGED_TILE_BODY.__code__
