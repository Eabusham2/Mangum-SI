"""Opt-in Torch operators over one packed26 owner, never a float weight master.

The registered module closure is a versioned ``extra_state`` containing the
actual UltraConnectionMatrix byte streams and compact int16 local eligibility.
The only floating buffer is a nonpersistent scalar autograd trigger. Forward is
read-only. Backward uses immutable forward contacts for its exact input adjoint
and transactionally applies local loss-gradient credit to the current contacts.

CPU reference and explicitly injected ABI2 executors share bounded projection
and batch tiling. MPS dispatch reads the same packed26 bytes in actual shaders,
using the main-granted device allocator for outputs and device intermediates;
unsupported accelerator paths refuse rather than simulate GPU execution.
Caller-owned inputs and surrounding runtime activity remain that runtime's RCC
responsibility. Adapter scratch and graph-pinned old packed bytes are admitted
here. This module never constructs a brain or changes legacy operators/ABI1.
"""
from __future__ import annotations

from array import array
from collections import deque
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import gc
import math
from numbers import Real
import struct
import sys
import threading
from types import BuiltinFunctionType
from typing import Mapping

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from . import jsonl_span_runtime as _tile_runtime, trusted_backend_extensions as _tile_extension
from . import ultra_native_kernel as _tile_kernel
from .acceleration import acceleration_enabled
from .ultra_cpu_paged_tile import _MEASURED_EMPTY_B1_PROJECTIONS, maybe_paged_cpu_repeat_count, maybe_paged_cpu_tile
from .ultra_connections import UltraConnectionMatrix, UltraConnectionUpdate, UltraEligibility, UltraParallelContacts, UltraContact
from .ultra_connections import _COLD_RUNTIME as _REPEAT_COUNT_RUNTIME, _quiet_resident_projection_repeat_count
from .ultra_native_kernel import MAX_INVOCATION_VECTOR_ELEMENTS, UltraProjectionExecutor
from .ultra_paged_connections import UltraPagedConnectionMatrix as _REPEAT_COUNT_PAGED_MATRIX
from .ultra_temporal import ResourceHooks, UltraTemporalCleanupError, UltraTemporalPause


FORMAT = "omni-ultra-torch-packed-owner"
VERSION = 2
from .ultra_torch_layout import ROW_TILE as _ROW_TILE, COLUMN_TILE as _COLUMN_TILE, BATCH_TILE as _BATCH_TILE
_CREDIT_UNIT = 1024
_COUNTER_MAX = (1 << 63) - 1
_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
_FIELDS = {"format", "version", "owner_id", "matrix", "eligibility", "bias", "bias_eligibility",
           "scale", "learning_rate", "revision", "row_stability", "bias_row_stability",
           "stability_strength", "pending_stability_events"}

if array("h").itemsize != 2:
    raise RuntimeError("Ultra Torch requires two-byte integer eligibility storage")

_REPEAT_COUNT_PROFILE, _REPEAT_COUNT_TRACE = _tile_runtime.PROFILE, _tile_runtime.TRACE
_repeat_count_profile, _repeat_count_trace = _tile_runtime.profile, _tile_runtime.trace
_REPEAT_COUNT_SUM, _REPEAT_COUNT_TYPE = sum, type
_REPEAT_COUNT_PROOF = (_quiet_resident_projection_repeat_count, id(_quiet_resident_projection_repeat_count.__code__))
_EMPTY_REPEAT_TILE = maybe_paged_cpu_tile
_EMPTY_REPEAT_TILE_CODE = _EMPTY_REPEAT_TILE.__code__
_EMPTY_REPEAT_TILE_ID = id(_EMPTY_REPEAT_TILE_CODE)
# Qualified short forward prefills use the same staging envelope as B1.
_MEASURED_PAGED_CPU_PREFILL = 9
_MEASURED_PAGED_CPU_EXTENDED_PREFILL = 32
# Larger qualified prompt projections borrow the same B128-sized scratch.
# These are measured operation shapes, not limits on the user's prompt.
_MEASURED_PAGED_CPU_LONG_PREFILL = frozenset(((48, 64, 672), (64, 64, 672), (96, 64, 672), (128, 64, 672),
    (64, 65, 513), (96, 65, 513), (128, 65, 513), (64, 128, 1024), (64, 128, 256), (128, 128, 256)))
# Borrow only a fresh, already admitted full-tile conversion on these exact
# complete projection geometries. Partial row/column tiles remain literal.
_MEASURED_F64_FORWARD_BRIDGE = frozenset(((32, 64, 256), (48, 64, 256), (64, 64, 256), (96, 64, 256),
    (32, 64, 672), (48, 64, 672), (64, 64, 672), (96, 64, 672), (128, 64, 672),
    (64, 128, 1024), (96, 65, 513), (128, 65, 513), (64, 128, 256)))


def _identifier(value):
    if not isinstance(value, str) or not value or len(value) > 256 or any(ord(char) < 32 for char in value):
        raise ValueError("Ultra Torch owner requires a stable nonempty identity")
    return value


def _finite(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(label + " must be a finite scalar")
    try:
        value = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(label + " must be a finite scalar") from error
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(label + " is outside its valid range")
    return value


def _counter(value, label):
    if type(value) is not int or not 0 <= value <= _COUNTER_MAX:
        raise ValueError(label + " must be a bounded nonnegative integer")
    return value


def _credit_bytes(values):
    if sys.byteorder != "little":
        values = array("h", values)
        values.byteswap()
    return values.tobytes()


def _read_credits(value, count):
    if type(value) is not bytes or len(value) != count * 2:
        raise ValueError("Ultra Torch eligibility inventory is incomplete")
    result = array("h")
    result.frombytes(value)
    if sys.byteorder != "little":
        result.byteswap()
    if any(abs(item) > 32767 for item in result):
        raise ValueError("Ultra Torch eligibility contains an invalid code")
    return result


def _read_stability(value, count):
    if type(value) is not bytes or len(value) != count or any(level > 15 for level in value):
        raise ValueError("Ultra Torch output-row stability inventory is incomplete or invalid")
    return array("B", value)


def _unravel(index, shape):
    coordinates = []
    for extent in reversed(shape):
        coordinates.append(index % extent)
        index //= extent
    return tuple(reversed(coordinates))


def _activity(tensor, start, count, column, width):
    """Only one admitted activity tile is transferred/converted, never the batch."""
    actual_width = tensor.shape[-1]
    if column < 0 or column + width > actual_width:
        raise ValueError("Ultra activity tile exceeded its declared geometry")
    if tensor.is_contiguous():
        actual = tensor.view(-1, actual_width)[start:start + count, column:column + width]
    else:
        actual = torch.stack([tensor[_unravel(index, tensor.shape[:-1])][column:column + width]
                              for index in range(start, start + count)])
    actual = actual.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(actual).all().item()):
        raise ValueError("Ultra activity must be finite")
    return actual


def _f64_tile_entry(owner, values, tile, *, transpose=False, wider_forward=False):
    """Only the qualified, stock CPU path may borrow the private conversion."""
    if (not acceleration_enabled() or not _F64_TORCH_STOCK or not _tile_runtime.configured() or gc.callbacks
            or torch.Tensor is not _F64_TENSOR_TYPE
            or ctypes._cast is not _F64_CAST_ENTRY or _F64_CAST_ENTRY.argtypes is not _F64_CAST_ARGS
            or _F64_CAST_ENTRY.restype is not _F64_CAST_RESULT or _F64_CAST_ENTRY.errcheck is not None
            or any(getattr(source, name, None) is not fn for source, name, fn in _F64_BUILTIN_PINS)):
        return None
    if (torch.is_grad_enabled() or torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cpu")
            or _F64_DISPATCH_DEPTH() or _F64_FUNCTION_DEPTH() or _F64_FUNCTORCH_DEPTH()
            or _F64_TLS_INCLUDES(_F64_PRE_DISPATCH) or _F64_DEFAULT_DEVICE() != "cpu"):
        return None
    executor = owner.executor
    pin = _tile_kernel._PACKAGED_F64_ADJOINT if transpose else _tile_kernel._PACKAGED_F64_FORWARD
    if (type(owner) is not UltraTorchMatrixOwner or owner.training is not False
            or type(executor) is not UltraProjectionExecutor or executor.reserve is not None
            or type(pin) is not tuple or len(pin) != 4 or executor.native is not pin[0]
            or type(pin[0]) is not _tile_kernel.UltraNativeKernel or pin[0]._library is not pin[1]
            or type(tile) is not UltraConnectionMatrix or tile.rows != _ROW_TILE or tile.columns != _COLUMN_TILE
            or any(type(stream) is not bytes for stream in (tile.signs, tile.strengths, tile.resistance))
            or type(tile.parallel) is not UltraParallelContacts or type(values) is not torch.Tensor):
        return None
    native, library, entry, args = pin
    symbol = "omni_ultra26_input_gradient_f64" if transpose else "omni_ultra26_forward_f64"
    method = "input_gradient" if transpose else "forward"
    if (vars(library).get(symbol) is not entry or entry.argtypes is not args
            or type(args) is not list or tuple(args) != _tile_kernel._F64_ARGTYPES
            or entry.restype is not _F64_STATUS or entry.errcheck is not None
            or any(name in vars(executor) for name in (method, "_run"))
            or any(name in vars(native) for name in (method, "_run", "_finish"))):
        return None
    if (any(namespace.get(name) is not descriptor or not _tile_runtime.matches(fn, address)
            for namespace, name, descriptor, fn, _code, address in _F64_PYTHON_PINS)
            or transpose and any(namespace.get(name) is not fn or not _tile_runtime.matches(fn, address)
                                 for namespace, name, fn, address in _F64_ADJOINT_PINS)
            or any(getattr(torch.Tensor, name, None) is not fn for name, fn in _F64_TENSOR_PINS)):
        return None
    if _tile_extension.current_backend_fingerprint() is not None:
        return None
    expected_width = _ROW_TILE if transpose else _COLUMN_TILE
    if (values.dtype is not torch.float32
            or (values.shape[-1] < expected_width if wider_forward and not transpose else values.shape[-1] != expected_width)
            or not values.is_contiguous() or values.is_neg() or values.is_conj()):
        return None
    # Stock view/conversion and CPU allocation are part of the private
    # storage proof; even a Torch library override without a mode declines.
    for operation, cpu, autograd in _F64_CPU_DISPATCH:
        table = _F64_DISPATCH_TABLE(operation).splitlines()
        if any(not any(line.startswith(key + ": registered at ") and line.endswith(suffix)
                       for line in table) for key, suffix in (("CPU", cpu), ("AutogradCPU", autograd))):
            return None
    return entry


def _project_f64_tile(entry, tile, incoming):
    if (type(incoming) is not torch.Tensor or incoming.device.type != "cpu" or incoming.dtype is not torch.float64
            or incoming.ndim != 2 or incoming.shape[1] != _COLUMN_TILE or incoming.stride() != (_COLUMN_TILE, 1)
            or incoming._base is not None or incoming.storage_offset() != 0 or incoming.is_neg() or incoming.is_conj()):
        return None
    count = incoming.shape[0]
    if count > _BATCH_TILE or count & 15:
        return None
    views = _F64_FORWARD_VIEWS[count // 16]
    if views is None:
        return None
    source_type, result_type, source_bytes, result_bytes = views
    try:
        result = torch.empty((count, _ROW_TILE), device="cpu", dtype=torch.float64)
        if (type(result) is not torch.Tensor or result.device.type != "cpu" or result.dtype is not torch.float64
                or result.shape != (count, _ROW_TILE) or result.stride() != (_ROW_TILE, 1)
                or result._base is not None or result.storage_offset() != 0 or result.is_neg() or result.is_conj()):
            return None
        source_address, result_address = incoming.data_ptr(), result.data_ptr()
        if (not source_address or not result_address or (source_address | result_address) & 7
                or (source_address < result_address + result_bytes
                    and result_address < source_address + source_bytes)):
            return None
        # Fixed-size arrays preserve the old ctypes bounds (including repeat
        # endpoints), without from_address's additional audit event. Both
        # Tensor owners stay live through the final access to their views.
        source = _F64_CAST(source_address, source_type).contents
        output = _F64_CAST(result_address, result_type).contents
        signs, strengths, resistance = (_F64_CHAR(tile.signs), _F64_CHAR(tile.strengths), _F64_CHAR(tile.resistance))
    except (MemoryError, torch.OutOfMemoryError):
        return None  # No ABI call or output publication has occurred.
    _tile_kernel.UltraNativeKernel._finish(entry(source, signs, strengths, resistance,
        count, _COLUMN_TILE, _ROW_TILE, len(tile.signs), len(tile.strengths), len(tile.resistance), output))
    for contact in tile.parallel.iter_contacts():
        for sample in range(count):
            index = sample * _ROW_TILE + contact.row
            output[index] = output[index] + source[sample * _COLUMN_TILE + contact.column] * contact.weight
    if any(not math.isfinite(value) for value in output):
        raise ValueError("Ultra floating accumulation overflow")
    return result


def _project_f64_adjoint_tile(entry, tile, incoming):
    width, returned = _ROW_TILE, _COLUMN_TILE
    if (type(incoming) is not torch.Tensor or incoming.device.type != "cpu" or incoming.dtype is not torch.float64
            or incoming.shape != (_BATCH_TILE, width) or incoming.stride() != (width, 1)
            or incoming._base is not None or incoming.storage_offset() != 0 or incoming.is_neg() or incoming.is_conj()):
        return None
    try:
        result = torch.empty((_BATCH_TILE, returned), device="cpu", dtype=torch.float64)
        if (type(result) is not torch.Tensor or result.device.type != "cpu" or result.dtype is not torch.float64
                or result.shape != (_BATCH_TILE, returned) or result.stride() != (returned, 1)
                or result._base is not None or result.storage_offset() != 0 or result.is_neg() or result.is_conj()):
            return None
        source_address, result_address = incoming.data_ptr(), result.data_ptr()
        if (not source_address or not result_address or (source_address | result_address) & 7
                or (source_address < result_address + _F64_SOURCE_BYTES
                    and result_address < source_address + _F64_RESULT_BYTES)):
            return None
        # Fixed-size arrays preserve the old ctypes bounds (including repeat
        # endpoints), without from_address's additional audit event. Both
        # Tensor owners stay live through the final access to their views.
        source = _F64_CAST(source_address, _F64_RESULT).contents
        output = _F64_CAST(result_address, _F64_SOURCE).contents
        signs, strengths, resistance = (_F64_CHAR(tile.signs), _F64_CHAR(tile.strengths), _F64_CHAR(tile.resistance))
    except (MemoryError, torch.OutOfMemoryError):
        return None  # No ABI call or output publication has occurred.
    _tile_kernel.UltraNativeKernel._finish(entry(source, signs, strengths, resistance,
        _BATCH_TILE, _COLUMN_TILE, _ROW_TILE, len(tile.signs), len(tile.strengths), len(tile.resistance), output))
    for contact in tile.parallel.iter_contacts():
        for sample in range(_BATCH_TILE):
            index = sample * returned + contact.column
            source_index = sample * width + contact.row
            output[index] = output[index] + source[source_index] * contact.weight
    if any(not math.isfinite(value) for value in output):
        raise ValueError("Ultra floating accumulation overflow")
    return result


def _index_values(indices, start, count):
    if indices.is_contiguous():
        selected = indices.view(-1)[start:start + count]
    else:
        selected = torch.stack([indices[_unravel(index, indices.shape)] for index in range(start, start + count)])
    return selected.detach().to(device="cpu", dtype=torch.int64).tolist()


def _matrix_tile(matrix, row, rows, column, columns):
    resident_tile = getattr(matrix, "resident_tile", None)
    if callable(resident_tile):
        # Paged authorities must materialize only this admitted tile, including
        # a small whole-shape invocation. Returning the paged root through the
        # shortcut below would hand nonresident streams to a native byte ABI.
        tile = resident_tile(row, rows, column, columns)
        if type(tile) is not UltraConnectionMatrix or tile.shape != (rows, columns):
            raise ValueError("Ultra paged projection returned an invalid resident tile")
        return tile
    if row == column == 0 and (rows, columns) == matrix.shape:
        return matrix
    def contacts():
        return (matrix.contact(r, c) for r in range(row, row + rows) for c in range(column, column + columns))
    tile = UltraConnectionMatrix.from_values(rows, columns, (contact.sign for contact in contacts()),
        (contact.strength for contact in contacts()), (contact.resistance for contact in contacts()))
    repeated = [contact for contact in matrix.parallel.iter_contacts()
                if row <= contact.row < row + rows and column <= contact.column < column + columns]
    if repeated:
        packed = UltraConnectionMatrix.from_values(1, len(repeated), (contact.sign for contact in repeated),
            (contact.strength for contact in repeated), (contact.resistance for contact in repeated))
        endpoints = b"".join(struct.pack("<QQQ", index, contact.row - row, contact.column - column)
                             for index, contact in enumerate(repeated))
        tile = UltraConnectionMatrix(tile.rows, tile.columns, tile.signs, tile.strengths, tile.resistance,
            UltraParallelContacts(endpoints, packed.signs, packed.strengths, packed.resistance, len(repeated)))
    return tile


def _pin_matrix(matrix):
    """Acquire an independent reader when authority is backed by owned pages."""
    if matrix is None:
        return None
    pin = getattr(matrix, "pin", None)
    return pin() if callable(pin) else matrix


def _matrix_readers(*matrices):
    unique = {}
    for matrix in matrices:
        if matrix is not None and callable(getattr(matrix, "pin", None)):
            unique[id(matrix)] = matrix
    return tuple(unique.values())


class _PackedOwnerResources:
    """Retryable ownership of page-reader pins followed by an admitted charge."""
    def __init__(self, lease, readers=()):
        self.lease, self.readers, self.position = lease, tuple(readers), 0

    def release(self):
        while self.position < len(self.readers):
            self.readers[self.position].close()
            self.position += 1
        if self.lease is not None:
            self.lease.release()


@dataclass(frozen=True)
class UltraProjectionSnapshot:
    """Graph-owned immutable contacts and scalar gain, independent of later learning."""

    owner_id: str
    epoch: int
    revision: int
    matrix: UltraConnectionMatrix
    bias: UltraConnectionMatrix | None
    scale: float
    learning_rate: float
    lease: object
    learning_committed: bool = False
    closed: bool = False
    retirement_owner: object = None
    authority_matrix: object = None
    authority_bias: object = None

    def close(self):
        if not self.closed:
            if self.retirement_owner is None:
                self.lease.release()
                object.__setattr__(self, "closed", True)
            else:
                self.retirement_owner._close_projection(self)

    def __del__(self):
        # Autograd graphs may be discarded without backward. Their packed-byte
        # ownership must end with the graph, not depend on a future training step.
        try:
            self.close()
        except Exception:
            # Destructors cannot report cleanup to an enclosing operation. Keep
            # the charge and immutable contacts on their known owner instead of
            # losing the only lease reference during reentrant GC or a fault.
            if self.retirement_owner is not None:
                self.retirement_owner._abandon_projection(self)


@dataclass
class _OwnerRetirement:
    lease: object
    payload: object
    byte_count: int


class UltraTorchMatrixOwner(nn.Module):
    """One canonical packed owner, optionally shared by projection/embedding views."""

    _ultra_packed_authority = True

    def __setattr__(self, name, value):
        if (name in {"_matrix", "_bias", "_epoch", "revision", "resources", "_closed"}
                and name in self.__dict__ and self.__dict__[name] is not value
                and "_ultra_packed_tile_residency" in self.__dict__):
            from .ultra_packed_tile_cache import retire_owner_packed_tiles
            retire_owner_packed_tiles(self)
        super().__setattr__(name, value)

    def __init__(self, owner_id: str, matrix: UltraConnectionMatrix, *, bias=None, scale=1.0,
                 learning_rate=0.01, executor: UltraProjectionExecutor | None = None,
                 resources: ResourceHooks | None = None, paged_state_pool=None, activity_dirty_page_limit=2):
        super().__init__()
        self.owner_id = _identifier(owner_id)
        if not isinstance(matrix, UltraConnectionMatrix) or min(matrix.shape) < 1:
            raise ValueError("Ultra Torch requires a nonempty packed26 matrix")
        if bias is not None and (not isinstance(bias, UltraConnectionMatrix) or bias.rows != 1 or bias.columns < 1):
            raise ValueError("Ultra Torch bias must be a separate packed 1-row companion")
        self.resources = resources or ResourceHooks()
        self.executor = executor or UltraProjectionExecutor()
        self._paged_activity_state = paged_state_pool is not None
        self._paged_state_pool = paged_state_pool
        self._activity_dirty_page_limit = activity_dirty_page_limit
        self._credit_binding = self._bias_credit_binding = None
        if self._paged_activity_state:
            from .ultra_torch_paged_state import require_pool
            require_pool(matrix, bias, paged_state_pool, activity_dirty_page_limit)
        elif activity_dirty_page_limit != 2:
            raise ValueError("activity dirty-page controls require an explicit paged state pool")
        self._lock = threading.RLock()
        self._epoch = self.revision = 0
        self._closed = True
        self._mutation_phase = None
        self._mutation_capability = None
        self._retired_leases = deque()
        self._resident_lease = None
        self._matrix = self._bias = None
        self._eligibility = self._bias_eligibility = array("h")
        self._row_stability = self._bias_row_stability = array("B")
        self._packed_stability_strength = 0.0
        self._pending_stability_events = 0
        self._scale = _finite(scale, "Ultra projection scale", positive=True)
        self._learning_rate = _finite(learning_rate, "Ultra local learning rate")
        count = matrix.rows * matrix.columns + len(matrix.parallel)
        bias_count = 0 if bias is None else bias.columns + len(bias.parallel)
        size = matrix.packed_authoritative_bytes + (0 if bias is None else bias.packed_authoritative_bytes) + (
            count + bias_count) * 2 + matrix.rows + int(bias is not None) + 16 + 4096
        if self._paged_activity_state:
            # Packed/vector pages and reader metadata are admitted by the same
            # authorized page pool. Only these owner-local scalar controls and
            # module metadata live in this resident allocation.
            size = 4112
        with self._mutation("initializing", allow_closed=True) as capability:
            lease = self.resources.acquire(size, "Ultra Torch packed authority and integer eligibility")
            owned_matrix = owned_bias = None
            try:
                owned_matrix = _pin_matrix(matrix)
                owned_bias = _pin_matrix(bias)
                self._matrix = owned_matrix
                self._bias = owned_bias
                if self._paged_activity_state:
                    from .ultra_torch_paged_state import initialize_vectors
                    initialize_vectors(self, capability=capability)
                else:
                    self._eligibility = array("h", [0]) * count
                    self._bias_eligibility = array("h", [0]) * bias_count
                    self._row_stability = array("B", [0]) * matrix.rows
                    self._bias_row_stability = array("B", [0]) if bias is not None else array("B")
                self._packed_stability_strength = 0.0
                self._pending_stability_events = 0
                self.register_buffer("_autograd_trigger", torch.zeros((), device="cpu", requires_grad=True), persistent=False)
            except BaseException as error:
                payload = self._owned_payload()
                abandoned = getattr(error, "result_owner", None)
                if abandoned is matrix or abandoned is bias:
                    abandoned = None
                self._matrix = self._bias = None
                self._eligibility = self._bias_eligibility = array("h")
                self._row_stability = self._bias_row_stability = array("B")
                self._retire(_PackedOwnerResources(lease, _matrix_readers(*payload, owned_matrix, owned_bias, abandoned)),
                    (payload, owned_matrix, owned_bias, abandoned), size, capability=capability, committed=False)
                if isinstance(error, UltraTemporalCleanupError):
                    error.committed = False
                    error.operation = "paged-owner-initialization" if self._paged_activity_state else "owner-initialization"
                raise
            self._resident_lease = lease
            self._closed = False

    @contextmanager
    def _mutation(self, phase, *, allow_pending=False, allow_closed=False):
        """Return an explicit local capability, never ambient reentry authority."""
        with self._lock:
            if self._mutation_phase is not None:
                raise RuntimeError("cannot recursively reenter an Ultra Torch owner mutation/admission phase")
            if ("_ultra_native_deferred_step" in self.__dict__ and phase in {
                    "configure-metaplasticity", "drain-metaplasticity-events", "restore-packed-state",
                    "fork-packed-state", "close-packed-state", "set-training-mode"}):
                raise RuntimeError("Ultra deferred learning forbids owner control, restore or close changes")
            if not allow_closed:
                self._open()
            if self._retired_leases and not allow_pending:
                raise UltraTemporalPause("Ultra Torch owner awaits explicit retired-lease cleanup")
            capability = object()
            self._mutation_phase, self._mutation_capability = phase, capability
            try:
                yield capability
            finally:
                self._mutation_phase = self._mutation_capability = None

    def _require_capability(self, capability):
        if capability is None or capability is not self._mutation_capability or self._mutation_phase is None:
            raise RuntimeError("Ultra private mutation requires its explicit active owner capability")

    @property
    def pending_retirements(self):
        with self._lock:
            return len(self._retired_leases)

    @property
    def retired_bytes(self):
        with self._lock:
            return sum(entry.byte_count for entry in self._retired_leases)

    def _retry_retired(self, *, capability, committed):
        self._require_capability(capability)
        count = 0
        while self._retired_leases:
            entry = self._retired_leases[0]
            try:
                entry.lease.release()
            except Exception as error:
                failure = UltraTemporalCleanupError(len(self._retired_leases), committed=committed)
                failure.retirement_owner = self
                failure.operation = self._mutation_phase
                raise failure from error
            entry.payload = None
            self._retired_leases.popleft()
            count += 1
        return count

    def _retire(self, lease, payload=None, byte_count=0, *, capability, committed):
        self._require_capability(capability)
        self._retired_leases.append(_OwnerRetirement(lease, payload, byte_count))
        return self._retry_retired(capability=capability, committed=committed)

    def _release_lease(self, lease, payload=None, byte_count=0, *, capability=None, committed=False):
        if capability is not None:
            return self._retire(lease, payload, byte_count, capability=capability, committed=committed)
        with self._mutation("transient-retirement", allow_pending=True, allow_closed=True) as capability:
            return self._retire(lease, payload, byte_count, capability=capability, committed=committed)

    def retry_retired_leases(self):
        with self._mutation("retry-retirement", allow_pending=True, allow_closed=True) as capability:
            return self._retry_retired(capability=capability, committed=True)

    def _close_projection_in_phase(self, snapshot, *, capability, committed=True):
        self._require_capability(capability)
        if snapshot.retirement_owner is not self or snapshot.owner_id != self.owner_id:
            raise ValueError("Ultra graph retirement belongs to another owner")
        if not snapshot.closed:
            object.__setattr__(snapshot, "closed", True)
            size = snapshot.matrix.packed_authoritative_bytes + (0 if snapshot.bias is None else snapshot.bias.packed_authoritative_bytes)
            self._retire(snapshot.lease, (snapshot.matrix, snapshot.bias), size,
                         capability=capability, committed=committed)

    def _close_projection(self, snapshot):
        with self._mutation("graph-retirement", allow_pending=True, allow_closed=True) as capability:
            self._close_projection_in_phase(snapshot, capability=capability)

    def _abandon_projection(self, snapshot):
        with self._lock:
            if not snapshot.closed:
                size = snapshot.matrix.packed_authoritative_bytes + (0 if snapshot.bias is None else snapshot.bias.packed_authoritative_bytes)
                self._retired_leases.append(_OwnerRetirement(snapshot.lease, (snapshot.matrix, snapshot.bias), size))
                object.__setattr__(snapshot, "closed", True)

    def _close_failed_projection(self, snapshot, operation_error):
        if (getattr(operation_error, "cleanup_retirement_owner", None) is self
                and self._is_projection_stop(operation_error)):
            with self._lock:
                if self._retired_leases:
                    # A failed tile is already at the head of this FIFO.
                    # Queue the graph and its pins without retrying that tile
                    # during the same unwind, even from the snapshot finalizer.
                    self._abandon_projection(snapshot)
                    return
        try:
            snapshot.close()
        except BaseException as cleanup:
            if not self._is_projection_stop(operation_error): raise
            if not any(entry.lease is snapshot.lease for entry in self._retired_leases): raise
            operation_error.cleanup_error = cleanup
            operation_error.cleanup_retirement_owner = self

    @property
    def matrix(self):
        return self._matrix

    @property
    def scale(self):
        return self._scale

    @property
    def bias_matrix(self):
        return self._bias

    @property
    def learning_rate(self):
        return self._learning_rate

    @property
    def activity_state_format(self):
        return "paged-integer-v3" if self._paged_activity_state else "resident-int16-v2"

    @property
    def paged_state_pool(self):
        return self._paged_state_pool

    def train(self, mode=True):
        if type(mode) is not bool:
            raise ValueError("training mode is expected to be boolean")
        with self._mutation("set-training-mode"):
            self.training = mode
        return self

    @property
    def logical_ternary_parameter_count(self):
        """Native diagnostics count actual contacts, not the autograd trigger.

        Only the canonical authority exposes this count. Projection/embedding
        aliases deliberately do not report it a second time.
        """
        with self._lock:
            self._open()
            return (self._matrix.rows * self._matrix.columns + len(self._matrix.parallel) +
                    (0 if self._bias is None else self._bias.columns + len(self._bias.parallel)))

    def configure_packed_stability(self, *, enabled: bool, strength: float):
        """Apply the existing policy's coefficient conversion without float anchors.

        Like the native row policy, coefficient .025 means effective resistance
        strength .10. Disabling adaptation preserves learned contact/row history.
        The Ultra eligibility integrator remains deterministic; it does not
        substitute the older policy's random draws for compact integer credit.
        """
        with self._mutation("configure-metaplasticity"):
            if type(enabled) is not bool:
                raise ValueError("Ultra metaplasticity enablement must be boolean")
            coefficient = _finite(strength, "Ultra packed stability coefficient")
            effective = 4.0 * coefficient if enabled else 0.0
            if not math.isfinite(effective):
                raise ValueError("Ultra packed stability coefficient overflows its effective strength")
            self._packed_stability_strength = effective

    configure_metaplasticity = configure_packed_stability

    def drain_packed_stability_events(self):
        with self._mutation("drain-metaplasticity-events"):
            count = self._pending_stability_events
            self._pending_stability_events = 0
            return count

    def packed_stability_status(self):
        with self._lock:
            self._open()
            return {"metaplasticityEnabled": self._packed_stability_strength > 0,
                "metaplasticityMode": "per-contact-uint4-and-output-row-resistance",
                "effectiveStabilityStrength": self._packed_stability_strength,
                "metaplasticityMaximumLevel": 15,
                "metaplasticityCheckpointBytes": len(self._row_stability) + len(self._bias_row_stability) + 16,
                "pendingStabilityEvents": self._pending_stability_events,
                "connectionStrengthRange": [1, 26]}

    def owned_payload_accounting(self):
        """Exact numeric/packed payload; Python containers use the metadata reserve."""
        with self._lock:
            self._open()
            if self._paged_activity_state:
                from .ultra_torch_paged_state import accounting
                return accounting(self)
            packed = self._matrix.packed_authoritative_bytes + (0 if self._bias is None else self._bias.packed_authoritative_bytes)
            credit = 2 * (len(self._eligibility) + len(self._bias_eligibility))
            stability = len(self._row_stability) + len(self._bias_row_stability) + 16
            return {"packedLearnedBytes": packed, "eligibilityBytes": credit,
                    "metaplasticityBytes": stability, "ownedPayloadBytes": packed + credit + stability,
                    "metadataReserveBytes": 4096, "pendingRetirements": len(self._retired_leases),
                    "retiredPayloadBytes": sum(entry.byte_count for entry in self._retired_leases)}

    def _open(self):
        if self._closed:
            raise RuntimeError("Ultra Torch packed owner is closed")

    def generation_signature(self):
        """Live cache identity; operational restore epochs are never serialized.

        A packed generation may change without any registered Tensor mutation.
        Include the authority and view-affecting controls rather than relying
        on the scalar autograd trigger's version. A restored equal revision is
        still a distinct live generation, so old cached activations retire.
        """
        with self._lock:
            self._open()
            return ("ultra-packed26-owner-v2", self.owner_id, id(self), self._epoch,
                    self.revision, id(self._matrix), id(self._bias), self.scale,
                    self.learning_rate, self._packed_stability_strength, bool(self.training))

    def capture_projection(self, *, pinned_activity_bytes=0):
        with self._mutation("capture-projection") as capability:
            return self._capture_projection_in_phase(pinned_activity_bytes=pinned_activity_bytes, capability=capability)

    def _capture_projection_in_phase(self, *, pinned_activity_bytes=0, capability):
        self._require_capability(capability)
        _counter(pinned_activity_bytes, "graph-pinned activity bytes")
        size = self._matrix.packed_authoritative_bytes + (0 if self._bias is None else self._bias.packed_authoritative_bytes)
        if self._paged_activity_state:
            size = 0
        # Allocate the cleanup holder before the real RAM promise can issue.
        # A failed holder allocation must not need another holder to unwind.
        resources = _PackedOwnerResources(None)
        resources.lease = self.resources.acquire(size + pinned_activity_bytes + 1024,
                                                 "Ultra immutable forward contacts and graph activity pins")
        matrix = bias = None
        try:
            matrix = _pin_matrix(self._matrix)
            bias = _pin_matrix(self._bias)
            resources.readers = _matrix_readers(matrix, bias)
            return UltraProjectionSnapshot(self.owner_id, self._epoch, self.revision, matrix, bias,
                self.scale, self.learning_rate, resources, retirement_owner=self,
                authority_matrix=self._matrix, authority_bias=self._bias)
        except BaseException:
            resources.readers = _matrix_readers(matrix, bias)
            self._retire(resources, (matrix, bias), size + pinned_activity_bytes,
                         capability=capability, committed=False)
            raise

    @staticmethod
    def _validate_activity(tensor, width):
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or
                tensor.dtype not in _FLOAT_DTYPES or tensor.ndim < 1 or tensor.shape[-1] != width):
            raise ValueError("Ultra projection requires dense floating activity with the declared width")

    def project(self, values, snapshot: UltraProjectionSnapshot, *, transpose=False, use_bias=False):
        with self._mutation("immutable-projection", allow_closed=True) as capability:
            return self._project_in_phase(values, snapshot, transpose=transpose, use_bias=use_bias, capability=capability)

    @staticmethod
    def _is_projection_stop(error):
        if isinstance(error, InterruptedError): return True
        from .working_attention_paging import WorkingAttentionCancelled
        return isinstance(error, WorkingAttentionCancelled)

    def _release_failed_projection_tile(self, lease, capability, operation_error):
        try:
            self._release_lease(lease, capability=capability)
        except BaseException as cleanup:
            if not self._is_projection_stop(operation_error): raise
            # Only suppress the secondary error once the original owner has
            # retained this exact loan for the existing explicit retry.
            if not any(entry.lease is lease for entry in self._retired_leases): raise
            operation_error.cleanup_error = cleanup
            operation_error.cleanup_retirement_owner = self

    def _project_in_phase(self, values, snapshot, *, transpose, use_bias, capability):
        self._require_capability(capability)
        matrix = snapshot.matrix
        if snapshot.owner_id != self.owner_id or snapshot.closed:
            raise ValueError("Ultra projection snapshot belongs to another owner")
        expected = matrix.rows if transpose else matrix.columns
        self._validate_activity(values, expected)
        if transpose and use_bias:
            raise ValueError("bias has no input adjoint")
        from .ultra_cpu_projection import maybe_project
        routed = maybe_project(self, values, snapshot, transpose=transpose, use_bias=use_bias, capability=capability,
            original=lambda: self._project_in_phase(values, snapshot, transpose=transpose, use_bias=use_bias, capability=capability))
        if routed is not None: return routed
        if values.device.type != "cpu":
            from .ultra_device_projection import project
            return project(self, values, snapshot, transpose=transpose, use_bias=use_bias, capability=capability)
        returned = matrix.columns if transpose else matrix.rows
        batch = math.prod(values.shape[:-1])
        output = torch.zeros((*values.shape[:-1], returned), dtype=values.dtype, device=values.device)
        if not batch:
            return output
        flat_output = output.view(batch, returned)
        columns_limit = matrix.columns
        rows_limit = matrix.rows
        accelerated = acceleration_enabled()
        measured_f64_forward = (accelerated and _F64_TORCH_STOCK and transpose is False and type(matrix) is _REPEAT_COUNT_PAGED_MATRIX
            and (batch, rows_limit, columns_limit) in _MEASURED_F64_FORWARD_BRIDGE)
        empty_repeat_candidate = (batch == 1 and transpose is False
            and (rows_limit, columns_limit) in _MEASURED_EMPTY_B1_PROJECTIONS)
        paged_prefill_limit = _MEASURED_PAGED_CPU_PREFILL
        # The qualified two- or three-tile band on each axis reuses the same
        # B128-sized scratch. Other geometries and observed owners stay literal.
        if (accelerated and _MEASURED_PAGED_CPU_PREFILL < batch <= _MEASURED_PAGED_CPU_EXTENDED_PREFILL
                and _REPEAT_COUNT_RUNTIME and transpose is False
                and _ROW_TILE < rows_limit <= 3 * _ROW_TILE and _COLUMN_TILE < columns_limit <= 3 * _COLUMN_TILE
                and sys.getprofile is _REPEAT_COUNT_PROFILE and sys.gettrace is _REPEAT_COUNT_TRACE
                and _repeat_count_profile() is None and _repeat_count_trace() is None
                and _REPEAT_COUNT_TYPE(matrix) is _REPEAT_COUNT_PAGED_MATRIX):
            paged_prefill_limit = _MEASURED_PAGED_CPU_EXTENDED_PREFILL
        elif (accelerated and _MEASURED_PAGED_CPU_EXTENDED_PREFILL < batch <= _BATCH_TILE
                and (batch, rows_limit, columns_limit) in _MEASURED_PAGED_CPU_LONG_PREFILL
                and _REPEAT_COUNT_RUNTIME and transpose is False
                and sys.getprofile is _REPEAT_COUNT_PROFILE and sys.gettrace is _REPEAT_COUNT_TRACE
                and _repeat_count_profile() is None and _repeat_count_trace() is None
                and _REPEAT_COUNT_TYPE(matrix) is _REPEAT_COUNT_PAGED_MATRIX):
            paged_prefill_limit = batch
        for row in range(0, rows_limit, _ROW_TILE):
            rows = min(_ROW_TILE, matrix.rows - row)
            for column in range(0, columns_limit, _COLUMN_TILE):
                columns = min(_COLUMN_TILE, columns_limit - column)
                repeated = None
                empty_repeat_hint = False
                if (accelerated and _REPEAT_COUNT_RUNTIME and sys.getprofile is _REPEAT_COUNT_PROFILE
                        and sys.gettrace is _REPEAT_COUNT_TRACE
                        and _repeat_count_profile() is None and _repeat_count_trace() is None
                        and not gc.callbacks and UltraTorchMatrixOwner is _REPEAT_COUNT_OWNER
                        and _REPEAT_COUNT_TYPE(self) is _REPEAT_COUNT_OWNER
                        and _REPEAT_COUNT_TYPE(matrix) is UltraConnectionMatrix
                        and sum is _REPEAT_COUNT_SUM
                        and _quiet_resident_projection_repeat_count is _REPEAT_COUNT_PROOF[0]
                        and _tile_runtime.matches(_quiet_resident_projection_repeat_count, _REPEAT_COUNT_PROOF[1])):
                    try:
                        repeated = _quiet_resident_projection_repeat_count(matrix, row, rows, column, columns)
                    except MemoryError:
                        pass  # Optional count scratch, before the original tile lease.
                # The warm count establishes the same scratch size regardless of
                # sample count. Qualified forward prefills use the same tile envelope.
                if (accelerated and repeated is None and _REPEAT_COUNT_RUNTIME
                        and (batch == 1 or (2 <= batch <= paged_prefill_limit and transpose is False
                            and _REPEAT_COUNT_TYPE(matrix) is _REPEAT_COUNT_PAGED_MATRIX))
                        and _REPEAT_COUNT_TYPE(self) is _REPEAT_COUNT_OWNER and self.training is False):
                    repeated = maybe_paged_cpu_repeat_count(matrix, row, rows, column, columns)
                    empty_repeat_hint = empty_repeat_candidate and repeated == 0
                if repeated is None:
                    repeated = sum(row <= contact.row < row + rows and column <= contact.column < column + columns
                                   for contact in matrix.parallel.iter_contacts())
                scratch_bytes = 32768 + rows * columns * 16 + repeated * 192 + _BATCH_TILE * (rows + columns) * 128
                scratch = self.resources.acquire(scratch_bytes, "Ultra tensor packed projection tile")
                try:
                    tile = None
                    if (accelerated and _REPEAT_COUNT_RUNTIME and type(transpose) is bool and batch <= paged_prefill_limit
                            and (not transpose or batch == 1) and type(self) is _REPEAT_COUNT_OWNER
                            and sys.getprofile is _REPEAT_COUNT_PROFILE and sys.gettrace is _REPEAT_COUNT_TRACE
                            and _repeat_count_profile() is None and _repeat_count_trace() is None):
                        if (empty_repeat_hint and maybe_paged_cpu_tile is _EMPTY_REPEAT_TILE
                                and _tile_runtime.matches(maybe_paged_cpu_tile, _EMPTY_REPEAT_TILE_ID)):
                            tile = maybe_paged_cpu_tile(self, values, snapshot, scratch, scratch_bytes,
                                                       row, rows, column, columns, empty_repeat_hint=True)
                        else:
                            tile = maybe_paged_cpu_tile(self, values, snapshot, scratch, scratch_bytes, row, rows, column, columns)
                    if tile is None:
                        tile = _matrix_tile(matrix, row, rows, column, columns)
                    samples = min(_BATCH_TILE, MAX_INVOCATION_VECTOR_ELEMENTS // (rows + columns))
                    for start in range(0, batch, samples):
                        count = min(samples, batch - start)
                        entry = (_f64_tile_entry(self, values, tile, transpose=transpose, wider_forward=measured_f64_forward)
                                 if accelerated and _F64_TORCH_STOCK and type(transpose) is bool
                                 and (count == _BATCH_TILE or measured_f64_forward and count == batch)
                                 and _F64_SYS.getprofile is _F64_PROFILE and _F64_SYS.gettrace is _F64_TRACE
                                 and _f64_profile() is None and _f64_trace() is None else None)
                        incoming = _activity(values, start, count, row if transpose else column,
                                             rows if transpose else columns)
                        # Check both sides: a temporary Python/Torch observer
                        # during `_activity` can retain its result and exit.
                        result = ((_project_f64_adjoint_tile if transpose else _project_f64_tile)(entry, tile, incoming)
                                  if entry is not None and _F64_SYS.getprofile is _F64_PROFILE
                                  and _F64_SYS.gettrace is _F64_TRACE and _f64_profile() is None and _f64_trace() is None
                                  and _f64_tile_entry(self, values, tile, transpose=transpose,
                                                      wider_forward=measured_f64_forward) is entry else None)
                        if result is None:
                            result = (self.executor.input_gradient if transpose else self.executor.forward)(tile, incoming.tolist())
                            result = torch.tensor(result, dtype=torch.float64)
                        result = result.mul_(snapshot.scale)
                        target = column if transpose else row
                        width = columns if transpose else rows
                        flat_output[start:start + count, target:target + width].add_(result.to(device=values.device, dtype=values.dtype))
                except BaseException as error:
                    self._release_failed_projection_tile(scratch, capability, error)
                    raise
                else:
                    self._release_lease(scratch, capability=capability)
        if use_bias:
            if snapshot.bias is None or snapshot.bias.shape != (1, matrix.rows):
                raise ValueError("Ultra linear bias companion differs from its output geometry")
            for column in range(0, matrix.rows, _COLUMN_TILE):
                width = min(_COLUMN_TILE, matrix.rows - column)
                lease = self.resources.acquire(4096 + width * 64, "Ultra packed bias activation tile")
                try:
                    bias = list(snapshot.bias.decode_tile(0, 1, column, width)[0])
                    for contact in snapshot.bias.parallel.iter_contacts():
                        if column <= contact.column < column + width:
                            bias[contact.column - column] += contact.weight
                    flat_output[:, column:column + width].add_(torch.tensor(bias, dtype=values.dtype,
                        device=values.device) * snapshot.scale)
                except BaseException as error:
                    self._release_failed_projection_tile(lease, capability, error)
                    raise
                else:
                    self._release_lease(lease, capability=capability)
        if not bool(torch.isfinite(output).all().item()):
            raise ValueError("Ultra projection result overflows its activity dtype")
        return output

    def _learning_scratch(self):
        if self._paged_activity_state:
            # Page/cache/candidate allocations are admitted separately by the
            # authorized pool. This bounds only the sparse local update plan;
            # it never reserves or copies the complete packed/vector payload.
            return 8192 + 4096 * 512
        return 8192 + (self._matrix.packed_authoritative_bytes +
            (0 if self._bias is None else self._bias.packed_authoritative_bytes)) * 3 + (
            len(self._eligibility) + len(self._bias_eligibility)) * 2 + 4096 * 512 + (
            len(self._matrix.parallel) + (0 if self._bias is None else len(self._bias.parallel))) * 192 + (
            len(self._row_stability) + len(self._bias_row_stability)) * 2 + 16

    def _credit_candidate(self, original, old_credits, old_rows, snapshot, tiles, *, growth_admission=None, bias=False):
        matrix, credits = original, array("h", old_credits)
        stability = array("B", old_rows)
        grew = array("B", [0]) * original.rows
        effective = self._packed_stability_strength
        adaptive = effective > 0
        updates, growth, changed = [], [], 0
        repeated = tuple(enumerate(matrix.parallel.iter_contacts()))
        def flush():
            nonlocal matrix, credits
            if updates:
                matrix = (matrix.apply_local_updates(updates) if adaptive else matrix.apply_eligibility(updates, outcome=1))
                updates.clear()
            if growth_admission is not None:
                growth_admission.sync(bias=bias, matrix=matrix, credits=credits, rows=stability)
            if growth:
                if growth_admission is None:
                    raise RuntimeError("saturation-created contacts require an explicit resident growth admission")
                prepared = growth_admission.prepare(bias=bias, matrix=matrix, credits=credits,
                    rows=stability, contacts=growth)
                matrix, credits = prepared.matrix, prepared.credits
                growth_admission.adopt(prepared, bias=bias, matrix=matrix, credits=credits, rows=stability)
                growth.clear()
        for row, column, gradient in tiles:
            if not bool(torch.isfinite(gradient).all().item()):
                raise ValueError("Ultra local gradient is nonfinite")
            rows, columns = gradient.shape
            targets = ((r * matrix.columns + c, matrix.contact(r, c), float(gradient[r-row, c-column]))
                       for r in range(row, row + rows) for c in range(column, column + columns))
            extra = ((matrix.rows * matrix.columns + index, contact,
                      float(gradient[contact.row-row, contact.column-column]))
                     for index, contact in repeated if row <= contact.row < row + rows and
                     column <= contact.column < column + columns)
            for source in (targets, extra):
                for index, contact, value in source:
                    # The preserved metaplastic policy interprets rate as a
                    # physical SGD-sized displacement: one discrete level is
                    # scale physical units, hence rate/scale as in the native
                    # row updater. The opt-out adapter keeps its original
                    # logical-gradient integration for backward compatibility.
                    drive = (-value * snapshot.learning_rate / snapshot.scale if adaptive else
                             -value * snapshot.scale * snapshot.learning_rate)
                    if not math.isfinite(drive):
                        raise ValueError("Ultra discrete credit overflows")
                    increment = round(max(-31.999, min(31.999, drive)) * _CREDIT_UNIT)
                    credit = max(-32767, min(32767, credits[index] + increment))
                    if adaptive:
                        # Preserve the source policy's resistance law and its
                        # exclusion of parallel contacts from base-row damping.
                        denominator = 1 + contact.resistance * max(effective, 1/16)
                        if contact.contact_id is None:
                            denominator *= 1 + effective * old_rows[contact.row]
                        # A compact evidence bucket saturates rather than hard
                        # freezing a contact at extreme configured coefficients.
                        boundary = (32767 if not math.isfinite(denominator) or denominator >= 32767/_CREDIT_UNIT else
                                    max(1, round(_CREDIT_UNIT * denominator)))
                    else:
                        boundary = _CREDIT_UNIT * (contact.resistance + 1)
                    full_steps = abs(credit) // boundary
                    steps = min(1, full_steps) if adaptive else full_steps
                    if steps:
                        direction = 1 if credit > 0 else -1
                        weight = max(-26, min(26, contact.weight + direction * steps))
                        overflow = max(0, abs(contact.weight + direction * steps) - 26)
                        changed += int(weight != contact.weight) + overflow
                        if adaptive:
                            if weight != contact.weight:
                                updates.append(UltraConnectionUpdate(contact.row, contact.column,
                                    sign=(weight > 0) - (weight < 0),
                                    strength=abs(weight) if weight else contact.strength,
                                    resistance=min(15, contact.resistance + 1), contact_id=contact.contact_id))
                                if contact.contact_id is None: grew[contact.row] = 1
                        elif weight != contact.weight:
                            updates.append(UltraEligibility(contact.row, contact.column,
                                direction * steps * (contact.resistance + 1), contact.contact_id))
                        for _ in range(overflow):
                            if len(updates) + len(growth) == 4096:
                                flush()
                            growth.append(UltraContact(contact.row, contact.column, direction, 1, 0))
                        # Preserve the native adaptive sampling law: at most
                        # one accepted movement per observation, consuming all
                        # completed buckets. This is intentional sampling, not
                        # dropping pressure because allocation was refused.
                        credit -= direction * full_steps * boundary
                    credits[index] = credit
                    if len(updates) + len(growth) == 4096:
                        flush()
        flush()
        if adaptive:
            for row, moved in enumerate(grew):
                if moved: stability[row] = min(15, stability[row] + 1)
        if growth_admission is not None:
            growth_admission.sync(bias=bias, matrix=matrix, credits=credits, rows=stability)
        return matrix, credits, stability, changed

    def _learn_tiles(self, snapshot, tiles, *, bias_tiles=None):
        with self._mutation("learn-tiles") as capability:
            return self._learn_tiles_in_phase(snapshot, tiles, bias_tiles=bias_tiles, capability=capability)

    def _learn_tiles_in_phase(self, snapshot, tiles, *, bias_tiles=None, capability):
        self._require_capability(capability)
        try:
            return self._consume_tiles_in_phase(snapshot, tiles, bias_tiles=bias_tiles, capability=capability)
        finally:
            # A failed staged credit operation can retain a suspended producer
            # in its traceback. Finish producer-owned leases before this explicit
            # capability expires, not later in an unreportable generator GC.
            failure = None
            for stream in (tiles, bias_tiles):
                close = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except BaseException as error:
                        failure = failure or error
            if failure is not None:
                raise failure

    def _consume_tiles_in_phase(self, snapshot, tiles, *, bias_tiles=None, capability):
        self._require_capability(capability)
        consumer = self.__dict__.get("_ultra_native_gradient_consumer")
        if consumer is not None:
            return consumer(snapshot, tiles, bias_tiles=bias_tiles)
        if snapshot.owner_id != self.owner_id or snapshot.epoch != self._epoch or snapshot.closed:
            raise ValueError("Ultra backward snapshot predates its owner's restore or belongs elsewhere")
        if snapshot.learning_committed:
            return 0
        _counter(self.revision + 1, "Ultra packed learning revision")
        scratch_size = self._learning_scratch()
        scratch = self.resources.acquire(scratch_size, "Ultra atomic tensor-to-discrete local credit")
        matrix, bias = self._matrix, self._bias
        credits, bias_credits = self._eligibility, self._bias_eligibility
        row_stability, bias_row_stability = self._row_stability, self._bias_row_stability
        credit_binding, bias_credit_binding = self._credit_binding, self._bias_credit_binding
        growth_admission = None
        from .ultra_torch_growth import LeaseGroup
        try:
            if self._paged_activity_state:
                from .ultra_torch_paged_state import credit_candidate
                def calculate(original, old_credits, old_rows, projection, gradient_tiles, *, bias_head=False):
                    return credit_candidate(self, original, old_credits, old_rows, projection, gradient_tiles,
                                            capability=capability)
            else:
                from .ultra_torch_growth import ResidentGrowthAdmission
                growth_admission = ResidentGrowthAdmission(self, capability)
                def calculate(original, old_credits, old_rows, projection, gradient_tiles, *, bias_head=False):
                    return self._credit_candidate(original, old_credits, old_rows, projection, gradient_tiles,
                        growth_admission=growth_admission, bias=bias_head)
            matrix, credits, row_stability, changed = calculate(
                self._matrix, self._eligibility, self._row_stability, snapshot, tiles)
            if bias_tiles is not None:
                if bias is None:
                    raise ValueError("Ultra local bias credit has no companion")
                bias, bias_credits, bias_row_stability, extra = calculate(
                    bias, bias_credits, bias_row_stability, snapshot, bias_tiles, bias_head=True)
                changed += extra
            events = self._pending_stability_events
            if changed and self._packed_stability_strength > 0:
                events = _counter(events + 1, "Ultra pending stability events")
            if self._paged_activity_state:
                from .ultra_torch_paged_state import binding
                for updated, previous, is_bias in ((matrix, self._matrix, False), (bias, self._bias, True)):
                    if updated is not None and (updated.parallel.slots != previous.parallel.slots or
                            updated.parallel.next_id != previous.parallel.next_id or len(updated.parallel) != len(previous.parallel)):
                        if is_bias:
                            bias_credit_binding = binding(updated)
                        else:
                            credit_binding = binding(updated)
        except BaseException as error:
            abandoned = getattr(error, "result_owner", None)
            extra_leases, extra_bytes, staged = ([], 0, ()) if growth_admission is None else growth_admission.drain_retirements(abort=True)
            candidates = (matrix, bias, credits, bias_credits, row_stability, bias_row_stability, abandoned, *staged)
            old_owned = self._owned_payload()
            readers = _matrix_readers(*(value for value in candidates if all(value is not old for old in old_owned)))
            self._retire(_PackedOwnerResources(LeaseGroup((scratch, *extra_leases)), readers), candidates, scratch_size + extra_bytes,
                         capability=capability, committed=False)
            if isinstance(error, UltraTemporalCleanupError):
                error.committed = False
            raise
        old = (self._matrix, self._eligibility, self._bias, self._bias_eligibility,
               self._row_stability, self._bias_row_stability)
        old_resident, old_resident_bytes = None, 0
        if growth_admission is not None:
            replacement = growth_admission.take_resident_lease()
            if replacement is not None:
                old_resident = self._resident_lease
                old_resident_bytes = self.owned_payload_accounting()["ownedPayloadBytes"] + 4096
                self._resident_lease = replacement
        self._matrix, self._eligibility = matrix, credits
        self._bias, self._bias_eligibility = bias, bias_credits
        self._row_stability, self._bias_row_stability = row_stability, bias_row_stability
        self._pending_stability_events = events
        self._credit_binding, self._bias_credit_binding = credit_binding, bias_credit_binding
        self.revision += 1
        object.__setattr__(snapshot, "learning_committed", True)
        adopted = (matrix, credits, bias, bias_credits, row_stability, bias_row_stability)
        readers = _matrix_readers(*(value for value in old if all(value is not new for new in adopted)))
        extra_leases, extra_bytes, _staged = ([], 0, ()) if growth_admission is None else growth_admission.drain_retirements(abort=False)
        self._retire(_PackedOwnerResources(LeaseGroup((scratch, old_resident, *extra_leases)), readers), old,
                     scratch_size + old_resident_bytes + extra_bytes,
                     capability=capability, committed=True)
        return changed

    def apply_weight_space_updates(self, updates, *, bias=False):
        """Direct discrete edits on an isolated evolution candidate owner.

        Reuse packed26 replacement/paged COW, owner phase and retirement
        accounting. This does not execute a gradient learner or alter topology,
        shared gains, eligibility or metaplastic activity counters.
        """
        if type(updates) is not tuple or not updates or type(bias) is not bool:
            raise ValueError("Ultra weight editing needs an exact nonempty update tuple")
        with self._mutation("weight-space-edit") as capability:
            if "_ultra_native_deferred_step" in self.__dict__:
                raise RuntimeError("Ultra direct edits cannot overlap a deferred learning step")
            original = self._bias if bias else self._matrix
            if original is None:
                raise ValueError("Ultra weight edit selected an absent bias")
            _counter(self.revision + 1, "Ultra direct weight revision")
            size = 65536 + len(updates) * 512
            if not self._paged_activity_state:
                size += original.packed_authoritative_bytes * 3
            scratch = self.resources.acquire(size, "Ultra isolated direct packed weight replacement")
            replacement = None
            try:
                replacement = original.apply_local_updates(updates)
            except BaseException as error:
                abandoned = getattr(error, "result_owner", None)
                self._retire(_PackedOwnerResources(scratch, _matrix_readers(abandoned)), abandoned,
                    size, capability=capability, committed=False)
                raise
            if bias: self._bias = replacement
            else: self._matrix = replacement
            self.revision += 1
            readers = () if replacement is original else _matrix_readers(original)
            self._retire(_PackedOwnerResources(scratch, readers), original, size,
                capability=capability, committed=True)

    def _reset_nap_contacts_in_phase(self, generator, *, zero, capability):
        """Reset an existing native bias-free slot under its joint owner scope.

        The caller owns the complete multi-owner/RNG rollback. Fresh A uses
        the native uniform sign constructor distribution. Strength/resistance,
        eligibility, parallel contacts and row history restart with the native
        constructor state, not a disguised gradient or FP weight master.
        """
        self._require_capability(capability)
        if (type(zero) is not bool or type(generator) is not torch.Generator or generator.device.type != "cpu"
                or self._bias is not None or "_ultra_native_deferred_step" in self.__dict__):
            raise ValueError("Ultra Nap reset needs a quiescent bias-free owner and its private CPU trial RNG")
        _counter(self.revision + 1, "Ultra Nap reset revision")
        _counter(self._epoch + 1, "Ultra Nap reset epoch")
        rows, columns = self.matrix.shape
        count = rows * columns
        size = 65536 if self._paged_activity_state else 65536 + self.matrix.packed_authoritative_bytes * 2 + count * 2 + rows
        scratch = self.resources.acquire(size, "Ultra native Nap contact reset candidate")
        staged = []
        def signs():
            from .ultra_native_construction import RNG_CHUNK
            for first in range(0, count, RNG_CHUNK):
                self._require_capability(capability)
                take = min(RNG_CHUNK, count - first)
                values = None if zero else torch.randint(-1, 2, (take,), dtype=torch.int8, device="cpu", generator=generator)
                for index in range(take): yield 0 if zero else int(values[index].item())
        try:
            if self._paged_activity_state:
                from .ultra_paged_connections import UltraPagedConnectionMatrix
                from .ultra_paged_activity import UltraPagedVector
                from .ultra_torch_paged_state import CREDIT_RANGE, ROW_RANGE, binding
                pool = self.paged_state_pool
                matrix = UltraPagedConnectionMatrix.from_values(pool, rows, columns, signs()); staged.append(matrix)
                credits = UltraPagedVector.zeros(pool, dtype="int16", length=count, value_range=CREDIT_RANGE); staged.append(credits)
                bias_credits = UltraPagedVector.zeros(pool, dtype="int16", length=0, value_range=CREDIT_RANGE); staged.append(bias_credits)
                history = UltraPagedVector.zeros(pool, dtype="uint8", length=rows, value_range=ROW_RANGE); staged.append(history)
                bias_history = UltraPagedVector.zeros(pool, dtype="uint8", length=0, value_range=ROW_RANGE); staged.append(bias_history)
                credit_binding = binding(matrix)
            else:
                matrix = UltraConnectionMatrix.from_values(rows, columns, signs()); staged.append(matrix)
                credits, bias_credits = array("h", [0]) * count, array("h")
                history, bias_history = array("B", [0]) * rows, array("B")
                staged.extend((credits, bias_credits, history, bias_history))
                credit_binding = None
        except BaseException as error:
            abandoned = getattr(error, "result_owner", None)
            self._retire(_PackedOwnerResources(scratch, _matrix_readers(*staged, abandoned)),
                (staged, abandoned), size, capability=capability, committed=False)
            raise
        old = self._owned_payload()
        self._matrix, self._eligibility, self._bias_eligibility = matrix, credits, bias_credits
        self._row_stability, self._bias_row_stability = history, bias_history
        self._credit_binding, self._bias_credit_binding = credit_binding, None
        self._pending_stability_events = 0
        self.revision += 1; self._epoch += 1
        self._retire(_PackedOwnerResources(scratch, _matrix_readers(*old)), old, size,
            capability=capability, committed=True)

    def learn_from_gradient(self, inputs, grad_output, *, snapshot=None, use_bias=False):
        with self._mutation("learn-projection") as capability:
            return self._learn_from_gradient_in_phase(inputs, grad_output, snapshot=snapshot,
                use_bias=use_bias, capability=capability)

    def _learn_from_gradient_in_phase(self, inputs, grad_output, *, snapshot, use_bias, capability):
        self._require_capability(capability)
        owned = snapshot is None
        snapshot = snapshot or self._capture_projection_in_phase(capability=capability)
        try:
            self._validate_activity(inputs, snapshot.matrix.columns)
            self._validate_activity(grad_output, snapshot.matrix.rows)
            if inputs.shape[:-1] != grad_output.shape[:-1]:
                raise ValueError("Ultra local gradient has a different batch geometry")
            batch = math.prod(inputs.shape[:-1])
            if batch == 0:
                return self._empty_learning_in_phase(snapshot, capability=capability)
            if inputs.device.type != "cpu" or grad_output.device.type != "cpu":
                from .ultra_device_projection import learn_projection
                return learn_projection(self, inputs, grad_output, snapshot, use_bias=use_bias, capability=capability)
            def tiles():
                for row in range(0, snapshot.matrix.rows, _ROW_TILE):
                    rows = min(_ROW_TILE, snapshot.matrix.rows - row)
                    for column in range(0, snapshot.matrix.columns, _COLUMN_TILE):
                        columns = min(_COLUMN_TILE, snapshot.matrix.columns - column)
                        release = self.resources.acquire(32768 + rows * columns * 16 +
                            _BATCH_TILE * (rows + columns) * 32, "Ultra bounded loss-gradient tile")
                        try:
                            gradient = torch.zeros((rows, columns), dtype=torch.float64)
                            for start in range(0, batch, _BATCH_TILE):
                                count = min(_BATCH_TILE, batch - start)
                                incoming = _activity(inputs, start, count, column, columns)
                                outgoing = _activity(grad_output, start, count, row, rows)
                                gradient.add_(outgoing.t().matmul(incoming))
                            yield row, column, gradient
                        finally:
                            self._release_lease(release, capability=capability)
            def bias_tiles():
                if snapshot.bias is None or snapshot.bias.shape != (1, snapshot.matrix.rows):
                    raise ValueError("Ultra linear bias companion has incompatible geometry")
                for column in range(0, snapshot.matrix.rows, _COLUMN_TILE):
                    width = min(_COLUMN_TILE, snapshot.matrix.rows - column)
                    lease = self.resources.acquire(32768 + _BATCH_TILE * width * 32,
                                                   "Ultra bounded packed-bias loss-gradient tile")
                    try:
                        gradient = torch.zeros((1, width), dtype=torch.float64)
                        for start in range(0, batch, _BATCH_TILE):
                            count = min(_BATCH_TILE, batch - start)
                            gradient.add_(_activity(grad_output, start, count, column, width).sum(dim=0, keepdim=True))
                        yield 0, column, gradient
                    finally:
                        self._release_lease(lease, capability=capability)
            return self._learn_tiles_in_phase(snapshot, tiles(), bias_tiles=bias_tiles() if use_bias else None,
                                             capability=capability)
        finally:
            if owned:
                self._close_projection_in_phase(snapshot, capability=capability, committed=snapshot.learning_committed)

    def embedding(self, indices, snapshot, *, dtype):
        with self._mutation("immutable-embedding", allow_closed=True) as capability:
            return self._embedding_in_phase(indices, snapshot, dtype=dtype, capability=capability)

    def _embedding_in_phase(self, indices, snapshot, *, dtype, capability):
        self._require_capability(capability)
        if isinstance(indices, torch.Tensor) and indices.device.type != "cpu":
            from .ultra_device_projection import embedding
            return embedding(self, indices, snapshot, dtype=dtype, capability=capability)
        self._validate_indices(indices, snapshot.matrix.rows)
        if dtype not in _FLOAT_DTYPES or snapshot.owner_id != self.owner_id or snapshot.closed:
            raise ValueError("Ultra embedding requires its own snapshot and a floating output dtype")
        matrix = snapshot.matrix
        output = torch.empty((*indices.shape, matrix.columns), dtype=dtype, device=indices.device)
        flat = output.view(indices.numel(), matrix.columns)
        for start in range(0, indices.numel(), _BATCH_TILE):
            count = min(_BATCH_TILE, indices.numel() - start)
            ids = _index_values(indices, start, count)
            for column in range(0, matrix.columns, _COLUMN_TILE):
                width = min(_COLUMN_TILE, matrix.columns - column)
                lease = self.resources.acquire(32768 + count * width * 64, "Ultra touched packed embedding rows")
                try:
                    rows = []
                    for row in ids:
                        values = list(matrix.decode_tile(row, 1, column, width)[0])
                        for contact in matrix.parallel.iter_contacts():
                            if contact.row == row and column <= contact.column < column + width:
                                values[contact.column - column] += contact.weight
                        rows.append(values)
                    values = torch.tensor(rows, dtype=torch.float64).mul_(snapshot.scale)
                    flat[start:start + count, column:column + width].copy_(values.to(dtype=dtype, device=indices.device))
                finally:
                    self._release_lease(lease, capability=capability)
        if not bool(torch.isfinite(output).all().item()):
            raise ValueError("Ultra embedding output overflows its activity dtype")
        return output

    @staticmethod
    def _validate_indices(indices, rows):
        if not isinstance(indices, torch.Tensor) or indices.layout != torch.strided or indices.dtype not in {torch.int32, torch.int64}:
            raise ValueError("Ultra embedding indices must be dense integer tensors")
        for start in range(0, indices.numel(), _BATCH_TILE):
            if any(value < 0 or value >= rows for value in _index_values(indices, start, min(_BATCH_TILE, indices.numel() - start))):
                raise ValueError("Ultra embedding index is out of bounds")

    def learn_embedding_gradient(self, indices, grad_output, *, snapshot=None, padding_idx=None):
        with self._mutation("learn-embedding") as capability:
            return self._learn_embedding_gradient_in_phase(indices, grad_output, snapshot=snapshot,
                padding_idx=padding_idx, capability=capability)

    def _learn_embedding_gradient_in_phase(self, indices, grad_output, *, snapshot, padding_idx, capability):
        self._require_capability(capability)
        owned = snapshot is None
        snapshot = snapshot or self._capture_projection_in_phase(capability=capability)
        try:
            if (isinstance(indices, torch.Tensor) and indices.device.type != "cpu"
                    or isinstance(grad_output, torch.Tensor) and grad_output.device.type != "cpu"):
                from .ultra_device_projection import learn_embedding
                return learn_embedding(self, indices, grad_output, snapshot, padding_idx=padding_idx, capability=capability)
            self._validate_indices(indices, snapshot.matrix.rows)
            self._validate_activity(grad_output, snapshot.matrix.columns)
            if grad_output.shape[:-1] != indices.shape:
                raise ValueError("Ultra embedding gradient has a different index geometry")
            if indices.numel() == 0:
                return self._empty_learning_in_phase(snapshot, capability=capability)
            if padding_idx is not None and (type(padding_idx) is not int or not 0 <= padding_idx < snapshot.matrix.rows):
                raise ValueError("Ultra embedding padding index is invalid")
            def tiles():
                # Keep only touched integer row identities, not a vocabulary-
                # sized floating gradient or dense one-hot input matrix.
                seen_lease = self.resources.acquire(4096 + indices.numel() * 64, "Ultra sparse embedding row identities")
                try:
                    touched = set()
                    for start in range(0, indices.numel(), _BATCH_TILE):
                        touched.update(_index_values(indices, start, min(_BATCH_TILE, indices.numel() - start)))
                    for row in sorted(touched):
                        if row == padding_idx:
                            continue
                        for column in range(0, snapshot.matrix.columns, _COLUMN_TILE):
                            width = min(_COLUMN_TILE, snapshot.matrix.columns - column)
                            lease = self.resources.acquire(32768 + _BATCH_TILE * width * 32,
                                                           "Ultra sparse embedding loss-gradient tile")
                            try:
                                gradient = torch.zeros((1, width), dtype=torch.float64)
                                for start in range(0, indices.numel(), _BATCH_TILE):
                                    count = min(_BATCH_TILE, indices.numel() - start)
                                    ids = _index_values(indices, start, count)
                                    values = _activity(grad_output, start, count, column, width)
                                    for index, token in enumerate(ids):
                                        if token == row:
                                            gradient[0].add_(values[index])
                                yield row, column, gradient
                            finally:
                                self._release_lease(lease, capability=capability)
                finally:
                    self._release_lease(seen_lease, capability=capability)
            return self._learn_tiles_in_phase(snapshot, tiles(), capability=capability)
        finally:
            if owned:
                self._close_projection_in_phase(snapshot, capability=capability, committed=snapshot.learning_committed)

    def _empty_learning(self, snapshot):
        with self._mutation("empty-learning") as capability:
            return self._empty_learning_in_phase(snapshot, capability=capability)

    def _empty_learning_in_phase(self, snapshot, *, capability):
        self._require_capability(capability)
        if snapshot.owner_id != self.owner_id or snapshot.epoch != self._epoch or snapshot.closed:
            raise ValueError("Ultra empty gradient has a stale or foreign owner")
        object.__setattr__(snapshot, "learning_committed", True)
        return 0

    def get_extra_state(self):
        with self._lock:
            self._open()
            if self._paged_activity_state or _matrix_readers(self._matrix, self._bias):
                # Resident eligibility can accompany a paged projection too.
                # Its snapshot pin still invokes external admission callbacks.
                with self._mutation("snapshot-paged-owner") as capability:
                    return self._extra_state_in_phase(capability=capability)
            # Ordinary resident metadata reads have no external callbacks and
            # remain valid inside a resource callback's diagnostic read.
            return self._resident_extra_state()

    def _extra_state_in_phase(self, *, capability):
        self._require_capability(capability)
        if self._paged_activity_state:
            from .ultra_torch_paged_state import snapshot
            return snapshot(self, capability=capability)
        return self._resident_extra_state(capability=capability)

    def _resident_extra_state(self, *, capability=None):
        if _matrix_readers(self._matrix, self._bias):
            self._require_capability(capability)
        return {"format": FORMAT, "version": VERSION, "owner_id": self.owner_id,
            "matrix": self._matrix.snapshot(), "eligibility": _credit_bytes(self._eligibility),
            "bias": None if self._bias is None else self._bias.snapshot(),
            "bias_eligibility": _credit_bytes(self._bias_eligibility),
            "row_stability": self._row_stability.tobytes(),
            "bias_row_stability": self._bias_row_stability.tobytes(),
            "stability_strength": self._packed_stability_strength,
            "pending_stability_events": self._pending_stability_events,
            "scale": self.scale, "learning_rate": self.learning_rate, "revision": self.revision}

    def set_extra_state(self, value, *, _restore_source=None):
        if _restore_source is not None: _restore_source.require_candidate(self, value)
        with self._mutation("restore-packed-state") as capability:
            if self._paged_activity_state:
                self._restore_paged_extra_state(value, capability=capability, _restore_source=_restore_source)
            else:
                self._restore_extra_state(value, capability=capability)

    def _restore_paged_extra_state(self, value, *, capability, _restore_source=None):
        self._require_capability(capability)
        from .ultra_torch_paged_state import prepare_restore
        _counter(self._epoch + 1, "Ultra paged owner restoration epoch")
        prepared = prepare_restore(self, value, capability=capability, _restore_source=_restore_source)
        old = self._owned_payload()
        self._matrix, self._bias = prepared.matrix, prepared.bias
        self._eligibility, self._bias_eligibility = prepared.credits, prepared.bias_credits
        self._row_stability, self._bias_row_stability = prepared.rows, prepared.bias_rows
        self._credit_binding, self._bias_credit_binding = prepared.credit_binding, prepared.bias_credit_binding
        self._scale, self._learning_rate = prepared.scale, prepared.rate
        self._packed_stability_strength, self._pending_stability_events = prepared.strength, prepared.events
        self._activity_dirty_page_limit, self.revision = prepared.dirty_page_limit, prepared.revision
        self._epoch += 1
        self._retire(_PackedOwnerResources(None, _matrix_readers(*old)), old, 0,
                     capability=capability, committed=True)

    def _restore_extra_state(self, value, *, capability):
        self._require_capability(capability)
        if (not isinstance(value, Mapping) or set(value) != _FIELDS or value["format"] != FORMAT or
                type(value["version"]) is not int or value["version"] != VERSION or value["owner_id"] != self.owner_id):
            raise ValueError("Ultra Torch state has another owner or unsupported format")
        scale = _finite(value["scale"], "Ultra projection scale", positive=True)
        rate = _finite(value["learning_rate"], "Ultra local learning rate")
        revision = _counter(value["revision"], "Ultra packed revision")
        strength = _finite(value["stability_strength"], "Ultra effective packed stability strength")
        events = _counter(value["pending_stability_events"], "Ultra pending stability events")
        snapshot = value["matrix"]
        if not isinstance(snapshot, Mapping) or snapshot.get("shape") not in (self._matrix.shape, list(self._matrix.shape)):
            raise ValueError("Ultra Torch restore cannot change projection geometry")
        parallel = snapshot.get("parallel")
        streams = [snapshot.get(name) for name in ("signs", "strengths", "resistance")]
        if not isinstance(parallel, Mapping):
            raise ValueError("Ultra Torch parallel state is incomplete")
        streams.extend(parallel.get(name) for name in ("endpoints", "signs", "strengths", "resistance"))
        if any(type(stream) is not bytes for stream in streams) or len(streams[3]) % 24:
            raise ValueError("Ultra Torch packed state has invalid byte streams")
        count = self._matrix.rows * self._matrix.columns + len(streams[3]) // 24
        bias_snapshot = value["bias"]
        if (bias_snapshot is None) != (self._bias is None):
            raise ValueError("Ultra Torch restore cannot add or remove its bias companion")
        bias, bias_count, bias_size = None, 0, 0
        if bias_snapshot is not None:
            if not isinstance(bias_snapshot, Mapping) or bias_snapshot.get("shape") not in (self._bias.shape, list(self._bias.shape)):
                raise ValueError("Ultra Torch bias restore cannot change companion geometry")
            bias_parallel = bias_snapshot.get("parallel")
            if not isinstance(bias_parallel, Mapping):
                raise ValueError("Ultra Torch restored bias parallel state is incomplete")
            bias_streams = [bias_snapshot.get(name) for name in ("signs", "strengths", "resistance")]
            bias_streams.extend(bias_parallel.get(name) for name in ("endpoints", "signs", "strengths", "resistance"))
            if any(type(stream) is not bytes for stream in bias_streams) or len(bias_streams[3]) % 24:
                raise ValueError("Ultra Torch restored bias has invalid byte streams")
            bias_count = self._bias.columns + len(bias_streams[3]) // 24
            bias_size = sum(len(stream) for stream in bias_streams)
        _counter(self._epoch + 1, "Ultra owner restoration epoch")
        size = sum(len(stream) for stream in streams) + bias_size + (count + bias_count) * 2 + (
            self._matrix.rows + int(bias_snapshot is not None) + 16 + 4096)
        lease = self.resources.acquire(size, "Ultra atomic restored packed authority and eligibility")
        staged = []
        try:
            matrix = UltraConnectionMatrix.from_snapshot(snapshot)
            staged.append(matrix)
            bias = None if bias_snapshot is None else UltraConnectionMatrix.from_snapshot(bias_snapshot)
            staged.append(bias)
            credits = _read_credits(value["eligibility"], count)
            staged.append(credits)
            bias_credits = _read_credits(value["bias_eligibility"], bias_count)
            staged.append(bias_credits)
            row_stability = _read_stability(value["row_stability"], matrix.rows)
            staged.append(row_stability)
            bias_row_stability = _read_stability(value["bias_row_stability"], int(bias is not None))
            staged.append(bias_row_stability)
        except BaseException:
            self._retire(lease, staged, size, capability=capability, committed=False)
            raise
        old, old_lease = self._owned_payload(), self._resident_lease
        old_size = self.owned_payload_accounting()["ownedPayloadBytes"] + 4096
        self._resident_lease = lease
        self._matrix, self._eligibility = matrix, credits
        self._bias, self._bias_eligibility = bias, bias_credits
        self._row_stability, self._bias_row_stability = row_stability, bias_row_stability
        self._packed_stability_strength, self._pending_stability_events = strength, events
        self._scale, self._learning_rate = scale, rate
        self.revision = revision
        self._epoch += 1
        self._retire(_PackedOwnerResources(old_lease, _matrix_readers(old[0], old[1])), old, old_size,
                     capability=capability, committed=True)

    def fork(self, owner_id):
        with self._mutation("fork-packed-state") as capability:
            if not self._paged_activity_state and _matrix_readers(self._matrix, self._bias):
                # This inspection/live-operator combination predates the
                # explicit typed page-state protocol. Do not create a child
                # from a format2 envelope that cannot restore paged streams.
                raise ValueError("forking a paged projection requires explicit paged-integer-v3 owner state")
            state = self._extra_state_in_phase(capability=capability)
            state["owner_id"] = _identifier(owner_id)
            result = UltraTorchMatrixOwner(state["owner_id"], self._matrix, bias=self._bias, scale=self.scale,
                learning_rate=self.learning_rate, executor=self.executor, resources=self.resources,
                paged_state_pool=self._paged_state_pool, activity_dirty_page_limit=self._activity_dirty_page_limit)
            try:
                result.set_extra_state(state)
            except BaseException:
                result.close()
                raise
            result.train(self.training)
            return result

    def _owned_payload(self):
        return (self._matrix, self._bias, self._eligibility, self._bias_eligibility,
                self._row_stability, self._bias_row_stability)

    def close(self):
        with self._mutation("close-packed-state", allow_pending=True, allow_closed=True) as capability:
            if not self._closed:
                old, lease = self._owned_payload(), self._resident_lease
                size = self.owned_payload_accounting()["ownedPayloadBytes"] + 4096
                self._eligibility = array("h")
                self._bias_eligibility = array("h")
                self._row_stability = array("B")
                self._bias_row_stability = array("B")
                self._matrix = None
                self._bias = None
                self._resident_lease = None
                self._closed = True
                self._retire(_PackedOwnerResources(lease, _matrix_readers(*old)), old, size,
                             capability=capability, committed=True)
            else:
                self._retry_retired(capability=capability, committed=True)


class _UltraLinearAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, trigger, owner, use_bias, learn):
        owner._open()
        owner._validate_activity(inputs, owner.matrix.columns)
        snapshot = owner.capture_projection(pinned_activity_bytes=inputs.numel() * inputs.element_size())
        try:
            output = owner.project(inputs, snapshot, use_bias=use_bias)
        except BaseException as error:
            owner._close_failed_projection(snapshot, error)
            raise
        ctx.owner, ctx.snapshot, ctx.use_bias, ctx.learn = owner, snapshot, use_bias, learn
        ctx.save_for_backward(inputs)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (inputs,) = ctx.saved_tensors
        gradient = (ctx.owner.project(grad_output, ctx.snapshot, transpose=True) if ctx.needs_input_grad[0] else None)
        if ctx.learn:
            ctx.owner.learn_from_gradient(inputs, grad_output, snapshot=ctx.snapshot, use_bias=ctx.use_bias)
        return gradient, None, None, None, None


class UltraPackedLinear(nn.Module):
    """Packed26 linear view with an optional separate 1×outputs packed bias."""

    def __init__(self, owner: UltraTorchMatrixOwner, *, bias=None):
        super().__init__()
        if not isinstance(owner, UltraTorchMatrixOwner) or (bias is not None and type(bias) is not bool):
            raise ValueError("Ultra linear requires its own nonempty packed matrix geometry")
        available = owner.bias_matrix is not None
        if bias is not None and bias != available:
            raise ValueError("Ultra linear bias selection must match its canonical packed companion")
        if available and owner.bias_matrix.shape != (1, owner.matrix.rows):
            raise ValueError("Ultra linear bias companion differs from its output geometry")
        self.owner = owner
        self.has_bias = available
        self.in_features = owner.matrix.columns
        self.out_features = owner.matrix.rows

    def forward(self, inputs):
        learn = self.training and self.owner.training and self.owner.learning_rate > 0
        trigger = self.owner._autograd_trigger if learn else self.owner._autograd_trigger.detach()
        return _UltraLinearAutograd.apply(inputs, trigger, self.owner, self.has_bias, learn)

    @torch.no_grad()
    def transpose_projection(self, activity):
        """Same packed26 sensory contacts reversed; a bias has no reverse edge."""
        self.owner._validate_activity(activity, self.out_features)
        snapshot = self.owner.capture_projection(pinned_activity_bytes=activity.numel() * activity.element_size())
        try:
            output = self.owner.project(activity, snapshot, transpose=True, use_bias=False)
        except BaseException as error:
            self.owner._close_failed_projection(snapshot, error)
            raise
        snapshot.close()
        return output

    def get_extra_state(self):
        return {"format": "omni-ultra-torch-linear", "version": VERSION,
                "owner_id": self.owner.owner_id, "bias": self.has_bias,
                "in_features": self.in_features, "out_features": self.out_features}

    def set_extra_state(self, value):
        if value != self.get_extra_state():
            raise ValueError("Ultra linear view configuration or owner differs from its saved state")


class _UltraEmbeddingAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, indices, trigger, owner, dtype, padding_idx, learn):
        snapshot = owner.capture_projection(pinned_activity_bytes=indices.numel() * indices.element_size())
        try:
            output = owner.embedding(indices, snapshot, dtype=dtype)
        except BaseException:
            snapshot.close()
            raise
        ctx.owner, ctx.snapshot, ctx.padding_idx, ctx.learn = owner, snapshot, padding_idx, learn
        ctx.save_for_backward(indices)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        if ctx.learn:
            ctx.owner.learn_embedding_gradient(indices, grad_output, snapshot=ctx.snapshot, padding_idx=ctx.padding_idx)
        return None, None, None, None, None, None


class UltraPackedEmbedding(nn.Module):
    """Touched-row embedding view over the same canonical packed26 owner type."""

    def __init__(self, owner: UltraTorchMatrixOwner, *, padding_idx=None, dtype=torch.float32):
        super().__init__()
        if not isinstance(owner, UltraTorchMatrixOwner) or dtype not in _FLOAT_DTYPES:
            raise ValueError("Ultra embedding requires a packed owner and floating output dtype")
        if padding_idx is not None and (type(padding_idx) is not int or not 0 <= padding_idx < owner.matrix.rows):
            raise ValueError("Ultra embedding padding index is out of range")
        self.owner = owner
        self.padding_idx, self.output_dtype = padding_idx, dtype
        self.num_embeddings, self.embedding_dim = owner.matrix.shape

    def forward(self, indices):
        learn = self.training and self.owner.training and self.owner.learning_rate > 0
        trigger = self.owner._autograd_trigger if learn else self.owner._autograd_trigger.detach()
        return _UltraEmbeddingAutograd.apply(indices, trigger, self.owner, self.output_dtype, self.padding_idx, learn)

    def get_extra_state(self):
        return {"format": "omni-ultra-torch-embedding", "version": VERSION,
                "owner_id": self.owner.owner_id, "padding_idx": self.padding_idx,
                "dtype": str(self.output_dtype), "shape": self.owner.matrix.shape}

    def set_extra_state(self, value):
        if value != self.get_extra_state():
            raise ValueError("Ultra embedding view configuration or owner differs from saved state")


# The fixed-size views below never leave the private ABI invocation. Capture
# definitions here, not from request code (some introspection emits audits).
_F64_SYS, _F64_PROFILE, _F64_TRACE = sys, _tile_runtime.PROFILE, _tile_runtime.TRACE
_f64_profile, _f64_trace = _tile_runtime.profile, _tile_runtime.trace
_F64_STATUS, _F64_CHAR, _F64_CAST = ctypes.c_int, ctypes.c_char_p, ctypes.cast
_F64_SOURCE_BYTES = 8 * _BATCH_TILE * _COLUMN_TILE
_F64_RESULT_BYTES = 8 * _BATCH_TILE * _ROW_TILE
_F64_TORCH_STOCK = (sys.platform == "darwin" and sys.version_info[:3] == (3, 11, 9)
                    and str(torch.__version__) == "2.10.0" and getattr(torch.version, "git_version", None)
                    == "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0")
if _F64_TORCH_STOCK:
    _F64_TENSOR_TYPE = torch.Tensor
    _F64_CAST_ENTRY, _F64_CAST_RESULT = ctypes._cast, ctypes.py_object
    _F64_CAST_ARGS = _F64_CAST_ENTRY.argtypes
    _F64_TORCH_STOCK = (type(_F64_CAST_ARGS) is tuple and _F64_CAST_ARGS == (ctypes.c_void_p, ctypes.py_object, ctypes.py_object)
                        and _F64_CAST_ENTRY.restype is _F64_CAST_RESULT and _F64_CAST_ENTRY.errcheck is None)
    _F64_SOURCE = ctypes.POINTER(ctypes.c_double * (_BATCH_TILE * _COLUMN_TILE))
    _F64_RESULT = ctypes.POINTER(ctypes.c_double * (_BATCH_TILE * _ROW_TILE))
    _F64_FORWARD_VIEWS = tuple((ctypes.POINTER(ctypes.c_double * (count * _COLUMN_TILE)),
                               ctypes.POINTER(ctypes.c_double * (count * _ROW_TILE)),
                               8 * count * _COLUMN_TILE, 8 * count * _ROW_TILE)
                              if count in (32, 48, 64, 96, _BATCH_TILE) else None
                              for count in range(0, _BATCH_TILE + 1, 16))
    _F64_DISPATCH_DEPTH = torch._C._len_torch_dispatch_stack
    _F64_FUNCTION_DEPTH = torch._C._len_torch_function_stack
    _F64_FUNCTORCH_DEPTH = torch._C._functorch.get_dynamic_layer_stack_depth
    _F64_TLS_INCLUDES = torch._C._dispatch_tls_is_dispatch_key_included
    _F64_PRE_DISPATCH = torch._C.DispatchKey.PreDispatch
    _F64_DEFAULT_DEVICE = torch._C._get_default_device
    _F64_DISPATCH_TABLE = torch._C._dispatch_dump_table
    _F64_BUILTIN_PINS = tuple((source, name, getattr(source, name)) for source, name in (
        (torch, "empty"), (torch, "tensor"), (torch, "isfinite"), (torch, "is_grad_enabled"),
        (torch, "is_inference_mode_enabled"), (torch, "is_autocast_enabled"), (math, "isfinite"),
        (torch._C, "_len_torch_dispatch_stack"), (torch._C, "_len_torch_function_stack"),
        (torch._C, "_dispatch_tls_is_dispatch_key_included"), (torch._C, "_get_default_device"),
        (torch._C, "_dispatch_dump_table"), (torch._C._functorch, "get_dynamic_layer_stack_depth")))
    _F64_TORCH_STOCK = _F64_TORCH_STOCK and all(type(fn) is BuiltinFunctionType for _, _, fn in _F64_BUILTIN_PINS)
    _F64_TENSOR_PINS = tuple((name, getattr(torch._C.TensorBase, name)) for name in (
        "__getitem__", "view", "detach", "to", "tolist", "is_contiguous", "is_neg", "is_conj", "stride",
        "storage_offset", "data_ptr", "_base", "shape", "device", "dtype", "all", "item"))
    _F64_PYTHON_PINS = tuple((namespace, name, namespace[name], fn, code, id(code)) for namespace, name, fn in (
        (globals(), "_activity", _activity),
        (globals(), "_f64_tile_entry", _f64_tile_entry),
        (globals(), "_project_f64_tile", _project_f64_tile),
        (vars(_tile_extension), "current_backend_fingerprint", _tile_extension.current_backend_fingerprint),
        (vars(UltraProjectionExecutor), "forward", UltraProjectionExecutor.forward),
        (vars(UltraProjectionExecutor), "_run", UltraProjectionExecutor._run),
        (vars(_tile_kernel.UltraNativeKernel), "forward", _tile_kernel.UltraNativeKernel.forward),
        (vars(_tile_kernel.UltraNativeKernel), "_run", _tile_kernel.UltraNativeKernel._run),
        (vars(_tile_kernel.UltraNativeKernel), "_finish", _tile_kernel.UltraNativeKernel._finish),
        (vars(UltraParallelContacts), "iter_contacts", UltraParallelContacts.iter_contacts),
        (vars(ctypes), "cast", _F64_CAST)) for code in (fn.__code__,))
    _F64_ADJOINT_PINS = tuple((namespace, name, fn, id(fn.__code__)) for namespace, name, fn in (
        (globals(), "_project_f64_adjoint_tile", _project_f64_adjoint_tile),
        (vars(UltraProjectionExecutor), "input_gradient", UltraProjectionExecutor.input_gradient),
        (vars(_tile_kernel.UltraNativeKernel), "input_gradient", _tile_kernel.UltraNativeKernel.input_gradient)))
    # Official arm64 Torch 2.10 CPU kernels used by `_activity` and the output
    # factory. CPP names/slots are tied to the exact installed wheel revision.
    _F64_CPU_DISPATCH = (
        ("aten::view", "/RegisterCPU_3.cpp:6133 [kernel]", "/VariableType_3.cpp:19895 [autograd kernel]"),
        ("aten::slice.Tensor", "/RegisterCompositeExplicitAutograd_0.cpp:10288 [default backend kernel]", "/VariableType_4.cpp:19698 [autograd kernel]"),
        ("aten::detach", "/RegisterCompositeExplicitAutograd_0.cpp:10242 [default backend kernel]", "/VariableTypeManual.cpp:350 [autograd kernel]"),
        ("aten::as_strided", "/RegisterCPU_0.cpp:1823 [kernel]", "/VariableType_0.cpp:18396 [autograd kernel]"),
        ("aten::to.device", "/RegisterCompositeImplicitAutograd_0.cpp:11529 [math kernel]", "/RegisterCompositeImplicitAutograd_0.cpp:11529 [math kernel]"),
        ("aten::_to_copy", "/RegisterCompositeExplicitAutograd_0.cpp:14346 [default backend kernel]", "/VariableType_0.cpp:18396 [autograd kernel]"),
        ("aten::empty_strided", "/RegisterCPU_2.cpp:2479 [kernel]", "/VariableType_2.cpp:20339 [autograd kernel]"),
        ("aten::copy_", "/RegisterCompositeExplicitAutograd_0.cpp:3332 [default backend kernel]", "/VariableTypeManual.cpp:350 [autograd kernel]"),
        ("aten::isfinite", "/RegisterCompositeImplicitAutograd_0.cpp:15475 [math kernel]", "/RegisterCompositeImplicitAutograd_0.cpp:15475 [math kernel]"),
        ("aten::abs", "/RegisterCompositeExplicitAutograd_0.cpp:1737 [default backend kernel]", "/VariableType_1.cpp:17226 [autograd kernel]"),
        ("aten::eq.Tensor", "/RegisterCPU_1.cpp:6100 [kernel]", "/VariableType_0.cpp:18396 [autograd kernel]"),
        ("aten::ne.Scalar", "/RegisterCPU_2.cpp:5931 [kernel]", "/VariableType_1.cpp:17226 [autograd kernel]"),
        ("aten::bitwise_and.Tensor", "/RegisterCPU_1.cpp:6252 [kernel]", "/VariableType_0.cpp:18396 [autograd kernel]"),
        ("aten::all", "/RegisterCPU_0.cpp:6235 [kernel]", "/VariableType_2.cpp:20339 [autograd kernel]"),
        ("aten::item", "/RegisterCompositeImplicitAutograd_0.cpp:11690 [math kernel]", "/RegisterCompositeImplicitAutograd_0.cpp:11690 [math kernel]"),
        ("aten::_local_scalar_dense", "/RegisterCPU_0.cpp:4969 [kernel]", "/VariableType_2.cpp:20339 [autograd kernel]"),
        ("aten::empty.memory_format", "/RegisterCPU_1.cpp:2515 [kernel]", "/VariableType_2.cpp:20339 [autograd kernel]"),
    )


_REPEAT_COUNT_OWNER = UltraTorchMatrixOwner

from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
