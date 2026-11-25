"""Closed Ultra26 projection operators for measured, transient device work.

The original immutable packed contacts remain authoritative. Only one bounded
integer coefficient vector is decoded at a time; no expanded floating learned
matrix, model replica, optimizer or new learning state is constructed.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch

from .cooperative_projection import _GpuRunner, _physical, _sync
from .measured_cooperative_search import CandidateUnavailable
from .optional_packed_kernels import NativePackedKernelNotQualified
from .ultra_connections import UltraConnectionMatrix


CPU_LAW = "ultra26-original-cpu-f64-v1"
DEVICE_LAW = "ultra26-native-f32-v1"
_KEY = object()


def _check(cancelled):
    if cancelled(): raise InterruptedError("Ultra measured operator stopped")


def same_projection_bits(value, reference):
    if value.dtype != reference.dtype or value.shape != reference.shape or value.device != reference.device:
        return False
    if not value.is_floating_point():
        return torch.equal(value, reference)
    # Exact candidate output tensors are already contiguous. A byte view
    # does not allocate another result or treat +0 and -0 as interchangeable.
    if not value.is_contiguous() or not reference.is_contiguous(): return False
    try:
        return torch.equal(value.reshape(-1).view(torch.uint8), reference.reshape(-1).view(torch.uint8))
    except (NativePackedKernelNotQualified, NotImplementedError):
        return False  # An unsupported proof never authorizes a faster route.


def _code(stream, row, column, columns, bits):
    stride = (columns * bits + 7) // 8
    position, shift = column * bits // 8, column * bits % 8
    selected = stream.reshape(-1, stride)[row:row + 1, position].to(torch.int32)
    if shift + bits > 8:
        selected = selected + stream.reshape(-1, stride)[row:row + 1, position + 1].to(torch.int32) * 256
    return torch.remainder(torch.div(selected, 1 << shift, rounding_mode="floor"), 1 << bits).reshape(())


def _column_codes(stream, column, rows, columns, bits):
    stride = (columns * bits + 7) // 8
    position, shift = column * bits // 8, column * bits % 8
    selected = stream.reshape(rows, stride)[:, position].to(torch.int32)
    if shift + bits > 8: selected = selected + stream.reshape(rows, stride)[:, position + 1].to(torch.int32) * 256
    return torch.remainder(torch.div(selected, 1 << shift, rounding_mode="floor"), 1 << bits)


def _row_codes(stream, row, columns, bits):
    stride = (columns * bits + 7) // 8
    positions = torch.arange(columns, dtype=torch.int32, device=stream.device) * bits
    indices, shifts = torch.div(positions, 8, rounding_mode="floor"), torch.remainder(positions, 8)
    selected = stream.reshape(-1, stride)[row].to(torch.int32)
    low, high = selected.index_select(0, indices), selected.index_select(0, (indices + 1).clamp_max(stride - 1))
    combined = low + torch.where(shifts + bits > 8, high * 256, 0)
    divisors = torch.bitwise_left_shift(torch.ones_like(shifts), shifts)
    return torch.remainder(torch.div(combined, divisors, rounding_mode="floor"), 1 << bits)


def packed_tile(incoming, signs, strengths, *, rows, columns, transpose, law,
                parallel_signs=None, parallel_strengths=None, endpoints=(), cancelled=lambda: False):
    """Original column/row accumulation order over packed runtime operands.

    CPU invocation is a numeric reference, not a hardware receipt. Each result
    is a bounded activity tile; coefficients stay integer even for F64 math.
    """
    dtype = torch.float64 if law == CPU_LAW else torch.float32 if law == DEVICE_LAW else None
    if (dtype is None or type(incoming) is not torch.Tensor or incoming.ndim != 2
            or incoming.dtype != dtype or incoming.shape[1] != (rows if transpose else columns)
            or signs.dtype != torch.uint8 or strengths.dtype != torch.uint8
            or signs.device != incoming.device or strengths.device != incoming.device
            or signs.numel() != rows * ((columns * 2 + 7) // 8)
            or strengths.numel() != rows * ((columns * 5 + 7) // 8)):
        raise ValueError("Ultra routed tile changed its packed geometry or numerical law")
    output = torch.zeros((incoming.shape[0], columns if transpose else rows), dtype=dtype, device=incoming.device)
    if not incoming.shape[0] or not rows or not columns: return output
    for position in range(rows if transpose else columns):
        _check(cancelled)
        if transpose:
            weight = (_row_codes(signs, position, columns, 2) - 1) * (_row_codes(strengths, position, columns, 5) + 1)
        else:
            weight = (_column_codes(signs, position, rows, columns, 2) - 1) * (_column_codes(strengths, position, rows, columns, 5) + 1)
        output.add_(incoming[:, position:position + 1] * weight.reshape(1, -1))
    if endpoints:
        if parallel_signs is None or parallel_strengths is None:
            raise ValueError("Ultra repeated contacts lost their independent packed streams")
        for index, (row, column) in enumerate(endpoints):
            _check(cancelled)
            weight = (_code(parallel_signs, 0, index, len(endpoints), 2) - 1) * (
                _code(parallel_strengths, 0, index, len(endpoints), 5) + 1)
            target, source = (column, row) if transpose else (row, column)
            output[:, target].add_(incoming[:, source] * weight)
    return output


def _bytes(raw):
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8) if raw else torch.empty((0,), dtype=torch.uint8)


def cpu_tile(matrix, incoming, *, transpose, law, executor=None, cancelled=lambda: False):
    _check(cancelled)
    if law == CPU_LAW and executor is not None:
        method = executor.input_gradient if transpose else executor.forward
        return torch.tensor(method(matrix, incoming.tolist()), dtype=torch.float64)
    endpoints = tuple((item.row, item.column) for item in matrix.parallel.iter_contacts())
    return packed_tile(incoming, _bytes(matrix.signs), _bytes(matrix.strengths), rows=matrix.rows, columns=matrix.columns,
        transpose=transpose, law=law, parallel_signs=_bytes(matrix.parallel.signs),
        parallel_strengths=_bytes(matrix.parallel.strengths), endpoints=endpoints, cancelled=cancelled)


@dataclass(frozen=True)
class _Receipt:
    identity: tuple
    law: str
    key: object
    source_contract: object = None


class UltraOperatorRunner:
    """Exact Main transport custody plus an independent Ultra numeric proof."""
    def __init__(self, policy, row):
        self.transport, self.row = _GpuRunner(policy, row), dict(row)
        self.receipts = {}

    @property
    def device(self): return self.transport.device

    def identity(self):
        from .optional_packed_kernels import _sdk_identity
        backend = self.device.split(":", 1)[0]
        sdk = _sdk_identity(self.device, self.row) if backend in {"npu", "tpu", "lpu", "xpu"} else ()
        return (_physical(self.row), str(torch.__version__), str(getattr(torch.version, "hip", None)), sdk)

    def _run(self, matrix, incoming, transpose, law, cancelled):
        if type(matrix) is not UltraConnectionMatrix or incoming.device.type != "cpu":
            raise ValueError("Ultra device operator needs its actual resident packed tile and bounded CPU activity")
        dtype = torch.float64 if law == CPU_LAW else torch.float32
        if incoming.dtype != dtype: raise ValueError("Ultra routed activity cannot silently change precision")
        if self.device.startswith("npu:"):
            import os
            if os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE") != "1":
                raise CandidateUnavailable("Ultra NPU operator requires native CPU fallback disabled")
        endpoint_rows = tuple((contact.row, contact.column) for contact in matrix.parallel.iter_contacts())
        inputs = (_bytes(matrix.signs), _bytes(matrix.strengths), _bytes(matrix.parallel.signs), _bytes(matrix.parallel.strengths))
        amount = incoming.numel() * incoming.element_size() + sum(value.numel() for value in inputs)
        amount += incoming.shape[0] * (matrix.columns if transpose else matrix.rows) * incoming.element_size() + 2 * 1024 * 1024
        def compute(window):
            from .optional_packed_kernels import _optional_native_dispatch
            guard = (_optional_native_dispatch(self.device, strict_composites=True)
                if self.device.split(":", 1)[0] in {"npu", "tpu", "lpu", "xpu"} else nullcontext())
            with guard:
                values = window.keep(incoming.to(device=self.device, copy=True))
                encoded = tuple(window.keep(value.to(device=self.device, copy=True)) for value in inputs)
                if str(values.device).replace("mps:0", "mps") != self.device:
                    raise RuntimeError("Ultra operator did not execute on its requested physical runtime")
                result = window.keep(packed_tile(values, encoded[0], encoded[1], rows=matrix.rows, columns=matrix.columns,
                    transpose=transpose, law=law, parallel_signs=encoded[2], parallel_strengths=encoded[3],
                    endpoints=endpoint_rows, cancelled=cancelled))
                output = result.to(device="cpu", copy=True)
                _sync(self.device); _check(cancelled)
                if output.dtype != dtype or tuple(output.shape) != (incoming.shape[0], matrix.columns if transpose else matrix.rows):
                    raise RuntimeError("Ultra operator returned a different precision or output extent")
                return output
        return self.transport.run_owned(amount, compute, cleanup_files=(__file__,))

    def qualify(self, law, cancelled=lambda: False, *, reference=None):
        identity = self.identity()
        native = getattr(reference, "native", None)
        source_contract = ("cpu-abi2", getattr(native, "sha256", None)) if law == CPU_LAW else DEVICE_LAW
        receipt = self.receipts.get(law)
        if (receipt is not None and receipt.key is _KEY and receipt.identity == identity
                and receipt.source_contract == source_contract): return
        matrix = UltraConnectionMatrix.from_values(2, 3, (1, 1, 1, -1, 1, -1), (1, 1, 1, 26, 9, 17))
        matrix = matrix.with_parallel_contact(1, 0, sign=1, strength=25).with_parallel_contact(1, 0, sign=-1, strength=3)
        dtype = torch.float64 if law == CPU_LAW else torch.float32
        values = torch.tensor([[2 ** 24, 1, -(2 ** 24)], [-128, 127, -1]], dtype=dtype)
        gradient = torch.tensor([[2, -3], [1, 7]], dtype=dtype)
        for transpose, activity in ((False, values), (True, gradient)):
            expected = cpu_tile(matrix, activity, transpose=transpose, law=law, executor=reference, cancelled=cancelled)
            actual = self._run(matrix, activity, transpose, law, cancelled)
            if not same_projection_bits(expected, actual):
                raise CandidateUnavailable("Ultra operator failed its original accumulation/parallel-contact law")
        if law == CPU_LAW and self._run(UltraConnectionMatrix.from_values(1, 3, (1, 1, 1)),
                values[:1], False, law, cancelled)[0, 0].item() != 1.0:
            raise CandidateUnavailable("Ultra operator narrowed the original CPU double accumulator")
        if law == CPU_LAW:
            boundary = UltraConnectionMatrix.from_values(1, 2, (1, 1), (1, 26))
            activity = torch.tensor([[-26., 1. + 2. ** -52]], dtype=torch.float64)
            expected = cpu_tile(boundary, activity, transpose=False, law=law, executor=reference, cancelled=cancelled)
            if not same_projection_bits(expected, self._run(boundary, activity, False, law, cancelled)):
                raise CandidateUnavailable("Ultra operator cannot preserve the actual CPU ABI multiply/add rounding")
        self.receipts[law] = _Receipt(identity, law, _KEY, source_contract)

    def execute(self, matrix, incoming, *, transpose, law, cancelled=lambda: False):
        receipt = self.receipts.get(law)
        if receipt is None or receipt.key is not _KEY or receipt.identity != self.identity():
            raise CandidateUnavailable("Ultra operator has no current law-qualified native receipt")
        return self._run(matrix, incoming, transpose, law, cancelled)

    def close(self):
        self.transport.close(); self.receipts.clear()
