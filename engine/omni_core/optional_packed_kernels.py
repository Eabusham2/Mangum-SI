"""Direct packed arithmetic using registered accelerator integer/vector ops.

Learned bytes remain radix3, sign2/state8, or sign2/strength5. Only the current
bounded INTEGER coefficient vector is decoded; no floating weight matrix,
master parameter, replacement network, or CPU projection is constructed.
The plain functions are also exportable stateless runtime-input primitives.
CPU calls are reference-contract tests, never native-accelerator receipts.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
import math
import json
import os
import re
import sys
import threading
import struct

import torch


ROW_TILE, COLUMN_TILE, BATCH_TILE = 32, 256, 128
_BACKENDS = frozenset({"npu", "tpu", "lpu", "xpu"})
_CODECS = frozenset({"basic3", "standard16", "ultra26"})
_KEY = object()
_REGISTRY, _LOCK = {}, threading.RLock()
_XPU_PROVEN_TORCH = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"  # v2.10.0
_XPU_INTEGER_MM = getattr(torch.ops.aten, "_int_mm", None)
_XPU_INT_MM_NATIVE = getattr(_XPU_INTEGER_MM, "default", None)
_XPU_INT_MM_OUT = getattr(_XPU_INTEGER_MM, "out", None)
_XPU_INT_MM_DUMP = getattr(torch._C, "_dispatch_dump", None)
_XPU_STREAM_CURRENT = getattr(getattr(torch, "xpu", None), "current_stream", None)


class NativePackedKernelNotQualified(RuntimeError):
    pass


def _bits(stream, column, bits):
    position = column * bits
    byte, shift = position // 8, position % 8
    value = stream[:, byte].to(dtype=torch.int32)
    if shift + bits > 8:
        value = value + stream[:, byte + 1].to(dtype=torch.int32) * 256
    return torch.remainder(torch.div(value, 1 << shift, rounding_mode="floor"), 1 << bits)


def _coefficients(signs, strengths, *, codec, width, row, rows, column):
    if codec == "basic3":
        raise ValueError("Basic uses its separate canonical 203-bit/group decoder, never radix243 or sign2")
    selected = signs[row:row + rows]
    sign = _bits(selected, column, 2) - 1
    if codec == "standard16":
        gain = 1 if strengths is None else torch.remainder(strengths[row:row + rows, column].to(dtype=torch.int32), 16) + 1
    else:
        gain = _bits(strengths[row:row + rows], column, 5) + 1
    return sign * gain


def _geometry(activity, signs, strengths, *, codec, width, rows, transpose=False):
    if (codec not in _CODECS or type(width) is not int or type(rows) is not int or min(width, rows) < 0
            or activity.ndim != 2 or activity.shape[1] != (rows if transpose else width)
            or signs.dtype != torch.uint8 or not signs.is_contiguous()
            or signs.device != activity.device):
        raise ValueError("packed device projection has invalid codec/activity geometry")
    if codec == "basic3": raise ValueError("Basic geometry belongs to its canonical grouped codec")
    expected = (rows, (width * 2 + 7) // 8)
    if tuple(signs.shape) != expected:
        raise ValueError("packed device signs do not have their canonical codec stride")
    if codec == "basic3":
        if strengths is not None: raise ValueError("plain Basic cannot acquire per-connection strength")
    elif strengths is not None:
        expected = (rows, width) if codec == "standard16" else (rows, (width * 5 + 7) // 8)
        if strengths.dtype != torch.uint8 or tuple(strengths.shape) != expected or strengths.device != activity.device or not strengths.is_contiguous():
            raise ValueError("packed device strength bytes differ from their codec geometry")
    elif codec == "ultra26":
        raise ValueError("Ultra26 requires its actual strength5 stream")


def validate_packed_streams(signs, strengths, *, codec, width, rows, resistance=None):
    """Device validation returns only status scalars, never learned weights."""
    if codec == "basic3":
        from .basic_optional_kernels import validate_basic_streams
        validate_basic_streams(signs, strengths, width=width, rows=rows)
        return
    for row in range(0, rows, ROW_TILE):
        selected = signs[row:row + ROW_TILE]
        for byte in range(0, selected.shape[1], max(1, COLUMN_TILE // 4)):
            chunk = selected[:, byte:byte + max(1, COLUMN_TILE // 4)].to(dtype=torch.int32)
            for shift in (0, 2, 4, 6):
                code = torch.remainder(torch.div(chunk, 1 << shift, rounding_mode="floor"), 4)
                if bool((code == 3).any().item()): raise ValueError("reserved packed sign code")
        if codec == "ultra26":
            selected_strengths = strengths[row:row + ROW_TILE]
            for column in range(width):
                if bool((_bits(selected_strengths, column, 5) > 25).any().item()):
                    raise ValueError("reserved Ultra26 strength code")
            for stream, bits, padding in ((selected, 2, 0x55), (selected_strengths, 5, 0)):
                used = width * bits % 8
                if used and stream.shape[1]:
                    actual = torch.div(stream[:, -1].to(dtype=torch.int32), 1 << used, rounding_mode="floor")
                    if bool((actual != (padding >> used)).any().item()):
                        raise ValueError("noncanonical Ultra packed padding")
    if resistance is not None:
        if resistance.dtype != torch.uint8 or tuple(resistance.shape) != (rows, (width * 4 + 7) // 8):
            raise ValueError("Ultra resistance4 stream differs from its canonical geometry")
        if width % 2 and rows and bool((resistance[:, -1].to(dtype=torch.int32) >= 16).any().item()):
            raise ValueError("noncanonical Ultra resistance padding")


def _unsigned_less(left, right):
    return ((left >= 0) & (right < 0)) | (((left < 0) == (right < 0)) & (left < right))


def _add_signed32_pair(pair, addition):
    low, high = pair[..., 0], pair[..., 1]
    updated = low + addition
    carry = _unsigned_less(updated, low).to(dtype=torch.int32)
    high.add_(torch.where(addition < 0, -1, 0).to(dtype=torch.int32) + carry)
    low.copy_(updated)


def _standard_i8_mm_tile(activity, signs, strengths, *, row, rows, column, columns, mm, mm_out=None, out=None):
    # Group bounded packed coefficients as in TensorFold's tiled GEMM. XPU
    # uses the installed signed-int8 operator, not TensorFold's BF16 math.
    # column is 4-aligned; a partial last byte is trimmed without touching padding.
    packed = signs[row:row + rows, column // 4:(column + columns + 3) // 4].to(dtype=torch.int32)
    codes = torch.stack(tuple(torch.remainder(torch.div(packed, 1 << shift, rounding_mode="floor"), 4)
        for shift in (0, 2, 4, 6)), dim=-1).flatten(1)[:, :columns] - 1
    if strengths is not None:
        gains = torch.remainder(strengths[row:row + rows, column:column + columns].to(dtype=torch.int32), 16) + 1
        codes = codes * gains
    # Even a reserved sign in the unvalidated form yields abs(weight)<=32.
    # A 16-column tile is <=65536 in magnitude; every I32 partial is exact.
    incoming = activity[:, column:column + columns]
    coefficients = codes.to(dtype=torch.int8).T.contiguous()
    return mm(incoming, coefficients) if mm_out is None else mm_out(incoming, coefficients, out=out)


def _xpu_standard_i8_mm(activity, codec):
    if activity.device.type != "xpu" or codec != "standard16" or not __package__:
        return None
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return None
    registered = getattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", None)
    if not callable(registered) or not registered("aten::_int_mm", "XPU"):
        return None
    return torch.ops.aten._int_mm.default


def _xpu_out_observers_clear():
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    from .trusted_backend_extensions import ordinary_native_observers_qualified

    return (ordinary_native_observers_qualified() and sys.gettrace() is None and sys.getprofile() is None
        and getattr(sys, "monitoring", None) is None and not torch.autograd._profiler_enabled()
        and not torch._C._are_functorch_transforms_active() and not torch.jit.is_tracing()
        and not torch.compiler.is_compiling()
        and not torch.overrides._get_current_function_mode_stack()
        and all(vars(type(mode)).get("_packed_xpu_owner") is _KEY
                for mode in _get_current_dispatch_mode_stack()))


def _xpu_standard_i8_mm_out(activity, mm):
    if (activity.device.type != "xpu" or type(activity) is not torch.Tensor
            or mm is not _XPU_INT_MM_NATIVE or _XPU_INT_MM_OUT is None
            or getattr(torch.version, "git_version", None) != _XPU_PROVEN_TORCH
            or getattr(torch._C, "_dispatch_dump", None) is not _XPU_INT_MM_DUMP
            or _XPU_INT_MM_DUMP is None or torch.ops.aten._int_mm.out is not _XPU_INT_MM_OUT
            or _XPU_STREAM_CURRENT is None or torch.xpu.current_stream is not _XPU_STREAM_CURRENT
            or not _xpu_out_observers_clear()):
        return None
    for op in ("aten::_int_mm", "aten::_int_mm.out"):
        # Require the upstream generated XPU leaf, not a backend-wide
        # fallback or a separately installed extension with the same schema.
        if not any(line.startswith("XPU: registered at ") and re.search(
                r"(?:^|/)RegisterXPU_?\d*\.cpp:\d+$", line.split(" :: ", 1)[0].replace("\\", "/"))
                for line in _XPU_INT_MM_DUMP(op).splitlines()):
            return None
    # The allocating v2.10.0 entry delegates to precisely this out kernel.
    # Its oneDNN producer and the carries use the same in-order XPU queue.
    return _XPU_INT_MM_OUT, _XPU_STREAM_CURRENT, _xpu_out_observers_clear


def packed_i8_limbs(activity, signs, strengths, *, codec, width, rows, cancelled=None):
    """Exact signed64 accumulation from bounded int32 products/carries."""
    _geometry(activity, signs, strengths, codec=codec, width=width, rows=rows)
    largest = 1 if codec == "basic3" else 16 if codec == "standard16" else 26
    if activity.dtype != torch.int8 or width > ((1 << 63) - 1) // (128 * largest):
        raise ValueError("packed signed-byte projection cannot have a wrapping signed64 result")
    output = torch.zeros((activity.shape[0], rows, 2), dtype=torch.int32, device=activity.device)
    mm = _xpu_standard_i8_mm(activity, codec)
    reuse = _xpu_standard_i8_mm_out(activity, mm) if mm is not None and width > 16 else None
    for sample in range(0, activity.shape[0], BATCH_TILE):
        if cancelled is not None and cancelled(): raise InterruptedError("optional packed projection cancelled")
        for row in range(0, rows, ROW_TILE):
            if cancelled is not None and cancelled(): raise InterruptedError("optional packed projection cancelled")
            count = min(ROW_TILE, rows - row)
            result = output[sample:sample + BATCH_TILE, row:row + count]
            if mm is not None:
                incoming = activity[sample:sample + BATCH_TILE]
                scratch = scratch_stream = None
                # Use the original cancellation boundary, not a speculative
                # larger tile, and carry each tile into the exact I64 pair.
                for column in range(0, width, 16):
                    if cancelled is not None and cancelled(): raise InterruptedError("optional packed projection cancelled")
                    into = None
                    if reuse is not None:
                        mm_out, current_stream, quiet = reuse
                        # A cancellation callback can install a different
                        # stream/observer. Do not reuse an in-flight buffer
                        # across queues or expose it to that new observer.
                        stream = current_stream(activity.device) if (cancelled is None or quiet()) else None
                        if stream is None or (scratch is not None and stream != scratch_stream):
                            reuse = scratch = None
                        else:
                            if scratch is None:
                                scratch = torch.empty((incoming.shape[0], count), dtype=torch.int32, device=activity.device)
                                scratch_stream = stream
                            into = mm_out
                    addition = _standard_i8_mm_tile(incoming, signs, strengths, row=row, rows=count,
                        column=column, columns=min(16, width - column), mm=mm, mm_out=into, out=scratch)
                    _add_signed32_pair(result, addition)
                if scratch is not None:
                    del addition, scratch
                continue
            for column in range(width):
                if cancelled is not None and column % 16 == 0 and cancelled():
                    raise InterruptedError("optional packed projection cancelled")
                coefficient = _coefficients(signs, strengths, codec=codec, width=width, row=row, rows=count, column=column)
                incoming = activity[sample:sample + BATCH_TILE, column:column + 1].to(dtype=torch.int32)
                _add_signed32_pair(result, incoming * coefficient.unsqueeze(0))
    return output


def packed_float_forward(activity, signs, strengths, *, codec, width, rows):
    if codec == "basic3":
        from .basic_optional_kernels import basic_float_forward
        return basic_float_forward(activity, signs, strengths, width=width, rows=rows)
    _geometry(activity, signs, strengths, codec=codec, width=width, rows=rows)
    if activity.dtype != torch.float32: raise ValueError("optional native floating arithmetic requires float32 activity")
    output = torch.zeros((activity.shape[0], rows), dtype=torch.float32, device=activity.device)
    for sample in range(0, activity.shape[0], BATCH_TILE):
        for row in range(0, rows, ROW_TILE):
            count = min(ROW_TILE, rows - row)
            result = output[sample:sample + BATCH_TILE, row:row + count]
            for column in range(width):
                coefficient = _coefficients(signs, strengths, codec=codec, width=width, row=row, rows=count, column=column)
                result.add_(activity[sample:sample + BATCH_TILE, column:column + 1] * coefficient.unsqueeze(0))
    return output


def packed_float_input_gradient(activity, signs, strengths, *, codec, width, rows):
    if codec == "basic3":
        from .basic_optional_kernels import basic_float_input_gradient
        return basic_float_input_gradient(activity, signs, strengths, width=width, rows=rows)
    _geometry(activity, signs, strengths, codec=codec, width=width, rows=rows, transpose=True)
    if activity.dtype != torch.float32: raise ValueError("optional native input gradient requires float32 activity")
    output = torch.zeros((activity.shape[0], width), dtype=torch.float32, device=activity.device)
    for sample in range(0, activity.shape[0], BATCH_TILE):
        for column in range(width):
            result = output[sample:sample + BATCH_TILE, column]
            for row in range(0, rows, ROW_TILE):
                count = min(ROW_TILE, rows - row)
                coefficient = _coefficients(signs, strengths, codec=codec, width=width, row=row, rows=count, column=column)
                for index in range(count):
                    result.add_(activity[sample:sample + BATCH_TILE, row + index] * coefficient[index])
    return output


def _limbs(value):
    if value.dtype != torch.int64 or not value.is_contiguous():
        raise ValueError("packed signed64 activity must have its original contiguous representation")
    if sys.byteorder != "little": raise NativePackedKernelNotQualified("packed limb storage requires a little-endian backend ABI")
    return value.view(torch.int32).reshape(*value.shape, 2)


def packed_add_contact_column(output, row, activity_i8column, gain):
    if type(gain) is not int or not -26 <= gain <= 26 or activity_i8column.dtype != torch.int8:
        raise ValueError("an independent packed contact requires its original signed-byte activity and bounded gain")
    pair = _limbs(output)[:, row]
    _add_signed32_pair(pair, activity_i8column.to(dtype=torch.int32).reshape(-1) * gain)
    return output


def packed_integer_cat(blocks, dim=-1):
    if not blocks: raise ValueError("packed integer concatenation needs actual activity blocks")
    axis = dim if dim >= 0 else blocks[0].ndim + dim
    joined = torch.cat([_limbs(value) for value in blocks], dim=axis)
    return joined.contiguous().view(torch.int64).reshape(*joined.shape[:-1])


def _urshift(value, shift):
    amount = shift.clamp(1, 31)
    mask = torch.bitwise_left_shift(torch.ones_like(amount), 32 - amount) - 1
    shifted = torch.bitwise_and(torch.bitwise_right_shift(value, amount), mask)
    return torch.where(shift == 0, value, torch.where(shift >= 32, 0, shifted))


def _low_mask(count):
    mask = torch.bitwise_left_shift(torch.ones_like(count), count.clamp(0, 31)) - 1
    return torch.where(count >= 32, -1, mask)


def _top_bit(word):
    # Floating conversion supplies only an exponent estimate. Correct its
    # possible upward rounding against the original unsigned INTEGER word.
    approximate = word.to(dtype=torch.float32) + torch.where(word < 0, 4294967296., 0.)
    bits = approximate.clamp_min(1.).contiguous().view(torch.int32)
    top = (torch.div(bits, 1 << 23, rounding_mode="floor") % 256 - 127).clamp(0, 31)
    threshold = torch.bitwise_left_shift(torch.ones_like(top), top)
    return top - _unsigned_less(word, threshold).to(dtype=torch.int32)


def packed_integer_to_float(value, dtype=torch.float32):
    """Correct nearest-even signed64→FP32 conversion, with no I64 ALU op."""
    return integer_limbs_to_float(_limbs(value), dtype=dtype)


def integer_limbs_to_float(pair, dtype=torch.float32):
    """Same conversion for the native UInt2-style Ultra activity buffer."""
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise NativePackedKernelNotQualified("optional packed activity does not silently reduce float64 precision")
    if pair.dtype != torch.int32 or pair.shape[-1] != 2:
        raise ValueError("signed64 limb activity requires two actual int32 words")
    low, high = pair[..., 0], pair[..., 1]
    negative = high < 0
    magnitude_low = torch.where(negative, -low, low)
    magnitude_high = torch.where(negative, -1 - high + (low == 0).to(dtype=torch.int32), high)
    top = torch.where(magnitude_high != 0, _top_bit(magnitude_high) + 32, _top_bit(magnitude_low))
    shift = (top - 23).clamp_min(0)
    left_amount = (32 - shift).clamp(0, 31)
    combined = torch.bitwise_or(_urshift(magnitude_low, shift),
        torch.where(shift == 0, 0, torch.bitwise_left_shift(magnitude_high, left_amount)))
    significant = torch.where(shift >= 32, _urshift(magnitude_high, shift - 32), combined)
    midpoint_index = (shift - 1).clamp_min(0)
    midpoint_word = torch.where(midpoint_index >= 32, magnitude_high, magnitude_low)
    midpoint = torch.bitwise_and(_urshift(midpoint_word, torch.remainder(midpoint_index, 32)), 1) != 0
    tail = torch.where(midpoint_index >= 32,
        (magnitude_low != 0) | (torch.bitwise_and(magnitude_high, _low_mask(midpoint_index - 32)) != 0),
        torch.bitwise_and(magnitude_low, _low_mask(midpoint_index)) != 0)
    round_up = (shift > 0) & midpoint & (tail | (torch.bitwise_and(significant, 1) != 0))
    significant = significant + round_up.to(dtype=torch.int32)
    overflow = significant == (1 << 24)
    significant = torch.where(overflow, torch.div(significant, 2, rounding_mode="floor"), significant)
    top = top + overflow.to(dtype=torch.int32)
    encoded = (top + 127) * (1 << 23) + torch.remainder(significant, 1 << 23)
    small = magnitude_low.to(dtype=torch.float32).contiguous().view(torch.int32)
    encoded = torch.where(top <= 23, small, encoded)
    encoded = torch.bitwise_or(encoded, torch.where(negative, -2147483648, 0).to(dtype=torch.int32))
    result = encoded.contiguous().view(torch.float32)
    return result.to(dtype=dtype)


@dataclass(frozen=True)
class NativePackedCapability:
    device: str
    identity: tuple
    architectures: tuple
    operations: frozenset
    cpu_fallback_disabled: bool
    _key: object
    _sdk_registration: object = None


def _lpu_sdk_identity():
    """The actual registered provider, not a guessed LPU vendor/package."""
    module = getattr(torch, "lpu", None)
    if module is None:
        return None, "unregistered-lpu"
    provider = getattr(module, "__name__", None)
    if not isinstance(provider, str) or not provider:
        provider = type(module).__module__ + "." + type(module).__qualname__
    version = getattr(module, "__version__", None)
    if not isinstance(version, str) or not version:
        package = sys.modules.get(provider.partition(".")[0])
        version = getattr(package, "__version__", "unreported")
    return module, json.dumps([provider, str(version)], separators=(",", ":"))


def _require_optional_native_operator(torch_module, operation, backend):
    """Reject a generic backend fallback for the actually invoked operator.

    Pure immutable alias/view operators only change tensor metadata. A
    legitimate device-generic composite is explicitly decomposed under the
    same audit so each actual data leaf needs a device-specific kernel. A
    backend-wide CPU fallback is never native-kernel evidence.
    """
    if backend not in {"npu", "tpu", "lpu", "xpu"}:
        raise NativePackedKernelNotQualified("closed optional dispatch requires an exact supported backend")
    label = backend.upper()
    schema = operation._schema
    if not schema.is_mutable and schema.returns and all(result.alias_info is not None for result in schema.returns):
        return
    dispatcher = getattr(torch_module, "_C", None)
    key_for_device = getattr(dispatcher, "_dispatch_key_for_device", None)
    has_kernel = getattr(dispatcher, "_dispatch_has_kernel_for_dispatch_key", None)
    if not callable(key_for_device) or not callable(has_kernel):
        raise NativePackedKernelNotQualified("registered " + label + " has no verifiable native operator dispatch")
    key = str(key_for_device(backend))
    if key == "PrivateUse1":
        registered = getattr(dispatcher, "_get_privateuse1_backend_name", None)
        if not callable(registered) or registered() != backend:
            raise NativePackedKernelNotQualified(label + " does not own the actual registered device dispatch key")
    elif key != label:
        raise NativePackedKernelNotQualified(label + " resolved to a foreign device dispatch key")
    name = schema.name + ("." + schema.overload_name if schema.overload_name else "")
    if has_kernel(name, key):
        return
    for composite in ("CompositeExplicitAutogradNonFunctional", "CompositeExplicitAutograd", "CompositeImplicitAutograd"):
        if has_kernel(name, composite) and callable(getattr(operation, "_op_dk", None)):
            return composite
    raise NativePackedKernelNotQualified("registered " + label + " operator has no native device kernel: " + name)


def _require_lpu_native_operator(torch_module, operation):
    return _require_optional_native_operator(torch_module, operation, "lpu")


def _optional_native_dispatch(device, *, strict_composites=False):
    backend = str(device).split(":", 1)[0]
    if backend not in {"npu", "tpu", "lpu", "xpu"}:
        return nullcontext()
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    class NativeOptionalDispatch(TorchDispatchMode):
        _packed_xpu_owner = _KEY if backend == "xpu" else None

        def __init__(self):
            super().__init__()
            self.composite_depth = 0

        def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            tensors = [value for value in tree_leaves((args, kwargs)) if isinstance(value, torch.Tensor)]
            target = kwargs.get("device")
            selected = (target is not None and str(target).split(":", 1)[0] == backend
                or any(value.device.type == backend for value in tensors))
            # The validator's explicit bounded device-to-prepaid-CPU read is
            # transport, not a CPU arithmetic implementation of an operator.
            cpu_read = (operation._schema.name == "aten::copy_" and args
                and isinstance(args[0], torch.Tensor) and args[0].device.type == "cpu")
            if strict_composites and self.composite_depth and not selected and not cpu_read and tensors:
                schema = operation._schema
                alias = not schema.is_mutable and schema.returns and all(result.alias_info is not None for result in schema.returns)
                if not alias:
                    raise NativePackedKernelNotQualified("selected " + backend.upper() + " composite attempted CPU data arithmetic: " + schema.name)
            if selected and not cpu_read:
                composite = (_require_lpu_native_operator(torch, operation) if backend == "lpu" else
                    _require_optional_native_operator(torch, operation, backend))
                if composite is not None:
                    # _op_dk selects that registered composite directly,
                    # avoiding recursion through the original Python key;
                    # reenter only for its constituent device operations.
                    self.composite_depth += 1
                    try:
                        with self:
                            return operation._op_dk(getattr(torch._C.DispatchKey, composite), *args, **kwargs)
                    finally:
                        self.composite_depth -= 1
            return operation(*args, **kwargs)

    return NativeOptionalDispatch()


def _lpu_native_dispatch(device):
    # Preserve the old gate's scope for existing whole-architecture consumers.
    # The new narrow coprocessor explicitly uses the all-optional gate above.
    return _optional_native_dispatch(device) if str(device).split(":", 1)[0] == "lpu" else nullcontext()


def _sdk_identity(device, snapshot=None):
    backend = str(device).split(":", 1)[0]
    module = sys.modules.get({"npu": "torch_npu", "tpu": "torch_tpu"}.get(backend, "torch"))
    sdk = _lpu_sdk_identity()[1] if backend == "lpu" else getattr(module, "__version__", "registered")
    base = (str(device), "omni-packed-device-v1", str(torch.__version__), sdk,
        os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE") if backend == "npu" else "no-cpu-fallback-route")
    return base + (() if snapshot is None else tuple(snapshot.get(key) for key in
        ("id", "memoryGroupId", "totalBytes", "backend", "executionDevice")))


def native_packed_capability(device, *, architecture="standard16", device_snapshot=None):
    name = str(device)
    with _LOCK: receipt = _REGISTRY.get(name)
    if (receipt is None or receipt._key is not _KEY or architecture not in receipt.architectures
            or receipt.identity[:5] != _sdk_identity(name) or name.split(":", 1)[0] not in _BACKENDS):
        return None
    if name.split(":", 1)[0] == "lpu" and (receipt._sdk_registration is None
            or receipt._sdk_registration is not _lpu_sdk_identity()[0]):
        return None
    if device_snapshot is not None and receipt.identity != _sdk_identity(name, device_snapshot): return None
    return receipt


def _fixture_stream(values, bits, *, padding=0):
    rows = len(values)
    width = len(values[0]) if rows else 0
    stride = (width * bits + 7) // 8
    result = bytearray([padding] * (rows * stride))
    for row, entries in enumerate(values):
        for column, value in enumerate(entries):
            for bit in range(bits):
                offset = column * bits + bit
                where, shift = row * stride + offset // 8, offset % 8
                result[where] = (result[where] & ~(1 << shift)) | (((value >> bit) & 1) << shift)
    return bytes(result)


def _fixture_basic(trits, scales):
    packed, position = 0, 0
    for first in range(0, len(trits), 128):
        group = trits[first:first + 128]
        rank = sum((value + 1) * 3 ** index for index, value in enumerate(group))
        packed |= rank << position
        position += (3 ** len(group) - 1).bit_length()
    return packed.to_bytes((position + 7) // 8, "little"), b"".join(struct.pack("<e", value) for value in scales)


def qualify_native_packed_backend(policy, device, *, cancelled=None, architecture=None):
    """Actual bounded numeric/device validation, never a discovery guess.

    The first constructor/probe uses its existing byte-storage Main grant:
    native arithmetic cannot be its own prerequisite for qualification. No
    neural owner, saved instance, corpus, or model is constructed here.
    """
    name = str(device)
    backend = name.split(":", 1)[0]
    if backend not in _BACKENDS:
        raise NativePackedKernelNotQualified("only registered NPU/TPU/LPU/XPU devices can obtain optional native receipts")
    if backend == "npu" and os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE") != "1":
        raise NativePackedKernelNotQualified("native NPU requires TORCH_NPU_FALLBACK_CPU_DISABLE=1 before SDK import; memory support is separate")
    manager = getattr(policy, "device_resources", None)
    if manager is None:
        raise NativePackedKernelNotQualified("native qualification needs its actual selected device-resource owner")
    from .accelerator_storage import optional_device_snapshot, synchronize_optional_device
    observed = optional_device_snapshot(manager.torch, name)
    if observed.get("tensorStorageSupported") is not True:
        raise NativePackedKernelNotQualified("the selected SDK cannot provide measured byte/tensor storage")
    identity = _sdk_identity(name, observed)
    with _LOCK: old = _REGISTRY.get(name)
    if old is not None and old.identity == identity and (architecture is None or architecture in old.architectures):
        return old
    owner = manager.optional_storage_owner()
    operations, architectures, buffers = set(), [], []
    errors = []
    def boundary():
        if cancelled is not None and cancelled(): raise InterruptedError("native packed qualification cancelled")
    def upload(values, dtype, shape=None):
        boundary()
        value = torch.tensor(values, dtype=dtype, device="cpu")
        if shape is not None: value = value.reshape(shape)
        result = value.to(device=name)
        buffers.append(result)
        return result
    def bytes_tensor(raw, shape):
        return upload(list(raw), torch.uint8, shape)
    def checked(actual, expected, label):
        boundary()
        if str(actual.device) != name:
            raise NativePackedKernelNotQualified(label + " changed the actual arithmetic device")
        if actual.dtype in (torch.float16, torch.bfloat16, torch.float32):
            if not bool(torch.isfinite(actual).all().item()):
                raise NativePackedKernelNotQualified(label + " has nonfinite device activity")
        synchronize_optional_device(manager.torch, name)
        copied = torch.empty_like(expected, device="cpu")
        copied.copy_(actual.detach(), non_blocking=False)
        if not torch.equal(copied, expected):
            raise NativePackedKernelNotQualified(label + " failed exact bounded device qualification")
    signs_values = [[0, 1, 2, 0, 2], [2, 0, 1, 2, 0], [1, 2, 0, 1, 2]]
    input_values = [[-128, 127, -3, 0, 5], [1, -2, 3, -4, 5]]
    gradient_values = [[.5, -.25, .125], [1., .5, -.25]]
    lease, failure = None, None
    with owner._lock:
        owner._begin()
        try:
            boundary()
            lease = owner._reserve(262144, name, "closed packed-kernel numeric qualification", byte_storage=True)
            with torch.no_grad(), _lpu_native_dispatch(name):
                # One coefficient/FP32 epsilon and full signed64 edge cases
                # prevent reduced-precision or floating i64 accumulators from
                # masquerading as the original packed model's arithmetic.
                integer_conversion = False
                try:
                    examples = [0, 1, -1, (1 << 24) + 1, (1 << 24) + 3,
                        (1 << 31) - 1, 1 << 31, -(1 << 31) - 1,
                        (1 << 53) + 17, (1 << 63) - 1, -(1 << 63)]
                    canonical = torch.tensor(examples, dtype=torch.int64)
                    limbs = upload(canonical.view(torch.int32).tolist(), torch.int32).reshape(len(examples), 2)
                    checked(integer_limbs_to_float(limbs), canonical.to(dtype=torch.float32), "signed64 limb conversion")
                    operations.add("integer_to_f32"); integer_conversion = True
                except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
                    errors.append("integer:" + type(error).__name__)
                for codec, largest in (("standard16", 16), ("ultra26", 26)):
                    boundary()
                    try:
                        gains = [[1, largest, 2, 9, largest - 1], [largest, 1, 5, 4, 8], [10, 6, largest, 1, 3]]
                        weights = [[(code - 1) * gain for code, gain in zip(row, strength)]
                                   for row, strength in zip(signs_values, gains)]
                        signs = bytes_tensor(_fixture_stream(signs_values, 2, padding=0x55), (3, 2))
                        if codec == "standard16":
                            auxiliary = upload([[(index * 16) | (gain - 1) for index, gain in enumerate(row)] for row in gains], torch.uint8)
                        else:
                            auxiliary = bytes_tensor(_fixture_stream([[gain - 1 for gain in row] for row in gains], 5), (3, 4))
                        validate_packed_streams(signs, auxiliary, codec=codec, width=5, rows=3)
                        x = upload(input_values, torch.int8)
                        pair = packed_i8_limbs(x, signs, auxiliary, codec=codec, width=5, rows=3)
                        expected = torch.tensor([[sum(a * b for a, b in zip(sample, row)) for row in weights]
                            for sample in input_values], dtype=torch.int64)
                        checked(pair, expected.view(torch.int32).reshape(2, 3, 2), codec + " exact i8 projection")
                        if integer_conversion:
                            checked(integer_limbs_to_float(pair), expected.to(dtype=torch.float32), codec + " exact activity conversion")
                        fp = upload([[1. + 2. ** -20, 0., 0., 0., 0.]], torch.float32)
                        checked(packed_float_forward(fp, signs, auxiliary, codec=codec, width=5, rows=3),
                            torch.tensor([[(1. + 2. ** -20) * row[0] for row in weights]], dtype=torch.float32), codec + " unreduced FP32")
                        gradient = upload(gradient_values, torch.float32)
                        checked(packed_float_input_gradient(gradient, signs, auxiliary, codec=codec, width=5, rows=3),
                            torch.tensor([[sum(sample[row] * weights[row][column] for row in range(3))
                                for column in range(5)] for sample in gradient_values], dtype=torch.float32), codec + " native input gradient")
                        operations.update({codec + "_f32", codec + "_input_gradient_f32", codec + "_i8"})
                        prefix = "standard" if codec == "standard16" else "ultra"
                        operations.update({prefix + "_f32", prefix + "_input_gradient_f32"})
                        if codec == "standard16":
                            # The actual Standard consumer transports I64
                            # activity storage. No I64 arithmetic is required.
                            transported = pair.contiguous().view(torch.int64).reshape(2, 3)
                            checked(transported, expected, "Standard signed64 activity storage")
                            operations.add("standard_i8")
                        if integer_conversion:
                            architectures.append(codec)
                    except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
                        errors.append(codec + ":" + type(error).__name__)
                try:
                    trits = [(-1, 0, 1)[(index * 7 + index // 9) % 3] for index in range(219)]
                    scales = [.5, 1.5]
                    raw, scale_raw = _fixture_basic(trits, scales)
                    packed = bytes_tensor(raw, (len(raw),))
                    scale = bytes_tensor(scale_raw, (len(scale_raw),))
                    x = upload([[.25] * 73, [-.5] * 73], torch.float32)
                    basic = packed_float_forward(x, packed, scale, codec="basic3", width=73, rows=3)
                    weights = [[trits[row * 73 + column] * scales[(row * 73 + column) // 128]
                        for column in range(73)] for row in range(3)]
                    checked(basic, torch.tensor([[sum(sample[column] * weights[row][column] for column in range(73))
                        for row in range(3)] for sample in [[.25] * 73, [-.5] * 73]], dtype=torch.float32), "canonical Basic203 projection")
                    g = upload(gradient_values, torch.float32)
                    checked(packed_float_input_gradient(g, packed, scale, codec="basic3", width=73, rows=3),
                        torch.tensor([[sum(sample[row] * weights[row][column] for row in range(3)) for column in range(73)]
                            for sample in gradient_values], dtype=torch.float32), "canonical Basic203 input gradient")
                    epsilon = upload([[1. + 2. ** -20] + [0.] * 72], torch.float32)
                    checked(packed_float_forward(epsilon, packed, scale, codec="basic3", width=73, rows=3),
                        torch.tensor([[(1. + 2. ** -20) * row[0] for row in weights]], dtype=torch.float32), "Basic unreduced FP32 forward")
                    epsilon_gradient = upload([[1. + 2. ** -20, 0., 0.]], torch.float32)
                    checked(packed_float_input_gradient(epsilon_gradient, packed, scale, codec="basic3", width=73, rows=3),
                        torch.tensor([[(1. + 2. ** -20) * coefficient for coefficient in weights[0]]], dtype=torch.float32), "Basic unreduced FP32 input gradient")
                    architectures.append("basic3"); operations.update({"basic_f32", "basic_input_gradient_f32"})
                except (RuntimeError, ValueError, TypeError, ImportError, NotImplementedError) as error:
                    errors.append("basic3:" + type(error).__name__)
                if "ultra26" in architectures:
                    try:
                        from .optional_projection_library import qualify_projection_library
                        qualify_projection_library(upload, checked, name)
                        from .training_randomness import _optional_rng_functions
                        functions = _optional_rng_functions(manager.torch, torch.device(name))
                        if functions is None: raise NativePackedKernelNotQualified("Ultra exact execution requires real SDK RNG state")
                        getter, setter, getter_argument, index = functions
                        original = getter(getter_argument)
                        if (type(original) is not torch.Tensor or original.device.type != "cpu" or original.dtype != torch.uint8
                                or original.ndim != 1 or not original.is_contiguous()):
                            raise NativePackedKernelNotQualified("Ultra SDK RNG does not expose canonical CPU byte state")
                        setter(original, index)
                        if not torch.equal(getter(getter_argument), original):
                            raise NativePackedKernelNotQualified("Ultra SDK RNG state setter did not roundtrip")
                        operations.update({"ultra_embedding", "ultra_contact_add", "ultra_raw_views", "ultra_rng_state"})
                    except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
                        architectures.remove("ultra26"); errors.append("ultra-surface:" + type(error).__name__)
                if "standard16" in architectures:
                    try:
                        from .training_randomness import _optional_rng_functions
                        functions = _optional_rng_functions(manager.torch, torch.device(name))
                        if functions is None:
                            raise NativePackedKernelNotQualified("Standard private training requires the SDK RNG state API")
                        get_state, set_state, getter_argument, index = functions
                        original = get_state(getter_argument)
                        if (type(original) is not torch.Tensor or original.device.type != "cpu" or original.dtype != torch.uint8
                                or original.ndim != 1 or not original.is_contiguous()):
                            raise NativePackedKernelNotQualified("Standard SDK RNG state must be its exact canonical CPU bytes")
                        try:
                            private = torch.Generator(device=name)
                            private.manual_seed(9187)
                            state = private.get_state()
                            first = torch.rand((4,), generator=private, device=name)
                            if torch.equal(private.get_state(), state):
                                raise NativePackedKernelNotQualified("private accelerator RNG did not advance its actual state")
                            private.set_state(state)
                            repeated = torch.rand((4,), generator=private, device=name)
                            checked(repeated, first.detach().to(device="cpu"), "Standard private device RNG roundtrip")
                            buffers.extend((first, repeated))
                        finally: set_state(original, index)
                        operations.add("standard_rng_state")
                    except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
                        architectures.remove("standard16"); errors.append("standard-rng:" + type(error).__name__)
                if not architectures:
                    raise NativePackedKernelNotQualified("selected SDK did not qualify the actual packed operators: " + ",".join(errors))
                receipt = NativePackedCapability(name, identity, tuple(architectures), frozenset(operations),
                    backend != "npu" or os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE") == "1", _KEY,
                    _lpu_sdk_identity()[0] if backend == "lpu" else None)
                with _LOCK: _REGISTRY[name] = receipt
                return receipt
        finally:
            try:
                buffers.clear()
                if lease is not None:
                    try: lease.release(); owner._leases.pop(lease.native.token, None)
                    except BaseException as error:
                        error.retirement_owner = owner
                        raise
            finally:
                owner._busy = False


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
    _register_direct_native_helpers(globals())
