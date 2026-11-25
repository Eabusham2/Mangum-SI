"""Backend-dispatched Ultra device primitives over bounded packed inputs.

This preserves the existing Metal consumer ABI/tiling, using Torch integer
and FP32 vector operators on a registered optional accelerator. Shape and
coordinate constants originate with the caller; learned coefficients and
activity never return to CPU for arithmetic.
"""
from __future__ import annotations

import weakref
import threading

import torch

from .optional_packed_kernels import (_bits, _add_signed32_pair,
    integer_limbs_to_float, packed_float_forward, packed_float_input_gradient)


_CONTROLS, _CONTROL_LOCK = {}, threading.RLock()


def bind_control_tensor(value, numbers):
    key = id(value)
    def retire(reference):
        with _CONTROL_LOCK:
            current = _CONTROLS.get(key)
            if current is not None and current[0] is reference: _CONTROLS.pop(key, None)
    reference = weakref.ref(value, retire)
    with _CONTROL_LOCK: _CONTROLS[key] = (reference, tuple(numbers))
    return value


def _control(value):
    with _CONTROL_LOCK: record = _CONTROLS.get(id(value))
    if record is None or record[0]() is not value:
        raise ValueError("optional native kernel requires its original caller-owned coordinate/shape constants")
    return record[1]


def _status(error, value):
    error.bitwise_or_((~torch.isfinite(value)).any().to(dtype=torch.int32).reshape(1))


def _signed_words(value):
    return torch.stack((value.to(dtype=torch.int32), torch.where(value < 0, -1, 0).to(dtype=torch.int32)), -1)


class OptionalProjectionLibrary:
    """No parameters or master weights: stateless runtime-input primitives."""
    def __init__(self, device): self.device = str(device)

    def ultra26_forward_f32(self, output, incoming, signs, strengths, shape, **_launch):
        width, rows, _samples = _control(shape)
        output.copy_(packed_float_forward(incoming, signs.reshape(rows, (width * 2 + 7) // 8),
            strengths.reshape(rows, (width * 5 + 7) // 8), codec="ultra26", width=width, rows=rows))

    def ultra26_input_gradient_f32(self, output, incoming, signs, strengths, shape, **_launch):
        width, rows, _samples = _control(shape)
        output.copy_(packed_float_input_gradient(incoming, signs.reshape(rows, (width * 2 + 7) // 8),
            strengths.reshape(rows, (width * 5 + 7) // 8), codec="ultra26", width=width, rows=rows))

    def _gather(self, output, incoming, offsets, shape, error, **_launch):
        width, count, stride = _control(shape)
        # Address constants, not learned values. Their GPU tensors remain
        # the actual index operands; only static index-width choice is host.
        dtype = torch.int64 if max(_control(offsets), default=0) + width * stride > 0x7fffffff else torch.int32
        where = offsets.to(dtype=dtype).reshape(count, 1)
        if dtype == torch.int64:
            where = torch.where(where < 0, where + (1 << 32), where)
        columns = torch.arange(width, device=incoming.device, dtype=dtype).reshape(1, width)
        values = incoming.index_select(0, (where + columns * stride).reshape(-1)).reshape(count, width)
        output.copy_(values.to(dtype=torch.float32)); _status(error, output)

    ultra_device_gather_f32 = _gather
    ultra_device_gather_f16 = _gather
    ultra_device_gather_bf16 = _gather

    def _indices(self, output, incoming, offsets, **_launch):
        dtype = torch.int64 if max(_control(offsets), default=0) > 0x7fffffff else torch.int32
        where = offsets.to(dtype=dtype)
        if dtype == torch.int64: where = torch.where(where < 0, where + (1 << 32), where)
        output.copy_(incoming.index_select(0, where).to(dtype=output.dtype))

    ultra_device_indices_i32 = _indices
    ultra_device_indices_i64 = _indices

    def _store(self, output, incoming, shape, scale, error, *, integer=False):
        width, count, start, _stride, column, add, broadcast = _control(shape)
        values = integer_limbs_to_float(incoming) if integer else incoming
        if broadcast: values = values.reshape(1, width).expand(count, width)
        values = (values * scale[0]).to(dtype=output.dtype)
        target = output.reshape(-1, output.shape[-1])[start:start + count, column:column + width]
        if add: target.add_(values)
        else: target.copy_(values)
        _status(error, target)

    def ultra_device_store_f32(self, output, incoming, shape, scale, error, **_launch):
        self._store(output, incoming, shape, scale, error)
    ultra_device_store_f16 = ultra_device_store_f32
    ultra_device_store_bf16 = ultra_device_store_f32

    def ultra_device_integer_store_f32(self, output, incoming, shape, scale, error, **_launch):
        self._store(output, incoming, shape, scale, error, integer=True)
    ultra_device_integer_store_f16 = ultra_device_integer_store_f32
    ultra_device_integer_store_bf16 = ultra_device_integer_store_f32

    def ultra_device_repeat_f32(self, output, incoming, endpoints, signs, strengths, shape, error, **_launch):
        width, rows, _samples, contacts, transpose = _control(shape)
        positions = _control(endpoints)
        sign_stream = signs.reshape(1, (contacts * 2 + 7) // 8)
        strength_stream = strengths.reshape(1, (contacts * 5 + 7) // 8)
        for index in range(contacts):
            row, column = positions[index * 2:index * 2 + 2]
            gain = (_bits(sign_stream, index, 2) - 1) * (_bits(strength_stream, index, 5) + 1)
            output[:, column if transpose else row].add_(incoming[:, row if transpose else column] * gain[0])
        _status(error, output)

    def ultra_device_embedding_base(self, output, signs, strengths, shape, **_launch):
        width, rows, _unused = _control(shape)
        signs = signs.reshape(rows, (width * 2 + 7) // 8)
        strengths = strengths.reshape(rows, (width * 5 + 7) // 8)
        for column in range(width):
            gain = (_bits(signs, column, 2) - 1) * (_bits(strengths, column, 5) + 1)
            output[:, column].copy_(_signed_words(gain))

    def ultra_device_embedding_repeat(self, output, endpoints, signs, strengths, shape, error, **_launch):
        _width, _rows, contacts = _control(shape)
        positions = _control(endpoints)
        sign_stream = signs.reshape(1, (contacts * 2 + 7) // 8)
        strength_stream = strengths.reshape(1, (contacts * 5 + 7) // 8)
        for index in range(contacts):
            row, column = positions[index * 2:index * 2 + 2]
            gain = (_bits(sign_stream, index, 2) - 1) * (_bits(strength_stream, index, 5) + 1)
            pair = output[row, column]
            high = pair[1].clone()
            updated = pair[0] + gain[0]
            carry = (((updated >= 0) & (pair[0] < 0)) | (((updated < 0) == (pair[0] < 0)) & (updated < pair[0]))).to(torch.int32)
            new_high = high + torch.where(gain[0] < 0, -1, 0).to(torch.int32) + carry
            overflow = ((high < 0) == (gain[0] < 0)) & ((new_high < 0) != (high < 0))
            error.bitwise_or_(overflow.to(torch.int32).reshape(1))
            pair[0].copy_(updated); pair[1].copy_(new_high)

    def ultra_device_gradient(self, output, incoming, gradient, shape, error, **_launch):
        width, rows, samples = _control(shape)
        # This is a bounded DERIVATIVE tile, never a learned-weight matrix.
        for sample in range(samples):
            output.add_(gradient[sample].reshape(rows, 1) * incoming[sample].reshape(1, width))
        _status(error, output)

    def ultra_device_bias_gradient(self, output, gradient, shape, error, **_launch):
        _width, samples = _control(shape)
        for sample in range(samples): output.add_(gradient[sample].reshape(1, -1))
        _status(error, output)

    def ultra_device_embedding_gradient(self, output, gradient, indices, target, shape, error, **_launch):
        _width, samples = _control(shape)
        for sample in range(samples):
            output.add_(torch.where(indices[sample] == target[0], gradient[sample], 0))
        _status(error, output)


def qualify_projection_library(upload, checked, device):
    """Closed small numerical surface used before an Ultra26 receipt."""
    library = OptionalProjectionLibrary(device)
    def control(values): return bind_control_tensor(upload(values, torch.int32), values)
    source = upload([float(value) for value in range(12)], torch.float32)
    error = upload([0], torch.int32)
    gathered = upload([[0.] * 3 for _ in range(2)], torch.float32)
    library.ultra_device_gather_f32(gathered, source, control([1, 5]), control([3, 2, 2]), error)
    checked(gathered, torch.tensor([[1., 3., 5.], [5., 7., 9.]]), "Ultra bounded indexed gather")
    derivative = upload([[0.] * 3 for _ in range(2)], torch.float32)
    gradient = upload([[.5, -.25], [1., .125]], torch.float32)
    library.ultra_device_gradient(derivative, gathered, gradient, control([3, 2, 2]), error)
    checked(derivative, torch.tensor([[5.5, 8.5, 11.5], [.375, .125, -.125]]), "Ultra native derivative product")
    raw = source.detach().as_strided((12,), (1,), 0).view(torch.uint8)
    checked(raw, torch.arange(12, dtype=torch.float32).view(torch.uint8), "Ultra exact native storage views")
    # Construct through the same canonical fixture encoder (not arbitrary
    # expanded weights), including independently repeated contacts.
    from .optional_packed_kernels import _fixture_stream
    signs = upload(list(_fixture_stream([[0, 2, 1]], 2, padding=0x55)), torch.uint8)
    strengths = upload(list(_fixture_stream([[0, 25, 8]], 5)), torch.uint8)
    pairs = upload([[[0, 0] for _ in range(3)]], torch.int32)
    library.ultra_device_embedding_base(pairs, signs, strengths, control([3, 1, 0]))
    library.ultra_device_embedding_repeat(pairs, control([0, 0, 0, 0]),
        upload(list(_fixture_stream([[2, 0]], 2, padding=0x55)), torch.uint8),
        upload(list(_fixture_stream([[25, 0]], 5)), torch.uint8), control([3, 1, 2]), error)
    checked(integer_limbs_to_float(pairs), torch.tensor([[24., 26., 0.]]), "Ultra independent exact embedding contacts")
    output = upload([[0.] * 5, [0.] * 5], torch.float32)
    library.ultra_device_integer_store_f32(output, pairs, control([3, 2, 0, 5, 1, 1, 1]), upload([.5], torch.float32), error)
    checked(output, torch.tensor([[0., 12., 13., 0., 0.], [0., 12., 13., 0., 0.]]), "Ultra scaled bias placement")
    checked(error, torch.zeros(1, dtype=torch.int32), "Ultra native finite/overflow status")
