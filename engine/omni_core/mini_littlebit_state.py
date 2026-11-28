"""Separate immutable inference and FP32 training streams for a Mini projection.

The owning transaction must admit and serialize these allocations. This
component does not publish checkpoint files or claim whole-brain custody.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
import struct

import numpy as np
import torch

from .mini_littlebit import MiniLayout, MiniPath, pack_payload, validate_payload
from .mini_littlebit_learning import MiniQATLinear, MiniQATPath


def _shapes(layout, bias):
    m, n = layout.rows, layout.cols
    for r in layout.ranks:
        yield from ((m,), (n,), (r,), (m, r), (r, n))
    if bias:
        yield (m,)


@dataclass(frozen=True, slots=True)
class MiniTrainingStreams:
    layout: MiniLayout
    packed_weights: bytes
    packed_bias: bytes | None
    masters: bytes
    master_sha256: str


def _artifact(layout, vectors, bias):
    paths = []
    for pos in range(0, 5 * len(layout.ranks), 5):
        h, g, latent, u, v = vectors[pos:pos + 5]
        sign = lambda values: (1 if value >= 0.0 else -1 for value in values.flat)
        paths.append(MiniPath(h[::layout.scale_group], g[::layout.scale_group], latent, sign(u), sign(v)))
    weights = pack_payload(layout, paths)
    if not bias:
        return weights, None
    raw_bias = bytearray(layout.rows * 2)
    try:
        for index, value in enumerate(vectors[-1]):
            struct.pack_into("<e", raw_bias, 2 * index, value)
    except (OverflowError, struct.error) as error:
        raise ValueError("Mini master bias cannot be represented in FP16") from error
    return weights, bytes(raw_bias)


def _shared_scale_values(values, group):
    return np.repeat(values[::group], group)[:values.size]


def _require_shared_scale_values(values, group):
    # Validate exact master bits, including signed zeros.
    bits = values.view("<u4")
    if not np.array_equal(bits, _shared_scale_values(bits, group)):
        raise ValueError("Mini grouped FP32 masters must repeat the exact shared scale")


def _decode(layout, raw, bias):
    shapes = tuple(_shapes(layout, bias))
    if type(raw) is not bytes or len(raw) != 4 * sum(math.prod(shape) for shape in shapes):
        raise ValueError("Mini FP32 master stream does not match its declared layout")
    values, offset = [], 0
    for index, shape in enumerate(shapes):
        count = math.prod(shape)
        vector = np.frombuffer(raw, dtype="<f4", count=count, offset=offset).reshape(shape)
        if not np.isfinite(vector).all():
            raise ValueError("Mini FP32 master stream must be finite")
        if layout.scale_group != 1 and index < 5 * len(layout.ranks) and index % 5 < 2:
            _require_shared_scale_values(vector, layout.scale_group)
        values.append(vector)
        offset += count * 4
    return values


def freeze_mini_training_state(layout, state):
    if type(layout) is not MiniLayout or type(state) is not MiniQATLinear:
        raise ValueError("Mini state requires an exact layout and QAT projection")
    bias = state.bias is not None
    parameters = tuple(state.parameters())
    shapes = tuple(_shapes(layout, bias))
    if state.scale_group != layout.scale_group or len(parameters) != len(shapes) or any(tuple(p.shape) != s or p.dtype != torch.float32
            for p, s in zip(parameters, shapes)):
        raise ValueError("Mini training parameters do not match the FP32 master layout")
    def canonical_master(index, parameter):
        values = parameter.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
        if layout.scale_group != 1 and index < 5 * len(layout.ranks) and index % 5 < 2:
            if not np.isfinite(values).all():
                raise ValueError("Mini FP32 master stream must be finite")
            values = _shared_scale_values(values, layout.scale_group)
        return values.tobytes()

    raw = b"".join(canonical_master(index, p) for index, p in enumerate(parameters))
    weights, packed_bias = _artifact(layout, _decode(layout, raw, bias), bias)
    return MiniTrainingStreams(layout, weights, packed_bias, raw, sha256(raw).hexdigest())


def restore_mini_training_state(streams):
    if (type(streams) is not MiniTrainingStreams or type(streams.layout) is not MiniLayout
            or type(streams.packed_weights) is not bytes
            or streams.packed_bias is not None and type(streams.packed_bias) is not bytes):
        raise ValueError("Mini restore requires immutable, versioned factor and master streams")
    layout, bias = streams.layout, streams.packed_bias is not None
    if type(streams.masters) is not bytes or sha256(streams.masters).hexdigest() != streams.master_sha256:
        raise ValueError("Mini FP32 master digest does not match the retained snapshot")
    validate_payload(layout, streams.packed_weights)
    values = _decode(layout, streams.masters, bias)
    if _artifact(layout, values, bias) != (streams.packed_weights, streams.packed_bias):
        raise ValueError("Mini packed data does not match its exact FP32 master stream")
    # One caller's restored trainable leaves can never modify shared bytes or
    # another caller's before-image.
    parameters = [torch.from_numpy(value.astype(np.float32, copy=True)).requires_grad_() for value in values]
    primary = MiniQATPath(*parameters[:5])
    residual = MiniQATPath(*parameters[5:10]) if len(layout.ranks) == 2 else None
    return MiniQATLinear(primary, residual, parameters[-1] if bias else None, layout.scale_group)
