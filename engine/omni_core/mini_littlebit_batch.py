"""Opt-in CPU batching candidate for packed Mini LittleBit projections."""

from functools import reduce
import math
from operator import add, mul
from typing import Iterable

from .acceleration import acceleration_enabled
from .mini_littlebit import MiniLayout, _exact, _scales, _segments, _sign, _validated_view
from .mini_littlebit_ops import PackedMiniProjection
from .mini_native_kernel import installed_mini_cpu_kernel


MAX_BATCH_SIZE = 32


def _ordered_dot(signs, values):
    # The reference multiplies each element and adds it separately, starting
    # at +0.0. In particular, Python's sum() can compensate or reorder floats.
    return reduce(add, map(mul, signs, values), 0.0)


def batch_forward(
    layout: MiniLayout, payload: bytes, inputs: Iterable[Iterable[float]],
) -> tuple[tuple[float, ...], ...]:
    """Apply one packed projection to at most 32 input vectors, in input order.

    Validate an immutable bytes payload once, decode each path's scales once,
    and reuse a single factor sign row across inputs. No expanded factors or
    dense weight matrix are retained.
    """
    return _batch_forward(layout, payload, inputs, native_tried=False)


def batch_forward_snapshot(projection: PackedMiniProjection, inputs):
    """The caller owns the validated immutable source and normalized f64 rows."""
    native = installed_mini_cpu_kernel() if acceleration_enabled() else None
    if native is not None and type(projection) is PackedMiniProjection:
        # The native operation validates the payload itself; don't scan the
        # same published bytes a third time before calling it.
        result = native.project(projection.layout, projection.payload, inputs)
        if result is not None:
            return result
        return _batch_forward(projection.layout, projection.payload, inputs, native_tried=True)
    return batch_forward(projection.layout, projection.payload, inputs)


def _batch_forward(layout, payload, inputs, *, native_tried):
    if type(payload) is not bytes:
        raise ValueError("Mini batch payload must be immutable bytes")
    view = _validated_view(layout, payload)
    rows, cols = layout.rows, layout.cols
    batch = []
    try:
        for vector in inputs:
            if len(batch) == MAX_BATCH_SIZE:
                raise ValueError(f"Mini batch allows at most {MAX_BATCH_SIZE} input vectors")
            x = tuple(float(value) for value in _exact(vector, cols, "input"))
            if not all(map(math.isfinite, x)):
                raise ValueError("Mini input values must be finite")
            batch.append(x)
    except (OverflowError, TypeError) as error:
        raise ValueError("Mini batch must contain input vectors of finite binary64 values") from error
    if not batch:
        return ()

    if not native_tried and acceleration_enabled():
        native = installed_mini_cpu_kernel()
        if native is not None:
            result = native.project(layout, payload, batch)
            if result is not None:
                return result

    outputs = [[0.0] * rows for _ in batch]
    for rank, start, u, v, _ in _segments(layout):
        h, g, l = _scales(view, layout, rank, start)
        scaled = [tuple(scale * value for scale, value in zip(g, x)) for x in batch]
        inner = [[0.0] * rank for _ in batch]
        for k in range(rank):
            first = k * cols
            signs = tuple(_sign(view, v, index) for index in range(first, first + cols))
            for path_input, latent in zip(scaled, inner):
                latent[k] = l[k] * _ordered_dot(signs, path_input)
        del scaled
        for i in range(rows):
            first = i * rank
            signs = tuple(_sign(view, u, index) for index in range(first, first + rank))
            for latent, output in zip(inner, outputs):
                output[i] += h[i] * _ordered_dot(signs, latent)

    return tuple(tuple(output) for output in outputs)
