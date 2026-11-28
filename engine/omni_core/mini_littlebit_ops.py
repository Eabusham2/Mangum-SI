"""Immutable packed Mini operator views; callers admit input/output custody."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

from .basic_convolution_layout import BasicConvolutionGeometry
from .mini_littlebit import MiniLayout, _exact, _scales, _segments, _sign, validate_payload


def _values(values, count, name):
    try:
        result = tuple(float(value) for value in _exact(values, count, name))
    except (TypeError, OverflowError) as error:
        raise ValueError(f"Mini {name} must contain finite numbers") from error
    if not all(map(math.isfinite, result)):
        raise ValueError(f"Mini {name} must contain finite numbers")
    return result


def _flat(position, shape):
    result = 0
    for coord, extent in zip(position, shape):
        if not 0 <= coord < extent:
            return None
        result = result * extent + coord
    return result


@dataclass(frozen=True, slots=True)
class PackedMiniProjection:
    """One validated published matrix; never constructs the equivalent dense weight."""

    layout: MiniLayout
    payload: bytes

    def __post_init__(self):
        if type(self.layout) is not MiniLayout or type(self.payload) is not bytes:
            raise ValueError("Mini projection requires a canonical layout and immutable bytes")
        validate_payload(self.layout, self.payload)

    def _paths(self):
        view = memoryview(self.payload)
        return tuple((rank, u, v, *_scales(view, self.layout, rank, start))
                     for rank, start, u, v, _ in _segments(self.layout))

    def _forward_rows(self, paths, x, first, stop):
        output = [0.0] * (stop - first)
        n, bits = self.layout.cols, self.payload
        for rank, u, v, h, g, latent in paths:
            scaled = tuple(scale * value for scale, value in zip(g, x))
            inner = [0.0] * rank
            for k in range(rank):
                acc = 0.0
                for j in range(n):
                    acc += _sign(bits, v, k * n + j) * scaled[j]
                inner[k] = latent[k] * acc
            for i in range(first, stop):
                acc = 0.0
                for k in range(rank):
                    acc += _sign(bits, u, i * rank + k) * inner[k]
                output[i - first] += h[i] * acc
        return tuple(output)

    def forward(self, values):
        x = _values(values, self.layout.cols, "input")
        return self._forward_rows(self._paths(), x, 0, self.layout.rows)

    def input_adjoint(self, values):
        m, n = self.layout.rows, self.layout.cols
        y = _values(values, m, "output derivative")
        output = [0.0] * n
        for rank, u, v, h, g, latent in self._paths():
            scaled = tuple(scale * value for scale, value in zip(h, y))
            inner = [0.0] * rank
            for k in range(rank):
                acc = 0.0
                for i in range(m):
                    acc += _sign(self.payload, u, i * rank + k) * scaled[i]
                inner[k] = latent[k] * acc
            for j in range(n):
                acc = 0.0
                for k in range(rank):
                    acc += _sign(self.payload, v, k * n + j) * inner[k]
                output[j] += g[j] * acc
        return tuple(output)

    def gather(self, indices, *, padding_idx=None):
        m, n = self.layout.rows, self.layout.cols
        if padding_idx is not None and (type(padding_idx) is not int or not 0 <= padding_idx < m):
            raise ValueError("Mini embedding padding index is outside the table")
        paths, selected, padding = self._paths(), [], (0.0,) * n
        for index in indices:
            if type(index) is not int or not 0 <= index < m:
                raise ValueError("Mini embedding index is outside the table")
            if index == padding_idx:
                selected.append(padding)
                continue
            row = [0.0] * n
            for rank, u, v, h, g, latent in paths:
                for j in range(n):
                    acc = 0.0
                    for k in range(rank):
                        acc += _sign(self.payload, u, index * rank + k) * (
                            latent[k] * (_sign(self.payload, v, k * n + j) * g[j]))
                    row[j] += h[index] * acc
            selected.append(tuple(row))
        return tuple(selected)

    def convolve(self, geometry: BasicConvolutionGeometry, values, *, bias=None):
        """Run grouped 1D/2D/3D convolution using a single patch at a time."""
        if type(geometry) is not BasicConvolutionGeometry:
            raise ValueError("Mini convolution requires validated spatial geometry")
        d = geometry.declaration
        layout = d.weight_layout
        if (self.layout.rows, self.layout.cols) != (layout.rows, layout.columns):
            raise ValueError("Mini factors differ from the convolution's weight layout")
        if (bias is not None) != d.bias:
            raise ValueError("Mini convolution bias does not match its declaration")
        x = _values(values, geometry.input_elements, "convolution input")
        b = _values(bias, d.out_channels, "bias") if d.bias else None
        y = [0.0] * geometry.output_elements
        paths = self._paths()
        ins, outs = geometry.input_shape, geometry.output_shape
        in_size, out_size = math.prod(ins), math.prod(outs)
        in_group, out_group = d.in_channels // d.groups, d.out_channels // d.groups
        taps = tuple(product(*(range(axis) for axis in d.kernel_size)))
        shape = ins if d.transposed else outs
        target_shape = outs if d.transposed else ins
        for batch in range(geometry.batch):
            for pos in product(*(range(axis) for axis in shape)):
                spatial = _flat(pos, shape)
                locations = tuple(_flat(tuple(p * s + k * rate - pad for p, s, k, rate, pad in
                    zip(pos, d.stride, tap, d.dilation, d.padding)), target_shape) for tap in taps)
                for group in range(d.groups):
                    x_start = (batch * d.in_channels + group * in_group) * in_size
                    y_start = (batch * d.out_channels + group * out_group) * out_size
                    row = group * out_group
                    if d.transposed:
                        patch = tuple(x[x_start + c * in_size + spatial] for c in range(in_group))
                        start = row * len(taps)
                        results = self._forward_rows(paths, patch, start, start + out_group * len(taps))
                        for i, value in enumerate(results):
                            c, tap = divmod(i, len(taps))
                            index = locations[tap]
                            if index is not None:
                                y[y_start + c * out_size + index] += value
                    else:
                        patch = tuple(0.0 if loc is None else x[x_start + c * in_size + loc]
                                      for c in range(in_group) for loc in locations)
                        for c, value in enumerate(self._forward_rows(paths, patch, row, row + out_group)):
                            y[y_start + c * out_size + spatial] = value
        if b is not None:
            for i in range(len(y)):
                y[i] += b[(i // out_size) % d.out_channels]
        return tuple(y)


def _reference_row_operators():
    return (PackedMiniProjection.forward, PackedMiniProjection._paths, PackedMiniProjection._forward_rows,
            _values, _exact, _scales, _segments, _sign)


_REFERENCE_ROW_OPERATORS = tuple((function, function.__code__) for function in _reference_row_operators())


def _ordered_reference_rows(projection, rows):
    """Reuse immutable scale metadata only within one caller-owned tile."""
    if (type(projection) is not PackedMiniProjection or any(
            actual is not expected or actual.__code__ is not code
            for actual, (expected, code) in zip(_reference_row_operators(), _REFERENCE_ROW_OPERATORS, strict=True))):
        for values in rows:
            result = projection.forward(values)
            del values
            yield result
            del result
        return
    paths = None
    for values in rows:
        x = _values(values, projection.layout.cols, "input")
        if paths is None:
            paths = projection._paths()
        # Exactly the stock contraction and summation order; no dense copy,
        # cross-tile cache, or change to signed-zero/rounding semantics.
        result = projection._forward_rows(paths, x, 0, projection.layout.rows)
        del values, x  # The original per-row scratch must not straddle a yield.
        yield result
        del result
