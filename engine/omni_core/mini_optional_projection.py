"""Exact LittleBit factor dots on registered accelerator matrix units.

Binary16 scale products and ordered sums that can round remain on CPU. A
dyadic sum whose *every prefix* fits binary64 can be offloaded as tiny
signed integer digit tiles, even on a device without binary64 arithmetic.
"""
import math

import numpy as np

from .mini_littlebit import _sign


_TILE = 32


class MiniOptionalTileUnavailable(RuntimeError):
    pass


def _stop(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini accelerator projection stopped")


def _integer_units(values):
    if not all(map(math.isfinite, values)):
        return None
    ratios = tuple(value.as_integer_ratio() for value in values)
    shift = max(denominator.bit_length() - 1 for _, denominator in ratios)
    # A common fixed-point unit; abs-bound covers any choice of matrix signs
    # and every prefix, rather than only the signed sum of the whole row.
    integers = tuple(num << (shift - (den.bit_length() - 1)) for num, den in ratios)
    bound = sum(map(abs, integers))
    if bound >= 1 << 53:
        return None
    return shift, np.asarray(integers, dtype=np.int64)


def graph_digit_product(left, right, run):
    """Tile exact Mini digits for the existing fixed 8x8 graph NPU interface."""
    size = 8  # GraphNpuRuntime's fixed native graph shape.
    output = np.zeros((left.shape[0], right.shape[1]), dtype=np.float32)
    for r in range(0, left.shape[0], size):
        for k in range(0, left.shape[1], size):
            view = left[r:r + size, k:k + size]
            rows, cols = view.shape
            a = np.zeros((size, size), dtype=np.int8)
            a[:rows, :cols] = view
            if not np.any(a):
                continue
            # The admitted vendor ABI uses -2 through +3. Represent -3 as
            # -(+3) in a second exact multiply, never saturate it to -2.
            residual = np.where(a == -3, 3, 0).astype(np.int8)
            a[a == -3] = 0
            for c in range(0, right.shape[1], size):
                b = np.zeros((size, size), dtype=np.int8)
                count = min(size, right.shape[1] - c)
                b[:cols, :count] = right[k:k + cols, c:c + count]
                segment = output[r:r + rows, c:c + count]
                if np.any(a):
                    segment += run(a, b)[:rows, :count]
                if np.any(residual):
                    segment -= run(residual, b)[:rows, :count]
    return output


def _factor_dot(payload, offset, vectors, count, width, product, cancelled, packed_product):
    _stop(cancelled)
    plans = tuple(_integer_units(row) for row in vectors)
    result = [[0.0] * count for _ in vectors]
    active = [index for index, plan in enumerate(plans) if plan is not None and np.any(plan[1])]
    for i, plan in enumerate(plans):
        if plan is not None:
            continue
        for row in range(count):
            _stop(cancelled)
            acc = 0.0
            for column, value in enumerate(vectors[i]):
                acc += _sign(payload, offset, row * width + column) * value
            result[i][row] = acc
    if not active:
        return result
    values = np.stack([plans[index][1] for index in active])
    if packed_product is not None:
        # An integer shader can consume the original bit layout and each exact
        # fixed-point unit directly. No digit expansion or materialized signs.
        _stop(cancelled)
        signed = packed_product(values, payload[offset:offset + (count * width + 7) // 8], count)
        if (type(signed) is not np.ndarray or signed.shape != (len(active), count) or signed.dtype != np.int64
                or np.any(signed >= 1 << 53) or np.any(signed <= -(1 << 53))):
            raise MiniOptionalTileUnavailable("accelerator returned noncanonical Mini fixed-point sums")
        for i, index in enumerate(active):
            result[index] = [math.ldexp(float(value), -plans[index][0]) for value in signed[i]]
        return result
    maximum = int(np.abs(values).max()).bit_length()
    byte_view = np.frombuffer(payload, dtype=np.uint8)
    for r0 in range(0, count, _TILE):
        r1 = min(count, r0 + _TILE)
        total = np.zeros((len(active), r1 - r0), dtype=np.int64)
        for c0 in range(0, width, _TILE):
            _stop(cancelled)
            c1 = min(width, c0 + _TILE)
            position = np.arange(r0, r1)[:, None] * width + np.arange(c0, c1)
            right = ((((byte_view[offset + position // 8] >> (position % 8)) & 1) * 2 - 1)
                .T.astype(np.float32, order="C"))
            tile = values[:, c0:c1]
            magnitudes = np.abs(tile)
            signs = np.sign(tile)
            shifts = np.arange(0, maximum, 2, dtype=np.int64)
            digits = (((magnitudes[None, :, :] >> shifts[:, None, None]) & 3) * signs).astype(np.float32)
            used = np.any(digits != 0, axis=(1, 2))
            if not np.any(used):
                continue
            _stop(cancelled)
            partial = product(digits[used].reshape(-1, c1 - c0), right)
            # Each product and any intermediate sum is at most 96;
            # even BF16 represents every such integer exactly.
            if (type(partial) is not np.ndarray or partial.shape != (int(used.sum()) * len(active), r1 - r0)
                    or partial.dtype != np.float32 or not np.all(np.isfinite(partial))
                    or np.any(np.abs(partial) > 3 * (c1 - c0)) or np.any(partial != np.trunc(partial))):
                raise MiniOptionalTileUnavailable("accelerator returned a noncanonical Mini integer tile")
            joined = partial.astype(np.int64).reshape(-1, len(active), r1 - r0)
            total += (joined << shifts[used, None, None]).sum(axis=0, dtype=np.int64)
        for i, index in enumerate(active):
            result[index][r0:r1] = [math.ldexp(float(value), -plans[index][0]) for value in total[i]]
    return result


def project_exact_digits(projection, inputs, product, cancelled, *, packed_product=None):
    """Offload exact factored dots, without quantizing or changing FP64 order."""
    _stop(cancelled)
    rows, width = projection.layout.rows, projection.layout.cols
    if not 0 < len(inputs) <= 32 or any(len(row) != width for row in inputs):
        raise ValueError("Mini accelerator projection needs a bounded CPU activity batch")
    output = [[0.0] * rows for _ in inputs]
    for rank, u, v, h, g, latent in projection._paths():
        scaled = tuple(tuple(x * factor for x, factor in zip(row, g)) for row in inputs)
        middle = _factor_dot(projection.payload, v, scaled, rank, width, product, cancelled, packed_product)
        inner = tuple(tuple(x * factor for x, factor in zip(row, latent)) for row in middle)
        product_rows = _factor_dot(projection.payload, u, inner, rows, rank, product, cancelled, packed_product)
        for row, values in zip(output, product_rows):
            for i, (value, scale) in enumerate(zip(values, h)):
                row[i] += value * scale
    _stop(cancelled)
    return tuple(map(tuple, output))
