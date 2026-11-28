import struct

import numpy as np
import pytest

from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection
from omni_core.mini_optional_projection import graph_digit_product, project_exact_digits


def _bits(rows):
    return tuple(struct.pack(f"<{len(row)}d", *row) for row in rows)


@pytest.mark.parametrize("group", [1, 4])
def test_registered_accelerator_arithmetic_preserves_exact_packed_result(group):
    layout = MiniLayout(4, 5, (1, 1) if group == 1 else (1,), scale_group=group)
    values = (
        MiniPath((1., -2., 1., -2.) if group == 1 else (1.,), (0.5,) * 4 + (2.,) if group == 1 else (0.5, 2.),
                 (0.75,), (1, -1, 1, -1), (-1, 1, 1, -1, 1)),
    )
    if group == 1:
        values += (MiniPath((0.25,) * 4, (1.,) * 4 + (0.5,), (0.125,), (-1, 1, 1, -1), (1, 1, -1, -1, -1)),)
    source = PackedMiniProjection(layout, pack_payload(layout, values))
    rows = ((1.5, -0.25, 3., -7., 2.), (-0., 0.125, -2., 1., -8.))
    launches = []

    def product(left, right):
        launches.append((left.shape, right.shape))
        return left @ right

    actual = project_exact_digits(source, rows, product, lambda: False)
    assert _bits(actual) == _bits(source.forward(row) for row in rows)
    assert launches  # At least one factored dot actually used the supplied coprocessor.


def test_unrepresentable_ordered_sum_falls_back_without_changing_bits():
    layout = MiniLayout(2, 3, (1,))
    source = PackedMiniProjection(layout, pack_payload(layout, (
        MiniPath((1., 1.), (1., 1., 1.), (1.,), (1, -1), (1, 1, -1)),
    )))
    rows = ((2.**53, 1., 2.**53),)
    actual = project_exact_digits(source, rows, lambda a, b: a @ b, lambda: False)
    assert _bits(actual) == _bits(source.forward(row) for row in rows)


def test_project_does_not_continue_after_stop():
    layout = MiniLayout(2, 3, (1,))
    source = PackedMiniProjection(layout, pack_payload(layout, (
        MiniPath((1., 1.), (1., 1., 1.), (1.,), (1, -1), (1, 1, -1)),
    )))

    def product(left, right):
        pytest.fail("stop should prevent device dispatch")

    with pytest.raises(InterruptedError):
        project_exact_digits(source, ((1., 2., 3.),), product, lambda: True)


def test_fixed_graph_tiles_cover_all_rows_columns_and_signed_digits():
    left = (np.arange(13 * 10).reshape(13, 10) % 7 - 3).astype(np.float32)
    right = ((np.arange(10 * 11).reshape(10, 11) % 2) * 2 - 1).astype(np.float32)

    def product(a, b):
        assert a.shape == b.shape == (8, 8)
        assert a.min() >= -2 and a.max() <= 3 and b.min() >= -2 and b.max() <= 3
        return a.astype(np.int64) @ b.astype(np.int64)

    assert np.array_equal(graph_digit_product(left, right, product), left @ right)
